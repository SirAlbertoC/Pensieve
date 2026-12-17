"""
Verifica end-to-end del server (deve essere già avviato con: python app.py).

 1. GET  /health
 2. genera frasi parlate con la sintesi vocale di Windows (oppure usa il file passato con --wav)
 3. POST /api/transcribe: testo corretto e fedeltà (WER) entro soglia
 4. initial_prompt: viene applicato, restituito e validato (prompt troppo lungo -> 400)
 5. input non validi -> 400
 6. streaming WebSocket /ws come fa il browser, con initial_prompt via config, fedeltà entro soglia
 7. /api/rewrite sul server reale: validazione input; se l'LLM locale è attivo prova i 4 stili,
    altrimenti verifica che risponda con un errore chiaro (503/502) e che il server resti in piedi
 8. note Obsidian in un vault temporaneo: nome file sanitizzato, frontmatter YAML valido, callout con la
    trascrizione originale, nessuna sovrascrittura, download identico al salvataggio, vault inesistente e
    path traversal -> 400, richieste da altre origini -> 403
 9. /api/rewrite completo contro un LLM finto compatibile OpenAI (seconda istanza dell'app, modello tiny
    su CPU): prompt di sistema, stili, pulizia dell'output, errore "modello non installato"

Uso:  python verify.py [--url http://localhost:8000] [--wav file.wav] [--skip-mock]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml  # PyYAML, già installato come dipendenza di faster-whisper (huggingface_hub)
from websockets.sync.client import connect

from app import decode_bytes  # stesso decoder del server

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
PHRASE = "Buongiorno, questa è una prova di trascrizione in tempo reale. Il server funziona correttamente."
PROMPT_PHRASE = "Domani presento Zentrix Lab al team e poi aggiorno il database su Supabase."
PROMPT_TERMS = ["Zentrix Lab", "Supabase"]
MAX_WER = 0.10
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ok(msg: str) -> None:
    print(f"[OK] {msg}")


def fail(msg: str) -> None:
    print(f"[FALLITO] {msg}")
    sys.exit(1)


# --------------------------------------------------------------------------- #
# utilità
# --------------------------------------------------------------------------- #
def norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    return re.findall(r"\w+", text)


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


def http(method: str, url: str, body: bytes | dict | None = None, timeout: float = 300,
         headers: dict | None = None) -> tuple[int, dict]:
    extra, headers = headers or {}, {}
    if isinstance(body, dict):
        body = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif body is not None:
        headers["Content-Type"] = "application/octet-stream"
    headers.update(extra)
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with _opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"detail": raw.decode(errors="replace")}


def make_tts_wav(path: Path, phrase: str) -> None:
    if os.name != "nt":
        fail("Sintesi vocale automatica disponibile solo su Windows: passa un file con --wav")
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'it*' } | Select-Object -First 1;"
        "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) };"
        f"$s.SetOutputToWaveFile('{path}');"
        f"$s.Speak('{phrase}');"
        "$s.Dispose()"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode != 0 or not path.is_file():
        fail(f"Sintesi vocale non riuscita: {r.stderr.strip()}")


def stream_ws(base: str, audio: np.ndarray, language: str, initial_prompt: str = "", realtime: bool = True) -> list[dict]:
    audio = np.concatenate((audio, np.zeros(16000, dtype=np.float32)))  # 1 s di silenzio finale
    ws_url = base.replace("http", "ws", 1) + "/ws"
    segments: list[dict] = []
    with connect(ws_url, open_timeout=10, max_size=None, proxy=None) as ws:
        ws.send(json.dumps({"type": "config", "language": language, "initial_prompt": initial_prompt}))
        while True:  # attende la conferma della configurazione
            msg = json.loads(ws.recv(timeout=10))
            if msg["type"] == "config_ok":
                if msg.get("initial_prompt", "") != " ".join(initial_prompt.split()):
                    fail(f"config WebSocket: initial_prompt non applicato ({msg})")
                break
            if msg["type"] == "error":
                fail(f"config WebSocket rifiutata: {msg['message']}")
        step = 1600
        for i in range(0, len(audio), step):
            ws.send(audio[i : i + step].tobytes())
            if realtime:
                time.sleep(0.1)
        ws.send(json.dumps({"type": "flush"}))
        deadline = time.time() + 180
        while time.time() < deadline:
            msg = json.loads(ws.recv(timeout=deadline - time.time()))
            if msg["type"] == "segment":
                segments.append(msg)
                print(f"      segmento @{msg['offset']}s: {msg['text']}")
            elif msg["type"] == "error":
                fail(f"errore dal WebSocket: {msg['message']}")
            elif msg["type"] == "flushed":
                break
    return segments


# --------------------------------------------------------------------------- #
# LLM finto compatibile OpenAI
# --------------------------------------------------------------------------- #
MOCK_MODELS = ("mock-model", "mock-alt")


class MockLLM:
    """Risponde a /v1/models e /v1/chat/completions; registra le richieste ricevute."""

    def __init__(self):
        self.requests: list[dict] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, payload: dict):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in MOCK_MODELS]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                mock.requests.append(body)
                user = body["messages"][-1]["content"]
                transcript = re.sub(r"</?trascrizione>", "", user).strip()
                system = body["messages"][0]["content"]
                if body["model"] not in MOCK_MODELS:
                    return self._send(404, {"error": {"message": f"model \"{body['model']}\" not found, try pulling it first"}})
                if "STILE: FEDELE" in system:
                    out = transcript  # identico: fedeltà 100%
                elif "STILE: PUNTI" in system:
                    out = "```markdown\n# Prova del server\n\n## Punti chiave\n- " + transcript + "\n```"
                elif "STILE: NOTA" in system:
                    out = "<think>ragionamento interno da rimuovere</think>\n" + transcript
                else:
                    out = transcript.replace("ehm, ", "")
                self._send(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": out}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_rewrite_with_mock(sample_text: str) -> None:
    mock = MockLLM()
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "LLM_BASE_URL": f"http://127.0.0.1:{mock.port}", "LLM_MODEL": "mock-model"}
    log_path = Path(tempfile.gettempdir()) / "whisper_verify_mock_server.log"
    print(f"      avvio seconda istanza (modello tiny su CPU) su {base} con LLM finto sulla porta {mock.port}...")
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, str(HERE / "app.py"), "--port", str(port), "--model", "tiny", "--device", "cpu"],
            cwd=HERE, env=env, stdout=log_file, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.time() + 300
            while True:
                if proc.poll() is not None:
                    fail(f"la seconda istanza è terminata (codice {proc.returncode}); log: {log_path}")
                try:
                    code, _ = http("GET", base + "/health", timeout=2)
                    if code == 200:
                        break
                except OSError:
                    pass
                if time.time() > deadline:
                    fail(f"la seconda istanza non è partita entro 300 s; log: {log_path}")
                time.sleep(1)

            code, st = http("GET", base + "/api/llm/status")
            if not (code == 200 and st["available"] and st["model_installed"]):
                fail(f"/api/llm/status con LLM finto: {st}")
            ok("LLM finto rilevato da /api/llm/status")

            text = "ehm, " + sample_text
            sent_before = len(mock.requests)
            code, res = http("POST", base + "/api/rewrite", {"text": text, "style": "fedele"})
            if code != 200 or len(mock.requests) != sent_before or "deterministico" not in res.get("model", ""):
                fail(f"stile fedele: atteso deterministico senza chiamare l'LLM ({code} {res}, richieste LLM "
                     f"{len(mock.requests) - sent_before})")
            if res["fidelity"] != 1.0 or not res["text"].startswith("Ehm, "):
                fail(f"stile fedele: attese tutte le parole, intercalari compresi: {res['text']!r}")
            ok("/api/rewrite stile 'fedele': deterministico, nessuna chiamata all'LLM, fedeltà 100%")

            for style in ("pulizia", "nota", "punti"):
                code, res = http("POST", base + "/api/rewrite", {"text": text, "style": style})
                if code != 200 or not res.get("text"):
                    fail(f"/api/rewrite stile {style}: {code} {res}")
                req = mock.requests[-1]
                system, user = req["messages"][0]["content"], req["messages"][-1]["content"]
                if req["model"] != "mock-model" or "Non inventare" not in system or "Non dedurre" not in system:
                    fail(f"prompt di sistema senza le regole anti-invenzione (stile {style})")
                if f"<trascrizione>\n{text}\n</trascrizione>" != user:
                    fail(f"la trascrizione non è stata inviata integra all'LLM (stile {style})")
                if "<think>" in res["text"] or "```" in res["text"]:
                    fail(f"output LLM non ripulito (stile {style}): {res['text']!r}")
                if style == "punti" and not res["text"].startswith("# "):
                    fail(f"stile punti: atteso un titolo Markdown, ottenuto {res['text'][:60]!r}")
                ok(f"/api/rewrite stile '{style}' (fedeltà parole {res['fidelity']:.0%})")

            code, res = http("POST", base + "/api/rewrite", {"text": text, "style": "pulizia", "model": "mock-alt"})
            if code != 200 or res.get("model") != "mock-alt" or mock.requests[-1]["model"] != "mock-alt":
                fail(f"scelta del modello LLM per richiesta non rispettata: {code} {res}")
            ok("modello LLM scelto per richiesta (mock-alt) inoltrato all'LLM")

            code, res = http("POST", base + "/api/rewrite", {"text": "prova", "style": "pulizia", "model": "nome non valido!"})
            if code != 400:
                fail(f"nome modello LLM non valido: atteso 400, ricevuto {code}")
            ok("nome modello LLM non valido rifiutato con 400")

            code, res = http("POST", base + "/api/rewrite", {"text": "prova", "style": "pulizia", "model": "mancante:1b"})
            if code != 502 or "ollama pull mancante:1b" not in res.get("detail", ""):
                fail(f"modello LLM mancante: atteso 502 con istruzioni, ottenuto {code} {res}")
            ok(f"modello LLM non installato -> 502: {res['detail']}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            mock.close()


# --------------------------------------------------------------------------- #
# Note Obsidian
# --------------------------------------------------------------------------- #
FORBIDDEN_FILENAME_CHARS = set('\\/:*?"<>|')
NOTE_NAME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}-\d{2} - (.+?)(-\d+)?\.md$")


def split_frontmatter(markdown: str) -> tuple[dict, str]:
    if not markdown.startswith("---\n"):
        fail(f"la nota non inizia con il frontmatter YAML: {markdown[:80]!r}")
    end = markdown.find("\n---\n", 4)
    if end < 0:
        fail("frontmatter YAML non chiuso da ---")
    try:
        props = yaml.safe_load(markdown[4:end])
    except yaml.YAMLError as exc:
        fail(f"frontmatter YAML non valido: {exc}")
    if not isinstance(props, dict):
        fail(f"frontmatter YAML non è una mappa: {props!r}")
    return props, markdown[end + 5:]


def test_obsidian(base: str) -> None:
    raw = "[00:00] Ehm, domani alle 10 chiamo Marco per il preventivo.\n[00:06] Poi aggiorno il database su Supabase."
    rewritten = "Domani alle 10 chiamo Marco per il preventivo.\n\nPoi aggiorno il database su Supabase."
    note = {
        "title": 'Chiamata: Marco / preventivo? <bozza> "v1" | ok*',
        "tags": "Inbox test, #progetto, voice-note",
        "style": "pulizia", "language": "it", "model": "large-v3", "llm_model": "qwen2.5:7b",
        "duration_seconds": 9.5, "rewritten_text": rewritten, "raw_text": raw,
    }
    code, cfg = http("GET", base + "/api/obsidian/config")
    if code != 200 or not {"vault_path", "subfolder"} <= set(cfg):
        fail(f"/api/obsidian/config: {code} {cfg}")
    ok(f"/api/obsidian/config -> vault {cfg['vault_path'] or '(non impostato)'}, sottocartella {cfg['subfolder'] or '(radice)'}")

    with tempfile.TemporaryDirectory(prefix="vault_verify_") as tmp:
        vault = Path(tmp)
        payload = {**note, "vault_path": str(vault), "subfolder": "Inbox/Voice Notes"}
        code, r1 = http("POST", base + "/api/obsidian/save", payload)
        if code != 200 or not r1.get("saved"):
            fail(f"/api/obsidian/save: {code} {r1}")
        path1 = Path(r1["path"])
        if not path1.is_file() or path1.parent.resolve() != (vault / "Inbox" / "Voice Notes").resolve():
            fail(f"nota non creata nella sottocartella del vault: {r1}")
        m = NOTE_NAME_RE.match(path1.name)
        if not m or FORBIDDEN_FILENAME_CHARS & set(path1.name) or m.group(1) != "Chiamata Marco preventivo bozza v1 ok":
            fail(f"nome file non sanitizzato come atteso: {path1.name!r}")
        ok(f"nota salvata con nome sanitizzato: {r1['relative_path']}")

        content1 = path1.read_text(encoding="utf-8")
        props, body = split_frontmatter(content1)
        expected = {"source": "faster-whisper", "style": "Pulizia", "language": "it", "whisper_model": "large-v3",
                    "llm_model": "qwen2.5:7b", "duration_seconds": 9.5}
        wrong = {k: props.get(k) for k, v in expected.items() if props.get(k) != v}
        if wrong:
            fail(f"proprietà YAML errate: {wrong} (tutte: {props})")
        if not isinstance(props.get("created"), datetime.datetime):
            fail(f"'created' non è una data/ora ISO: {props.get('created')!r}")
        if props.get("tags") != ["voice-note", "Inbox-test", "progetto"]:
            fail(f"tag non normalizzati: {props.get('tags')!r}")
        ok(f"frontmatter YAML valido: {sorted(props)}")

        if not body.lstrip("\n").startswith(f"# {note['title']}\n\n{rewritten}\n"):
            fail(f"titolo o testo AudioPen mancanti nel corpo: {body[:200]!r}")
        callout = "## Trascrizione fedele\n\n> [!abstract]- Trascrizione originale con timestamp\n" + \
                  "\n".join("> " + line for line in raw.split("\n")) + "\n"
        if not body.endswith(callout):
            fail(f"callout con la trascrizione originale mancante o alterato:\n{body}")
        ok("callout > [!abstract]- con la trascrizione originale e i timestamp")

        code, r2 = http("POST", base + "/api/obsidian/save", payload)
        if code != 200:
            fail(f"secondo salvataggio: {code} {r2}")
        path2 = Path(r2["path"])
        if path2 == path1 or not path2.is_file() or path1.read_text(encoding="utf-8") != content1:
            fail(f"il secondo salvataggio ha sovrascritto il primo: {r1['filename']} / {r2['filename']}")
        if path2.name[:16] == path1.name[:16] and not path2.name.endswith("-2.md"):
            fail(f"atteso suffisso -2 nello stesso minuto: {path2.name}")
        ok(f"secondo salvataggio con lo stesso titolo non sovrascrive: {path2.name}")

        code, prev = http("POST", base + "/api/obsidian/markdown", note)
        drop_created = lambda s: re.sub(r"^created: .*\n", "", s, count=1, flags=re.M)
        if code != 200 or drop_created(prev.get("markdown", "")) != drop_created(content1):
            fail(f"/api/obsidian/markdown non genera lo stesso Markdown del salvataggio: {code} {prev}")
        ok(f"/api/obsidian/markdown (download) produce lo stesso Markdown: {prev['filename']}")

        code, r3 = http("POST", base + "/api/obsidian/save", {
            "vault_path": str(vault), "subfolder": "", "style": "punti", "tags": ["riunione"],
            "rewritten_text": "# Riunione di sprint\n\n## Punti chiave\n- demo venerdì", "raw_text": "[00:00] demo venerdì"})
        content3 = Path(r3.get("path", "")).read_text(encoding="utf-8") if code == 200 else ""
        if (code != 200 or Path(r3["path"]).parent.resolve() != vault.resolve() or "Riunione di sprint" not in r3["filename"]
                or content3.count("# Riunione di sprint") != 1):
            fail(f"titolo automatico dal titolo Markdown / radice del vault: {code} {r3}\n{content3}")
        ok(f"titolo automatico dalla versione 'Punti chiave', salvata nella radice: {r3['filename']}")

        errors = {
            "vault inesistente": {**payload, "vault_path": str(vault / "non-esiste")},
            "vault che è un file": {**payload, "vault_path": str(path1)},
            "vault relativo": {**payload, "vault_path": "vault-relativo"},
            "path traversal ../": {**payload, "subfolder": "../fuori-dal-vault"},
            "path traversal annidato": {**payload, "subfolder": "Inbox/../../fuori-dal-vault"},
            "sottocartella assoluta": {**payload, "subfolder": str(Path(tmp).parent)},
            "niente da salvare": {**payload, "rewritten_text": "", "raw_text": ""},
            "stile sconosciuto": {**payload, "style": "inesistente"},
        }
        if not cfg["vault_path"]:
            errors["vault non configurato"] = {k: v for k, v in payload.items() if k != "vault_path"}
        for name, body_ in errors.items():
            code, r = http("POST", base + "/api/obsidian/save", body_)
            if code != 400 or not r.get("detail"):
                fail(f"{name}: atteso 400 con messaggio, ricevuto {code} {r}")
            print(f"      400 {name}: {r['detail']}")
        if (vault.parent / "fuori-dal-vault").exists():
            fail("il path traversal ha creato una cartella fuori dal vault")
        ok(f"{len(errors)} richieste non valide rifiutate con 400 (vault inesistente, path traversal, ...)")

        code, r = http("POST", base + "/api/obsidian/save", payload, headers={"Origin": "http://sito-esterno.example"})
        if code != 403:
            fail(f"richiesta da un'altra origine: atteso 403, ricevuto {code} {r}")
        req = urllib.request.Request(base + "/api/obsidian/save", data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "text/plain"})
        try:
            _opener.open(req, timeout=30)
            fail("richiesta text/plain accettata: atteso 415")
        except urllib.error.HTTPError as exc:
            if exc.code != 415:
                fail(f"richiesta text/plain: atteso 415, ricevuto {exc.code}")
        notes = sorted(p.relative_to(vault).as_posix() for p in vault.rglob("*.md"))
        if len(notes) != 3:
            fail(f"attese 3 note nel vault, trovate {notes}")
        ok("richieste da altre origini (403) e non JSON (415) rifiutate; nessun file in più nel vault")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--wav", help="file audio da usare al posto della sintesi vocale (salta il controllo WER)")
    ap.add_argument("--language", default="it")
    ap.add_argument("--skip-mock", action="store_true", help="salta il test con LLM finto e seconda istanza")
    a = ap.parse_args()
    base = a.url.rstrip("/")

    # 1. health
    try:
        code, health = http("GET", base + "/health", timeout=10)
    except OSError as exc:
        fail(f"Server non raggiungibile su {base} ({exc}). È avviato?  python app.py")
    if code != 200:
        fail(f"/health ha risposto {code}: {health}")
    ok(f"/health -> whisper {health['model']} su {health['device']}/{health['compute_type']}, beam {health['beam_size']}")

    # 2. audio di prova
    tmp = Path(tempfile.gettempdir())
    if a.wav:
        wav = Path(a.wav)
        if not wav.is_file():
            fail(f"File non trovato: {wav}")
        reference = None
    else:
        wav = tmp / "whisper_verify.wav"
        make_tts_wav(wav, PHRASE)
        reference = PHRASE
        ok(f"audio di prova generato: {wav}")
    data = wav.read_bytes()

    # 3. upload HTTP + fedeltà
    code, res = http("POST", f"{base}/api/transcribe?language={a.language}", data)
    if code != 200 or not res.get("text"):
        fail(f"/api/transcribe: {code} {res}")
    ok(f"/api/transcribe ({res['processing_seconds']} s): {res['text']}")
    if reference:
        e = wer(reference, res["text"])
        if e > MAX_WER:
            fail(f"fedeltà insufficiente: WER {e:.0%} (massimo {MAX_WER:.0%})")
        ok(f"fedeltà trascrizione file: WER {e:.1%}")

    # 4. initial_prompt
    prompt = "Zentrix Lab, Supabase, database"
    if not a.wav:
        wav2 = tmp / "whisper_verify_prompt.wav"
        make_tts_wav(wav2, PROMPT_PHRASE)
        q = urllib.parse.urlencode({"language": a.language, "initial_prompt": prompt})
        code, res2 = http("POST", f"{base}/api/transcribe?{q}", wav2.read_bytes())
        if code != 200:
            fail(f"/api/transcribe con initial_prompt: {code} {res2}")
        if res2.get("initial_prompt") != prompt:
            fail(f"initial_prompt non applicato: {res2.get('initial_prompt')!r}")
        if res2.get("whisper_prompt") != f"Glossario: {prompt}.":
            fail(f"elenco di termini non trasformato in glossario: {res2.get('whisper_prompt')!r}")
        missing = [t for t in PROMPT_TERMS if t.lower() not in res2["text"].lower()]
        if missing:
            fail(f"con initial_prompt mancano i termini {missing}: {res2['text']!r}")
        e2 = wer(PROMPT_PHRASE, res2["text"])
        if e2 > MAX_WER:
            fail(f"fedeltà insufficiente con initial_prompt: WER {e2:.0%}: {res2['text']!r}")
        ok(f"initial_prompt applicato, termini riconosciuti, WER {e2:.1%}: {res2['text']}")
    code, res3 = http("POST", f"{base}/api/transcribe?initial_prompt={'x' * 900}", data)
    if code != 400:
        fail(f"initial_prompt troppo lungo: atteso 400, ricevuto {code}")
    ok("initial_prompt troppo lungo rifiutato con 400")

    # 5. input non validi
    code, _ = http("POST", f"{base}/api/transcribe", b"questo non e audio")
    if code != 400:
        fail(f"file non audio: atteso 400, ricevuto {code}")
    code, _ = http("POST", f"{base}/api/transcribe?language=xx", data)
    if code != 400:
        fail(f"lingua non valida: atteso 400, ricevuto {code}")
    ok("file non audio e lingua non valida rifiutati con 400")

    # 6. streaming WebSocket in tempo reale (blocchi da 100 ms) con initial_prompt
    audio = decode_bytes(data)
    segments = stream_ws(base, audio, a.language, initial_prompt=prompt)
    if not segments:
        fail("nessun segmento ricevuto dal WebSocket (soglia troppo alta?)")
    ws_text = " ".join(s["text"] for s in segments)
    if any(s.get("initial_prompt") != prompt for s in segments):
        fail("i segmenti WebSocket non riportano l'initial_prompt configurato")
    if reference:
        e = wer(reference, ws_text)
        if e > MAX_WER:
            fail(f"fedeltà WebSocket insufficiente: WER {e:.0%}")
        ok(f"WebSocket /ws: {len(segments)} segmenti, WER {e:.1%}")
    else:
        ok(f"WebSocket /ws: {len(segments)} segmenti")

    # 7. /api/rewrite sul server reale
    code, r = http("POST", base + "/api/rewrite", {"text": "", "style": "pulizia"})
    if code != 400:
        fail(f"rewrite testo vuoto: atteso 400, ricevuto {code}")
    code, r = http("POST", base + "/api/rewrite", {"text": "ciao", "style": "inesistente"})
    if code != 400:
        fail(f"rewrite stile sconosciuto: atteso 400, ricevuto {code}")
    ok("/api/rewrite: testo vuoto e stile sconosciuto rifiutati con 400")

    # Stile fedele deterministico: risultato esatto e nessuna dipendenza dall'LLM.
    messy = "allora,  em, la demo è giovedì , anzi no, venerdì alle 10.30. forse... boh ? sì"
    expected = "Allora, em, la demo è giovedì, anzi no, venerdì alle 10.30. Forse... boh? Sì"
    code, r = http("POST", base + "/api/rewrite", {"text": messy, "style": "fedele"})
    if code != 200 or r.get("text") != expected or r.get("fidelity") != 1.0:
        fail(f"stile fedele deterministico: atteso {expected!r}, ottenuto {code} {r.get('text')!r}")
    ok(f"stile fedele deterministico ({r['processing_seconds'] * 1000:.0f} ms): {r['text']}")

    code, st = http("GET", base + "/api/llm/status", timeout=30)
    if code != 200:
        fail(f"/api/llm/status: {code} {st}")
    if st["available"] and st["model_installed"]:
        for style in ("fedele", "pulizia", "nota", "punti"):
            code, r = http("POST", base + "/api/rewrite", {"text": res["text"], "style": style})
            if code != 200 or not r.get("text"):
                fail(f"/api/rewrite reale stile {style}: {code} {r}")
            ok(f"LLM reale, stile '{style}' ({r['processing_seconds']} s, fedeltà {r['fidelity']:.0%}): {r['text'][:100]!r}")
    else:
        code, r = http("POST", base + "/api/rewrite", {"text": res["text"], "style": "pulizia"}, timeout=60)
        if code not in (502, 503) or not r.get("detail"):
            fail(f"LLM non attivo: atteso 503/502 con messaggio, ricevuto {code} {r}")
        code_f, _ = http("POST", base + "/api/rewrite", {"text": res["text"], "style": "fedele"})
        if code_f != 200:
            fail(f"stile fedele senza LLM: atteso 200, ricevuto {code_f}")
        ok(f"LLM locale non attivo -> {code} con messaggio chiaro: {r['detail']}")
        code, _ = http("GET", base + "/health", timeout=10)
        if code != 200:
            fail("il server non risponde più dopo l'errore LLM")
        ok("il server resta attivo dopo l'errore LLM")

    # 8. note Obsidian in un vault temporaneo
    test_obsidian(base)

    # 9. flusso di riscrittura completo con LLM finto
    if a.skip_mock:
        print("[--] test con LLM finto saltato (--skip-mock)")
    else:
        test_rewrite_with_mock(res["text"])

    print("\nTUTTO FUNZIONA. Apri", base, "nel browser.")


if __name__ == "__main__":
    main()
