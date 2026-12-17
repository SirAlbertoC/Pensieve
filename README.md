# Pensieve

Local voice notes, in the spirit of [AudioPen](https://audiopen.ai/). Speak into your browser and Pensieve:

1. **transcribes** your words faithfully with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) `large-v3`;
2. **rewrites** the transcript into clean notes with a local LLM through [Ollama](https://ollama.com);
3. **exports** the result as a Markdown note straight into your **Obsidian** vault.

Comes with a lightweight native **Windows System Tray** launcher.

Nothing leaves your machine: audio, transcripts and notes stay on `localhost`.

> The web UI and log messages are in Italian; transcription works in any language Whisper supports.

## Features

- **Faithful transcription**: `large-v3` with `beam_size=5`, `condition_on_previous_text=False` (no repetition
  loops after pauses), Silero VAD (`min_silence_duration_ms=400`, `speech_pad_ms=250`), 350 ms pre-roll and 200 ms
  tail so no syllables are lost, and filtering of the phrases Whisper hallucinates on silence.
- **Glossary / `initial_prompt`**: type proper names and acronyms; they are turned into a sentence
  (`Glossary: A, B.`), which steers Whisper far better than a bare list.
- **Real-time streaming**: browser mic → WebSocket (PCM float32 mono 16 kHz) → segments split at pauses.
- **4 AudioPen-style rewrite styles**:

  | Style | What it does |
  |---|---|
  | **Fedele** (faithful) | **No LLM**, deterministic: fixes spacing and capitalisation only. Works with Ollama off |
  | **Pulizia** (clean-up) | removes fillers, repetitions and false starts; applies self-corrections |
  | **Nota** (clear note) | reorganises into fluent paragraphs without adding information |
  | **Punti chiave** (key points) | title, bullet points and action items (only if explicitly said), in Markdown |

  LLM styles use a system prompt that forbids inventing facts or following instructions found in the transcript.
- **Obsidian export**: Markdown note with YAML frontmatter (Properties / Dataview friendly) and the original
  timestamped transcript in a collapsed `> [!abstract]-` callout. Save directly into the vault or download the `.md`.
  Windows-safe filenames, never overwrites, path-traversal protected, same-origin requests only.
- **Keyboard shortcuts** for recording, rewriting, copying and saving.
- **`WhisperTray.exe`**: ~19 KB C# / .NET Framework tray launcher that starts Ollama and the server hidden,
  shows status with a coloured icon, and shuts everything down cleanly.
- **Automatic GPU → CPU fallback**: tries CUDA `float16`, falls back to CPU `int8` with the reason in the log.

## Requirements

- Windows 10 / 11 (the server itself is cross-platform; launchers and tray are Windows-only)
- Python **3.11 – 3.13**
- NVIDIA GPU recommended (8 GB VRAM runs `large-v3` + `qwen2.5:7b`); CPU works, slower
- [Ollama](https://ollama.com/download) with `qwen2.5:7b` (default) or `qwen2.5:3b`. Optional: without it,
  transcription and the *Fedele* style still work.

## Quick start

```powershell
git clone https://github.com/SirAlbertoC/Pensieve.git
cd Pensieve
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

ollama pull qwen2.5:7b        # optional, for the LLM styles
copy .env.example .env        # optional, see Configuration
```

Start it in one of three ways:

1. Double-click **`WHISPER.bat`**: starts Ollama if needed, the server and the browser.
2. Build the tray launcher once with **`build_tray.bat`** (uses the `csc.exe` shipped with Windows), then
   double-click **`WhisperTray.exe`**. Or download it from the
   [Releases](../../releases) page and place it in the project folder.
3. Manually: `.\.venv\Scripts\python.exe app.py`

Open **http://localhost:8000**, press **Avvia**, allow the microphone and speak. Press **Ferma** when done: the
AudioPen version is generated automatically if the LLM is ready. The first start downloads `large-v3` (~3 GB).

## Configuration

### Environment variables

Set them in the shell or in a `.env` file next to `app.py` (see [`.env.example`](.env.example)); real environment
variables take precedence over `.env`.

| Variable | Default | Notes |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434` | any OpenAI-compatible server (`/v1` appended if missing), e.g. LM Studio `http://localhost:1234` |
| `LLM_MODEL` | `qwen2.5:7b` | default model; any installed model can be picked in the page |
| `LLM_API_KEY` | `ollama` | only for servers that require one |
| `LLM_TIMEOUT` | `180` | max seconds per rewrite |
| `OBSIDIAN_VAULT_DIR` | *(empty)* | absolute vault path proposed in the page |
| `OBSIDIAN_SUBFOLDER` | `Inbox/Voice Notes` | folder inside the vault; empty = vault root |

### CLI flags (`python app.py --help`)

| Flag | Default | Notes |
|---|---|---|
| `--port` | `8000` | HTTP port |
| `--host` | `127.0.0.1` | `0.0.0.0` to expose on LAN (the mic only works on localhost / https) |
| `--model` | `large-v3` | `tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`…; also switchable in the page |
| `--device` | `auto` | `auto`, `cuda`, `cpu` |
| `--compute-type` | `auto` | `float16`, `int8_float16`, `int8`, `float32` |
| `--language` | `it` | language code or `auto`; also switchable in the page |
| `--beam-size` | `5` | beam search for final transcription |
| `--rms-threshold` | `0.015` | voice threshold; slider in the page |
| `--silence` | `0.5` | seconds of silence that close a segment |
| `--max-segment` | `15` | max segment length in seconds (1–30) |

`WHISPER.bat` forwards its arguments to `app.py`, e.g. `WHISPER.bat --language en --model turbo`.

## Obsidian note format

File name `2026-12-14 19-05 - Title.md`:

```markdown
---
created: 2026-12-14T19:05:07
source: faster-whisper
style: Pulizia
language: it
whisper_model: large-v3
llm_model: qwen2.5:7b
duration_seconds: 34.5
tags:
  - voice-note
---

# Title

Rewritten text (or the faithful transcript if no rewrite was generated)

---

## Trascrizione fedele

> [!abstract]- Trascrizione originale con timestamp
> [00:00] first sentence…
> [00:06] second sentence…
```

## Keyboard shortcuts

Press `?` in the page for the list.

| Keys | Action |
|---|---|
| `Space` | start / stop recording |
| `Ctrl` + `Enter` | rewrite in the selected style |
| `Alt` + `1` / `2` / `3` / `4` | style Fedele / Pulizia / Nota / Punti chiave |
| `Ctrl` + `Shift` + `C` | copy the rewritten version |
| `Ctrl` + `Alt` + `C` | copy the faithful transcript |
| `Ctrl` + `S` | save to the Obsidian vault (downloads the `.md` if no vault is set) |
| `Esc` | leave the text field / close the shortcut list |

While typing in a text field, only `Esc`, `Ctrl` + `Enter` and `Ctrl` + `S` are active.

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | status, model, device, LLM config |
| GET | `/api/models` | available Whisper models and the active one |
| POST | `/api/model` | `{"model": "large-v3"}` |
| POST | `/api/transcribe?language=it&initial_prompt=...` | body = raw audio file bytes (max 100 MB) |
| GET | `/api/styles` | rewrite styles |
| GET | `/api/llm/status` | LLM reachability and model presence |
| POST | `/api/rewrite` | `{"text", "style": "fedele\|pulizia\|nota\|punti", "model"?}` → `{"text", "fidelity", "warning", ...}` |
| GET | `/api/obsidian/config` | `{"vault_path", "subfolder", "vault_exists"}` |
| POST | `/api/obsidian/markdown` | builds the note without writing it → `{"title", "filename", "markdown"}` |
| POST | `/api/obsidian/save` | writes the note into the vault → `{"filename", "path", "relative_path", ...}` |
| WS | `/ws` | streaming, see below |

WebSocket `/ws`: the client sends binary float32 little-endian mono 16 kHz chunks (max 2 s each) and text
messages `{"type":"config","language":"it","rms_threshold":0.015,"initial_prompt":"..."}`, `{"type":"flush"}`,
`{"type":"ping"}`. The server replies with `ready`, `config_ok`, `status`, `segment`, `flushed`, `error`.

## Verification

With the server running, in a second terminal:

```powershell
.\.venv\Scripts\python.exe verify.py            # full end-to-end suite, must end with "TUTTO FUNZIONA"
.\.venv\Scripts\python.exe verify.py --skip-mock  # skip the second-instance mock-LLM test
.\.venv\Scripts\python.exe verify.py --wav my.mp3 # use your own audio (no WER check)
```

It synthesises Italian speech with Windows TTS and checks WER ≤ 10%, `initial_prompt` handling, input validation,
WebSocket streaming, `/api/rewrite` (LLM on and off), Obsidian notes in a temporary vault (sanitised names,
valid YAML, no overwrite, traversal / cross-origin rejected), and the full rewrite flow against a mock LLM.

## Troubleshooting

| Problem | Fix |
|---|---|
| `cublas64_12.dll` / `cudnn` errors | `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"`; the server registers the DLLs itself. Otherwise it falls back to CPU |
| Audio decoding fails with PyAV 17+ / 19.x | `faster_whisper.decode_audio` (1.2.x) is incompatible with PyAV ≥ 17; `app.py` uses its own PyAV decoder, so keep using `/api/transcribe` rather than calling `decode_audio` directly |
| Slow rewrites with 8 GB VRAM | `large-v3` (~3.5 GB) + `qwen2.5:7b` (~4.7 GB) is at the limit (7.9 GB). Use `qwen2.5:3b`, and never keep two LLMs loaded (`ollama stop qwen2.5:7b`) |
| Every request to `localhost` takes ~2 s | Windows tries IPv6 `::1` first. The server listens on both `127.0.0.1` and `::1`, and LLM calls to `localhost` are rewritten to `127.0.0.1` (2.09 s → 0.02 s) |
| Long recordings get truncated by the LLM | Ollama's default context is 4096 tokens: set `OLLAMA_CONTEXT_LENGTH=16384` before `ollama serve` |
| `Activate.ps1` blocked | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or call `.venv\Scripts\python.exe` directly |
| Tray icon is red | port busy, `app.py` crashed or files missing: the balloon shows the last log lines; *Apri log server* opens `whisper_server.log` |

## Project layout

```
app.py              server (FastAPI + uvicorn): Whisper, segmentation, API, LLM rewriting, Obsidian export
static/index.html   self-contained frontend served on "/"
verify.py           end-to-end test suite
WHISPER.bat         double-click launcher (Ollama if needed, server, browser)
build_tray.bat      compiles tray/WhisperTray.cs into WhisperTray.exe
tray/WhisperTray.cs System Tray launcher source
examples/mic_cli.py original terminal-only prototype (needs `pip install sounddevice`)
.env.example        documented configuration
```

## License

[MIT](LICENSE)

## Release notes

### v0.1.0

First public release.

**What it is**: a local voice-notes tool. Speak in the browser and get a faithful transcript from
`faster-whisper` (`large-v3`, GPU with CPU fallback). Ollama then rewrites it in one of four styles, and you save
the result as a Markdown note in your Obsidian vault. Nothing leaves `localhost`.

**Included**

- Real-time transcription over WebSocket, with Silero VAD, a glossary via `initial_prompt` and hallucination
  filtering.
- Ollama rewriting: *Fedele* (no LLM), *Pulizia*, *Nota* and *Punti chiave*. Any OpenAI-compatible server works.
- Obsidian export with YAML frontmatter and the timestamped transcript in a collapsed callout. Notes are never
  overwritten and paths are protected against traversal.
- A vintage tape-recorder interface: a status band, a dBFS meter with the voice threshold, and reels that spin
  while listening (they follow the audio level and stay still under `prefers-reduced-motion`). Keyboard
  shortcuts are listed under `?`.
- A live log terminal in the page (`/api/logs/stream`, `/api/logs/recent`), with level filters and an unread
  badge for warnings and errors.
- `WhisperTray.exe`, a Windows tray launcher that starts Ollama and the server hidden, shows their status and
  shuts both down cleanly.

**Install and run**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:7b       # optional: enables the LLM styles
WHISPER.bat                  # or WhisperTray.exe (build_tray.bat / Releases)
```

Open http://localhost:8000, press **Avvia** and speak. The first start downloads `large-v3` (~3 GB).
