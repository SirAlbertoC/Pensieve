# Pensieve

Local voice notes for Windows, in the spirit of [AudioPen](https://audiopen.ai/). Speak into your browser and Pensieve:

1. **transcribes** you live with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`large-v3-turbo`);
2. **rewrites** the transcript into a clean note with a local LLM through [Ollama](https://ollama.com) (optional);
3. **exports** the result as Markdown, straight into your **Obsidian** vault if you use one.

Audio, transcripts and notes are processed on your own machine. The network is used to download models and, when a
Whisper model loads, to check Hugging Face for updates (set `HF_HUB_OFFLINE=1` after the first download to skip that).
If you point `LLM_BASE_URL` at a remote server, transcripts are sent there.

![Pensieve recording in the dark theme: tape reels, live transcript, rewritten note, level meter and spectrum](docs/images/pensieve-dark.png)

<details>
<summary>More screenshots: light theme and loading screen</summary>

![The same workspace in the light theme](docs/images/pensieve-light.png)

![Loading screen shown while the page connects to the server](docs/images/pensieve-boot.png)

</details>

<!-- STILL TO CAPTURE: add the files, then move each image line out of this comment.
     Use docs/images/, and capture the current UI with a demo note (no private text or vault paths).

![Recording: live preview and tape reels](docs/images/recording.gif)
![Saved note in Obsidian](docs/images/obsidian.png)
-->

## Features

- **Live transcription** with a provisional preview while you speak; the text settles at each pause. You can also
  import an audio or video file.
- **Four rewrite styles**:

  | Style | API id | What it does |
  |---|---|---|
  | **Verbatim** | `fedele` | No LLM: only fixes spacing and capitalisation. Works with Ollama off |
  | **Clean** | `pulizia` | Removes fillers, repetitions and false starts; applies spoken self-corrections |
  | **Note** | `nota` | Reorganises into fluent paragraphs |
  | **Key points** | `punti` | Title, bullet points and action items |

- **Glossary**: list names and acronyms to steer Whisper's spelling.
- **Obsidian export**: YAML frontmatter plus the original timestamped transcript in a collapsed callout. Never
  overwrites an existing note. Without a vault, download the `.md`.
- **Live log panel** in the page, **keyboard shortcuts** (press `?`), and a small **Windows tray launcher**.

## Architecture

```
Browser (static/index.html)
   │  WebSocket /ws: PCM float32, mono, 16 kHz          ▲ partial / segment JSON
   ▼                                                    │
FastAPI + uvicorn (app.py) ── pause-based segmenter ── faster-whisper / CTranslate2 (CUDA or CPU)
   │
   ├── /api/rewrite ───── Ollama or any OpenAI-compatible server (optional)
   └── /api/obsidian/* ── Markdown file in your vault

WhisperTray.exe (C#, .NET Framework 4) starts Ollama and app.py hidden, and watches /health
```

One Python file, one HTML file, no build step and no database.

## Requirements

- Windows 10 / 11. The server has no Windows-only dependency, but it has only been tested on Windows; the launchers
  are Windows-only.
- Python 3.11 – 3.13 (developed on 3.13).
- An NVIDIA GPU is recommended. Developed on an 8 GB RTX 3070 Ti, where `large-v3-turbo` and `qwen2.5:7b` together
  nearly fill the VRAM. CPU works, but is slower.
- Optional: [Ollama](https://ollama.com/download) for the Clean, Note and Key points styles.

## Setup

```powershell
git clone https://github.com/SirAlbertoC/Pensieve.git
cd Pensieve
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# NVIDIA GPU: CUDA 12 libraries (skip on CPU)
.\.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"

ollama pull qwen2.5:7b        # optional, LLM styles
copy .env.example .env        # optional, see Configuration
```

## Run

```powershell
.\.venv\Scripts\python.exe app.py --language en
```

**The default language is Italian (`it`)**: pass `--language en` (or `auto`), or pick it under *Input settings* in the
page, which remembers your choice.

Open **http://localhost:8000**. The first start downloads `large-v3-turbo` (~1.6 GB).

> **The page starts recording by itself** as soon as the model is ready and the browser has microphone permission.
> Open http://localhost:8000/?autostart=0 to start manually instead.

Press **REC** / **Stop** or `Space`. The note is then rewritten automatically if the LLM is available.

Two other ways to start it on Windows:

- **`Pensieve.bat`**: double-click. Starts Ollama if needed, the server and the browser. It forwards its arguments,
  e.g. `Pensieve.bat --language en`.
- **`WhisperTray.exe`**: run `build_tray.bat` once to compile it (it uses the `csc.exe` shipped with Windows), then
  double-click it. It must stay in the project folder.

## Verify

Syntax check:

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py
```

End-to-end suite, in a second terminal while the server is running:

```powershell
.\.venv\Scripts\python.exe verify.py                # must end with "TUTTO FUNZIONA" ("everything works")
.\.venv\Scripts\python.exe verify.py --skip-mock    # skip the second server instance with a mock LLM
.\.venv\Scripts\python.exe verify.py --wav my.mp3 --language en   # your own audio, no accuracy check
```

It synthesises Italian speech with Windows TTS (so the default run needs an Italian voice installed) and checks word
error rate, WebSocket streaming, input validation, rewriting, and Obsidian export in a temporary vault. Its output is
in Italian. The full run downloads the `tiny` model (~75 MB).

## Configuration

Set environment variables in the shell or in a `.env` file next to `app.py` (see [`.env.example`](.env.example)). Real
environment variables win over `.env`, and command-line flags win over both.

| Variable | Default | Notes |
|---|---|---|
| `WHISPER_MODEL` | `large-v3-turbo` | same as `--model` |
| `WHISPER_COMPUTE_TYPE` | `auto` | same as `--compute-type` |
| `LLM_BASE_URL` | `http://localhost:11434` | any OpenAI-compatible server, e.g. LM Studio `http://localhost:1234` |
| `LLM_MODEL` | `qwen2.5:7b` | any installed model can also be picked in the page |
| `LLM_API_KEY` | `ollama` | only for servers that require one |
| `LLM_TIMEOUT` | `180` | max seconds per rewrite |
| `OBSIDIAN_VAULT_DIR` | *(empty)* | absolute vault path proposed in the page |
| `OBSIDIAN_SUBFOLDER` | `Inbox/Voice Notes` | folder inside the vault; empty = vault root |

| Flag | Default | Notes |
|---|---|---|
| `--port` | `8000` | the tray launcher always uses 8000 |
| `--host` | `127.0.0.1` | see the warning under [Known limitations](#known-limitations) before changing it |
| `--model` | `large-v3-turbo` | `tiny`, `base`, `small`, `medium`, `large-v3`…; also switchable in the page |
| `--device` | `auto` | `auto`, `cuda`, `cpu` |
| `--compute-type` | `auto` | `int8_float16`, `float16`, `float32`, `int8` |
| `--language` | `it` | language code or `auto`; also switchable in the page |
| `--beam-size` | `5` | for final segments; live previews use 1 |
| `--rms-threshold` | `0.015` | voice threshold; slider in the page |
| `--silence` | `0.4` | seconds of silence that close a segment |
| `--max-segment` | `8` | max segment length in seconds |

## Troubleshooting (Windows / CUDA)

With `--compute-type auto`, the server tries these at model load, in order, and logs why each one failed:

| Device | Order on Windows |
|---|---|
| CUDA | `int8_float16` → `float16` → `float32` |
| CPU | `int8` → `float32` |

`int8_float16` comes first on Windows because `float16` could trigger cuBLAS failures during live use on the
development machine. The active device and type are shown at the top of the page and in `/health`.

| Problem | What to do |
|---|---|
| It runs on CPU although you have an NVIDIA GPU, or `cublas64_12.dll` / `cudnn` is not found | Install the CUDA libraries from [Setup](#setup) and restart. They are loaded from the venv first; if missing, Pensieve tries the CUDA 12 cuBLAS bundled with Ollama |
| `CUBLAS_STATUS_…` or `CUDA illegal instruction` while transcribing | Restart the server: the CUDA context does not recover and there is **no automatic CPU fallback after loading**. If it returns, try `--compute-type float32` (more VRAM), then `--device cpu` |
| Out of memory, or very slow rewrites on 8 GB | Use `qwen2.5:3b`, a smaller Whisper model, or `ollama stop qwen2.5:7b` before switching LLM |
| Too slow on CPU | `--device cpu --model small` (or `base`) |
| Long recordings are cut off in the rewrite | Ollama's context is too small: set `OLLAMA_CONTEXT_LENGTH=16384` for Ollama, then restart it |
| The page asks you to click before recording starts | The browser blocks audio until you interact with the page: click anywhere |
| Port 8000 is busy | `python app.py --port 8001`, or close the other process |
| Tray icon is red | Right-click → *Open server log* |

## Known limitations

- **Single user, localhost only.** There is no authentication or TLS. `--host 0.0.0.0` lets anyone on your network use
  the API, including writing notes into folders the server can reach. Browsers also block the microphone on plain
  `http://` addresses other than localhost.
- **Transcripts appear in the logs.** Recognised text is printed to the console and, with the tray launcher, to
  `whisper_server.log` (git-ignored). Remove it before sharing logs.
- **Italian leftovers.** The UI is in English, but `Pensieve.bat`, `verify.py`, code comments, the LLM prompts and the
  headings in exported notes are still Italian. Italian is also the most tested language.
- **8 GB GPUs are tight.** With `qwen2.5:7b` loaded next to `large-v3-turbo`, video memory can run out: live
  transcription slows down and the first words can take many seconds to appear. Ollama keeps a model loaded for about
  5 minutes after a rewrite. Run `ollama stop qwen2.5:7b` before recording, or use a smaller model.
- **LLM rewrites can be wrong.** The prompt forbids inventing facts, but a small local model can still drop or change
  details. The verbatim transcript is always kept next to the rewrite.
- Whisper can invent phrases on silence. Common ones are filtered, so a genuine short "thanks for watching" may be
  dropped too.
- No speaker diarisation and no synced history: the current session lives in the browser's local storage.

## Roadmap

Ideas, not promises:

- English prompts, note headings and test output
- Recover from a CUDA failure without a manual restart
- Automated checks in CI, and testing on Linux and macOS
- A setting to keep transcript text out of the logs

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | status, model, device, LLM config |
| GET | `/api/models` | Whisper models and the active one |
| POST | `/api/model` | `{"model": "large-v3-turbo"}` |
| POST | `/api/transcribe?language=en&initial_prompt=...` | body = raw audio file bytes (max 100 MB) |
| GET | `/api/styles` | rewrite styles |
| GET | `/api/llm/status` | LLM reachability and installed models |
| POST | `/api/rewrite` | `{"text", "style": "fedele\|pulizia\|nota\|punti", "model"?, "language"?}` (language is detected from the text if omitted) |
| GET | `/api/obsidian/config` | vault defaults |
| POST | `/api/obsidian/markdown` | builds a note without saving it |
| POST | `/api/obsidian/save` | writes a note into the vault |
| GET | `/api/logs/recent`, `/api/logs/stream` | server log, local machine only |
| WS | `/ws` | live transcription |

On `/ws` the client sends binary float32 little-endian mono 16 kHz chunks (max 2 s each) and the text messages
`{"type":"config","language":"en","rms_threshold":0.015,"initial_prompt":"..."}`, `{"type":"flush"}` and
`{"type":"ping"}`. The server replies with `ready`, `config_ok`, `status`, `partial`, `segment`, `flushed`, `pong` or
`error`.

## Project layout

```
app.py               server: transcription, rewriting, Obsidian export, API
static/index.html    self-contained frontend
pensieve_logo.png    logo and favicon
verify.py            end-to-end test suite
Pensieve.bat         double-click launcher
build_tray.bat       compiles tray/WhisperTray.cs into WhisperTray.exe
examples/mic_cli.py  original terminal prototype (needs `pip install sounddevice`)
.env.example         documented configuration
```

## License

[MIT](LICENSE). Release notes are on the [Releases](../../releases) page.
