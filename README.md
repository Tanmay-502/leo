# Leo

Leo is a privacy-first Windows desktop assistant. Text reasoning runs locally through Ollama, explicit facts and recent conversation are stored in SQLite, and optional tools connect to Google, weather, web search, news, and safe application launching.

## Capabilities

- Local Ollama conversation with bounded context and tool calling
- Explicit memory: remember, list, delete, and clear facts through the memory service
- Offline speech output through `pyttsx3`; optional Edge TTS provider for natural online voices
- Local faster-whisper speech recognition when microphone dependencies are installed
- Google Calendar and Gmail integrations with OAuth
- Weather, web search, RSS news, and a safe application registry
- Dark Tkinter status popup for listening, thinking, speaking, idle, and error states

Internet is required for Google, weather, search, news, and Edge TTS. Ollama inference, SQLite memory, and offline TTS do not require internet after setup.

## Requirements and installation

Windows 10/11, Python 3.10+, and at least 8 GB RAM are recommended.

Create an isolated environment and install the complete tested dependency set:

```powershell
git clone https://github.com/Tanmay-502/leo.git
cd leo
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

The required core runtime is `langchain-core`, `langchain-ollama`, `langgraph`, `ollama`, `python-dotenv`, `requests`, and `numpy`. Voice input additionally uses `faster-whisper`, `sounddevice`, and `soundfile`; offline speech uses `pyttsx3`; optional online speech uses `edge-tts`; Google Calendar/Gmail use the `google-api-*`, `google-auth*`, and `google-auth-oauthlib` packages; search and news use `ddgs` and `feedparser`. All are listed in `requirements.txt`. The full install is recommended because it enables complete application testing, while the app still reports actionable messages when optional integrations are unavailable.

Install [Ollama](https://ollama.com), start it, and download the configured model:

```powershell
ollama pull llama3.2
```

Run text or voice mode:

```powershell
.\venv\Scripts\python.exe -m core.agent
.\venv\Scripts\python.exe -m core.voice_loop
.\run_leo.bat
```

`run_leo.bat` resolves the project directory, verifies the project-local
virtual environment and LangGraph/Ollama imports, then opens the full desktop
chat interface. Running `.\venv\Scripts\python.exe -m core.ui` is the equivalent
direct command. `core.voice_loop` remains the terminal-driven voice mode with a
compact floating status popup. The desktop UI uses the real
LangGraph/Ollama graph, SQLite history, memory tools, microphone callback, and
TTS provider; it does not use a separate mock chat backend.

### Desktop UI shortcuts

- **Enter** sends the current message.
- **Shift+Enter** inserts a newline.
- **●** starts a background microphone capture.
- **New conversation** clears SQLite conversation history after confirmation.
- **Memories** lists, adds, and deletes explicit saved facts.

## Configuration

Edit `.env` to change `LEO_INFERENCE_PROVIDER` (`ollama` by default; Groq inference remains blocked until H3.3), `LEO_CLOUD_ENABLED` (`false` by default), `LEO_OLLAMA_MODEL`, `LEO_GROQ_MODEL` (default `openai/gpt-oss-120b`), `LEO_OLLAMA_URL`, `LEO_OLLAMA_KEEP_ALIVE` (finite Ollama duration, default `5m`), `LEO_TOOL_LOOP_LIMIT` (1–10 tool calls per request, default `4`), `LEO_DB_PATH`, `LEO_MIC_INDEX`, `LEO_WHISPER_MODEL`, `LEO_TTS_PROVIDER` (`offline` or `edge`), speech voice/rate, history limits, approval timeout (1–3600 seconds; default 120), and Google credential paths. Cloud inference is disabled by default. The Groq adapter is implemented and tested directly, but provider selection remains fail-closed until H3.3 adds per-request consent and strict context isolation. The default model ID is currently listed by Groq as a production model in [Groq's model list](https://console.groq.com/docs/models); model availability can change.

Groq API keys belong only in Windows Credential Manager through Leo's credential-storage API. Do not put API keys in `.env`, source code, or logs. If Windows Credential Manager is unavailable, Leo fails closed rather than using another storage method. Groq cloud usage may be billable; check current model pricing and account limits before enabling it. H3.2 does not send Groq inference requests, implement consent UI, or filter cloud context. Groq requests have no automatic retries and never fall back to Ollama; Ollama remains the default local provider.

`LEO_OLLAMA_KEEP_ALIVE` accepts positive integer seconds or finite Ollama duration strings such as `300`, `5m`, `1h30m`, or `30s`. `0`, `-1`, blank values, and indefinite retention are not accepted. The setting retains the selected Ollama model in memory for the configured duration after generation; it does not preload a model during startup and does not force model unloading.

Leo uses an unbound model for ordinary conversation. Registered tools are bound only when a deterministic intent rule recognizes an explicit supported request; ambiguous or unsupported requests stay on the normal conversation path. Routing is intentionally conservative and English phrase-based, so rephrase unsupported live-data requests explicitly. Tool-call names and arguments are checked against the selected registered tool schemas, and `LEO_TOOL_LOOP_LIMIT` bounds tool executions per request.

## Google setup

Create an OAuth Desktop application in Google Cloud Console, enable Calendar and Gmail APIs, and download the client file as `credentials.json` (or set `LEO_GOOGLE_CREDENTIALS`). Leo creates `token.json` after the first browser login. These files are private and ignored by Git. The desktop UI requires explicit confirmation in a Leo approval dialog before sending email or creating a calendar event. Read-only Calendar and Gmail tools do not prompt. Text and terminal voice modes have no approval dialog and fail closed for these write actions.

## Testing and troubleshooting

```powershell
python -m pytest -q
python -m compileall -q core
```

Tests use mocks and temporary databases; they do not need a microphone, Google account, Ollama server, or live internet. If Ollama is unavailable, install it, start the service, and run `ollama pull <model>`. Verify the Python adapter with `.\venv\Scripts\python.exe -c "import langchain_ollama, langgraph"`. If voice input fails, verify the microphone index and Windows permission. Offline speech output requires the `pyttsx3` dependency and a Windows speech engine; Edge TTS requires internet and may be unavailable when the provider rejects a request. Runtime exceptions are written to the local, ignored `leo.log` file without recording environment variables or credentials.

## Packaging and privacy

For a Windows build, use PyInstaller after validating the development install (`pyinstaller --onefile --windowed -n Leo core/voice_loop.py`). Keep the database and credentials outside the bundled executable, do not bundle multi-gigabyte Whisper/Ollama models, and provide them separately. Review the generated build on a clean Windows machine before distribution.

Leo never accepts arbitrary shell commands from natural language. Do not commit `.env`, OAuth credentials, tokens, databases, or model files.

Known limitations: hardware audio and Windows speech engines need platform-specific verification; Google OAuth requires user setup; external services can be unavailable or rate-limited; no installer or signed executable is included yet.
