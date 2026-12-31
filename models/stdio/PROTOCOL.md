# LiteRT Omni Stdio Protocol & Runner Plugin Specification (v1)

> **Experimental.** This protocol and the plugin interface can change at any
> time, also in incompatible ways. `version: 1` and `api_version = 1` are only
> compatibility checks: both sides have to use the same number. They do not
> promise that the interface is stable.

This document defines the contract for integrating a model runner with LiteRT
CLI (`litert run` and `litert serve`). Use it when:

- Linking a LiteRT Omni C++ model into a standalone binary via
  `omni_stdio_binary`.
- Implementing a custom native binary (C++, Rust, Go, etc.) that speaks the
  `omni_stdio` v1 JSON-lines protocol.
- Packaging a standalone Python runner plugin (`litert_cli.runners`) for
  `litert plugin install`.

Use [`verify_omni_stdio.py`](verify_omni_stdio.py) to verify that a binary,
plugin index, or running `litert serve` endpoint conforms to this specification.

---

## 1. Choosing an Integration Path

| Scenario | Recommended Path | Protocol Code You Write |
| :--- | :--- | :--- |
| Model uses LiteRT Omni (`OmniEngine` + `OmniRegistry`) | Link `omni_stdio_binary` in `BUILD` (`//models/stdio/omni:omni_stdio.bzl`) | None for stdio; optional lightweight Python adapter if custom chat/tool formatting is needed |
| Custom native runtime (non-Omni binary) | Implement `omni_stdio` v1 wire protocol (§2) + thin `EngineRunner` plugin (§3) | JSON-lines loop over stdin/stdout + ~50–150 lines of Python |
| Existing OpenAI-compatible HTTP server | Implement `ServerRunner` (`litert_cli.runners`, §3) | ~30 lines of Python returning the server command (no stdio protocol needed) |

---

## 2. `omni_stdio` Wire Protocol (`version: 1`)

The reference implementation is [`omni/omni_stdio.h`](omni/omni_stdio.h),
[`omni/omni_stdio.cc`](omni/omni_stdio.cc), and
[`omni/omni_stdio_main.cc`](omni/omni_stdio_main.cc).

### 2.1 CLI Flags

A conformant binary MUST accept the following flags:

| Flag | Type | Default | Semantics |
| :--- | :--- | :--- | :--- |
| `--list_models` | bool | `false` | Print registered model names (one per line) to stdout and exit `0` without loading weights. |
| `--serve_stdio` | bool | `true` | Run the persistent stdio JSON-lines server loop. |
| `--model_path` | string | `""` | Path to the local model bundle (e.g., `.litertlm`). |
| `--model_name` | string | `""` | One of the names from `--list_models`. If empty, infer from `--model_path` if supported. |
| `--backend` | string | `"cpu"` | `"cpu"` or `"gpu"`. |
| `--gpu_precision` | string | `"fp32"` | `"fp32"` or `"fp16"` (may be ignored when `--backend=cpu`). |
| `--num_threads` | int | `4` | CPU worker thread count. |
| `--cache_dir` | string | `""` | Directory for compiled shader/weight caches, or `:nocache` to disable disk caching. |

Model-specific flags MAY be added (for example,
`--<model>_max_num_tokens`), provided all standard flags above remain accepted.

### 2.2 Framing & Process Lifecycle

- **Encoding**: UTF-8. Every request on `stdin` and every protocol response on
  `stdout` is a **single-line JSON object** terminated by `\n`.
- **Response prefix (`@@ `)**: Every protocol line written to `stdout` MUST
  start with the 3-character prefix `@@ ` followed by a single JSON object and
  `\n` (flushed immediately). Callers MUST ignore `stdout` lines that do not
  start with `@@ ` because native libraries or delegates may write diagnostic
  output to `stdout`.
- **Logs**: Diagnostic logs SHOULD be written to `stderr`.
- **Binary payloads**: Encoded as standard Base64 strings inside JSON fields.
- **Execution model**: One model stays loaded across requests. Requests are
  processed sequentially (one at a time, in arrival order).
- **Shutdown**:
  - If model loading fails, write a concise human-readable reason to `stderr`,
    emit no `ready` line, and exit with a **non-zero** status code.
  - When `stdin` reaches EOF, finish cleanly and exit with status code **`0`**.

### 2.3 Startup Handshake

Immediately after the model finishes loading and is ready to serve requests,
emit exactly one handshake line:

```json
@@ {"ready": true, "version": 1}
```

- `ready` (bool, required): MUST be `true`.
- `version` (int, required): MUST be `1`.
- `voices` (array of strings, optional): Present for TTS models that expose a
  fixed list of built-in voice names.

### 2.4 Request Schemas

Every request SHOULD include an integer `"id"` (`>= 0`; defaults to `0` if
omitted or wrong type). Unknown fields or fields of the wrong type are ignored
unless explicitly validated below.

#### Speech-to-Text (`Speech2TextSessionConfig`)

```json
{"id": 1, "audio_file": "<base64 WAV, FLAC, or MP3>", "language": "en"}
```

- `audio_file` (string, required): Base64-encoded WAV, FLAC, or MP3 audio file.
- `language` (string, optional): BCP-47 / ISO language hint (e.g., `"en"`,
  `"zh"`).

#### Text-to-Speech (`Text2SpeechSessionConfig`)

```json
{"id": 2, "text": "Hello world.", "voice": "af_heart", "language": "en-US"}
```

- `text` (string, required, non-empty): Text to synthesize.
- `voice` (string, optional): Plain voice identifier (see §2.7 security rules).
- `language` (string, optional): Defaults to `"en-US"` when omitted.

#### Text-to-Image (`Text2ImageSessionConfig`)

```json
{"id": 3, "text": "a red fox", "width": 512, "height": 512, "steps": 4, "seed": 7}
```

- `text` (string, required, non-empty): Image prompt.
- `width`, `height` (int `>= 1`, optional): Output dimensions. Models that only
  support fixed dimensions MUST return an `"error"` when given an unsupported
  size rather than silently ignoring it.
- `steps` (int `>= 1`, optional): Diffusion/inference step count.
- `seed` (unsigned int `>= 0`, optional): RNG seed (`0` or omitted leaves seed
  selection to the model).

#### Any-to-Any Chat (`Any2AnySessionConfig`)

```json
{
  "id": 4,
  "system": "You are a helpful assistant.",
  "messages": [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
        {"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}},
        {"type": "text", "text": "Describe what you see and hear."}
      ]
    }
  ],
  "generate_audio": true,
  "voice": "default",
  "language": "en",
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "seed": 7
}
```

- `messages` (non-empty array of message objects, required): OpenAI-style
  conversation turns without `"system"` messages (pass system instructions in
  top-level `"system"`). Each message's `content` may be a string or an array of
  typed content parts (`text`, `image_url`, `input_audio`).
  - `image_url.url` MUST be a Base64 `data:` URL (`data:<mime>;base64,<data>`).
  - `input_audio.format`: `"wav"`, `"flac"`, `"mp3"`, or `"pcm"` / `"pcm16"`
    (16-bit mono little-endian PCM, with optional positive integer
    `"sample_rate"`, defaulting to `16000` Hz).
  - Note: In the reference `omni_stdio` implementation, media parts
    (`image_url`, `input_audio`) are forwarded from the last message; earlier
    turns contribute text history. Plugins that need earlier images across turns
    may re-attach them into the last message.
- `generate_audio` (bool, optional, default `false`): Whether to synthesize
  spoken audio alongside text.
- `voice`, `language`, `max_tokens` (`>= 1`), `temperature`, `top_p`,
  `top_k` (`>= 1`), `seed` (`>= 0`): Optional generation parameters.

### 2.5 Response Frames

For each request, the server emits zero or more payload frames followed by
**exactly one** terminal frame (`finish` or `error`), all carrying the request's
`"id"`:

| Frame Type | JSON Shape | Details |
| :--- | :--- | :--- |
| Text chunk | `@@ {"id": 1, "text": "..."}` | UTF-8 text fragment; concatenate in order. |
| Audio chunk | `@@ {"id": 1, "audio": "<b64>", "sample_rate": 24000}` | Raw mono 16-bit signed little-endian PCM (no WAV header); `sample_rate` in Hz (`> 0`). |
| Image output | `@@ {"id": 1, "image": "<b64>"}` | Complete PNG file bytes (starts with `\x89PNG\r\n\x1a\n`). |
| Normal end | `@@ {"id": 1, "finish": "stop"}` | Request completed normally. |
| Cancelled end | `@@ {"id": 1, "finish": "cancelled"}` | Request ended early due to cancellation (§2.6). |
| Per-request error | `@@ {"id": 1, "error": "<message>"}` | Request failed (bad input or inference error). **The server MUST stay alive** and continue accepting subsequent requests. |

### 2.6 Cancellation

A caller may cancel an in-flight request by writing either of the following
lines to `stdin`:

```text
cancel
```

or

```json
{"cancel": 1}
```

A conformant server reads `stdin` concurrently (e.g., on a dedicated reader
thread) so cancellation is observed immediately while a request is executing.
At the latest after the current output step completes, the server MUST stop
generating and emit `@@ {"id": <id>, "finish": "cancelled"}`. Cancelling a
request that has already finished MUST be a no-op and MUST NOT cancel the next
request.

### 2.7 Security & Validation Rules

Conformant binaries MUST enforce these input checks and return a per-request
`{"id": ..., "error": "..."}` frame on violation (never crashing):

1. **No path traversal in `voice`**: Reject any `voice` containing `/`, `\`,
   or `..` (and reject unknown names when `voices` is populated).
2. **No remote URL fetching in `image_url`**: Only accept `data:...;base64,...`
   URLs; reject `http://`, `https://`, `file://`, and local paths.
3. **Malformed JSON / missing required fields**: Invalid JSON lines, non-object
   JSON, invalid Base64, or missing required fields (`messages`, `text`,
   `audio_file`) MUST return an `error` frame without terminating the process.

---

## 3. LiteRT CLI Runner Plugin Contract (`api_version = 1`)

To make a model discoverable by `litert run` and `litert serve` without
modifying LiteRT CLI, publish a Python package with an entry point in group
`litert_cli.runners`:

```toml
[project.entry-points."litert_cli.runners"]
my-model = "my_plugin:MyRunner"
```

### 3.1 Python Runner Classes

- **`EngineRunner` + `Engine`** (recommended for `omni_stdio` binaries):
  - Set class attribute `api_version = 1` (literal integer, checked by LiteRT
    CLI on discovery).
  - `match(self, model: str) -> runners.ModelInfo | None`: Fast, side-effect-free
    match against model alias, Hugging Face repo ID, or local path. Declare
    supported APIs and accepted request option keys in `ModelInfo(apis=...,
    settings=..., served_name=...)`.
  - `load(self, model: str, settings: runners.Settings) -> runners.Engine`:
    Resolve/download binary and weights, start the resident process, and return
    an `Engine` subclass implementing each declared API method:
    - `chat_completions(request)` → yields dicts with any of `content`,
      `reasoning_content`, `tool_calls`, `audio` (+ `sample_rate`),
      `finish_reason`, `usage`
    - `audio_transcriptions(request)` → yields `{"text": str}`
    - `audio_speech(request)` → yields `{"audio": bytes, "sample_rate": int}`
    - `images_generations(request)` → yields `{"image": bytes}` (PNG)
    - `embeddings(request)` → yields `{"embedding": list[float]}`
  - Raise `ValueError` for invalid user requests (engine stays usable) and
    `runners.Error` for fatal engine failures.
  - Handle `GeneratorExit` cleanly (send `cancel` to the subprocess) and stop
    the subprocess in `close()`.
- **`ServerRunner`**:
  - Alternative when you already ship an OpenAI-compatible HTTP server.
    Implement `match()` and `server(model, port, settings) -> runners.Server`.
    Works with `litert serve`.

### 3.2 Plugin Distribution (`index.json`, `schema: "0.1"`)

`litert plugin install <https-url-to-index.json>` consumes the v0.1 index
schema:

```json
{
  "schema": "0.1",
  "plugins": [
    {
      "id": "my-model",
      "version": "0.1.0",
      "description": "Short description of the runner plugin.",
      "packages": [
        {
          "platform": "any",
          "arch": "any",
          "url": "my_plugin-0.1.0-py3-none-any.whl",
          "sha256": "<64 lowercase hex chars>"
        }
      ]
    }
  ]
}
```

- `schema`: MUST be `"0.1"`.
- `platform`: `"any"`, `"linux"`, `"macos"`, or `"windows"`.
- `arch`: `"any"`, `"x86_64"`, or `"arm64"`.
- `url`: Relative to `index.json` or an `https://` URL (`http://` is rejected).
- `sha256`: 64 hex characters (strongly recommended for all remote packages).
- **Windows GPU note**: Direct3D 12 WebGPU requires `webgpu_dawn.dll`,
  `dxcompiler.dll`, and `dxil.dll` beside the `.exe`. Open-source distributions
  may bundle `webgpu_dawn.dll` (e.g., in a `.zip` alongside the `.exe`), while
  Microsoft's `dxcompiler.dll` and `dxil.dll` should not be redistributed and
  should instead be discovered locally (e.g., from an installed `litert-lm`
  package or the Windows 10/11 SDK).

---

## 4. Conformance Verification

Run [`verify_omni_stdio.py`](verify_omni_stdio.py) (zero external dependencies;
Python 3.11+ stdlib only):

```bash
# 1. Verify an omni_stdio v1 binary directly
python3 models/stdio/verify_omni_stdio.py binary \
  --binary ./my_model_stdio \
  --model_path /path/to/model.litertlm \
  --model_name my-model \
  --task chat \
  --backend gpu

# 2. Verify a plugin index.json (schema 0.1, URLs, SHA-256, platform tags)
python3 models/stdio/verify_omni_stdio.py index \
  --index /path/to/dist/index.json

# 3. Verify an installed litert_cli.runners plugin (+ optional live litert serve endpoint)
python3 models/stdio/verify_omni_stdio.py plugin \
  --runner my-model \
  --model my-model \
  --base_url http://127.0.0.1:8000/v1
```

Pass `--json` to any subcommand for machine-readable CI output.
