# vLLM Hub

A local web UI for running models on Windows, Linux, or macOS. Pick a model and
the hub downloads and serves it with an OpenAI-compatible API. NVIDIA hosts use
[vLLM](https://docs.vllm.ai); other hosts automatically use
[Docker Model Runner](https://docs.docker.com/ai/model-runner/), including native
Metal acceleration on Apple Silicon and supported CPU/GPU backends on Linux.
There is one Compose file and no platform-specific setup flag.

## Features

- **Automatic backend and catalog**: GPU-rated CUDA coding models on NVIDIA hosts; portable GGUF recommendations on Model Runner hosts, without misleading VRAM-fit claims.
- **Search Hugging Face** or paste a model reference.
- **Pull progress**: file bytes, speed and ETA, with cancel. The Library refreshes on completion even after a reload or missed poll. Each model appears once in the Library, including while downloading. Run another cached model while a download continues in the background; **Download & run** still switches to the new model when it finishes. Already-cached files are skipped. Hugging Face snapshots verify selected files before becoming available; Model Runner downloads verify that the model was registered.
- **Run / Stop** with automatic context defaults and backend-specific configuration. CUDA vLLM also sets GPU memory use, KV-cache dtype, tool-call and reasoning parsers per model family; you can enable CUDA graphs, raise parallel requests and turn on MTP speculative decoding ([serving settings](#serving-settings)).
- **Local models**: list and delete what's cached.
- **Quick test chat** on either backend; live vLLM logs on CUDA.
- **Activity**: live tokens/s and active requests while a model is serving (plus KV-cache use on CUDA), with callers and recent requests one click away. Works with CUDA vLLM and Docker Model Runner.

For Hugging Face snapshots, progress counts reconstructed file bytes rather
than counting network transfers again. **Finalizing snapshot** means the bytes
are present but Hugging Face is still finishing and verifying the snapshot;
the model is available only after that completes.

## Screenshots

| Overview | Connect Copilot |
| --- | --- |
| [![Overview: running model, GPU and library](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/overview.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/overview.png) | [![Copy-paste commands for Copilot CLI, app and SDK](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/connect.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/connect.png) |
| **Discover models** | **Run a model** |
| [![Search Hugging Face and recommendations rated for your GPU](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/discover.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/discover.png) | [![Run dialog with context and GPU memory settings](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/run.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/run.png) |
| **Playground** | **Console** |
| [![Quick test chat with tokens per second](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/playground.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/playground.png) | [![Live vLLM logs](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/console.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/console.png) |
| **Activity** | |
| [![Live throughput, callers and recent requests](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/activity.png)](https://raw.githubusercontent.com/mitch-b/vllm-hub/ui-screenshots/main/activity.png) | |

These images are rendered from mocked data by CI and refresh automatically when UI changes merge.

## Quick start

Requirements: Docker. NVIDIA inference needs the NVIDIA container runtime
(Docker Desktop + WSL2 on Windows). On Apple Silicon, enable Docker Model Runner
once in Docker Desktop **Settings > AI**, including **host-side TCP support** for
Copilot access. The equivalent command on Docker Desktop is:

```bash
docker desktop enable model-runner --tcp=12434 --cors=none
```

On Linux without an NVIDIA runtime, install Docker's `docker-model-plugin`
package and run `docker model install-runner` once.

No clone needed. Grab the compose file and start it; it pulls the published image `ghcr.io/mitch-b/vllm-hub`:

**macOS / Linux**

```bash
mkdir -p vllm-hub && cd vllm-hub
curl -fsSLO https://raw.githubusercontent.com/mitch-b/vllm-hub/main/compose.yml
docker compose up -d
```

**Windows (PowerShell)**

```powershell
mkdir vllm-hub; cd vllm-hub
curl.exe -fsSLO https://raw.githubusercontent.com/mitch-b/vllm-hub/main/compose.yml
docker compose up -d
```

From a clone, `docker compose up -d` does the same; add `--build` to run your local source instead.

Open <http://localhost:7860>. To reuse an existing Hugging Face cache, create a `.env` next to `compose.yml` (see [.env.example](.env.example)):

```
HF_CACHE_SOURCE=C:/Users/you/.cache/huggingface
```

Gated models need `HF_TOKEN` in `.env`.

### Automatic platform support

Run the same `docker compose up -d` on every host. The hub no longer requests
an NVIDIA device at startup, so a Mac does not fail with
`failed to discover GPU vendor from CDI: no known GPU vendor found`.

| Available capability | Automatically selected backend | Model cache | Copilot base URL |
|---|---|---|---|
| NVIDIA GPU + container runtime (Linux / Windows WSL2) | CUDA vLLM | Hub's Hugging Face cache | `http://localhost:8000/v1` |
| Docker Model Runner (Apple Silicon / supported Windows and Linux hosts) | Model Runner's native engine | Model Runner's shared model store | `http://localhost:12434/engines/v1` |
| Neither runtime ready | Setup guidance; browsing/downloads remain available | Hub cache until a runtime is ready | Not serving yet |

NVIDIA detection uses a short-lived, network-isolated probe from the already
running hub image. Only the probe and the CUDA model server request GPUs.
Metal hosts skip the NVIDIA probe entirely. Probes are time-bounded and removed
even when Docker refuses GPU access.
Existing NVIDIA installations keep their flags, learned context sizing, and
endpoint. An active native model stays on its backend until stopped.

On a Mac, Model Runner handles Metal access **on the macOS host**, not inside a
Linux container. Its GGUF engine works out of the box on Apple Silicon. Optional
MLX/vLLM Metal models need the corresponding backend installed in Model Runner
(`docker model install-runner --backend vllm`, Docker Desktop 4.62+). The hub
does not install Homebrew packages or launch arbitrary host commands.

The UI chooses the matching model catalog and cache automatically, offers
**Download & run**, **Run**, **Stop**, chat and Connect for both backends, and
hides CUDA-only options, GPU-fit claims and Console on native engines.
Native Auto context uses a conservative 8K default, capped by model metadata;
it does not reuse the CUDA KV-cache estimate or memory utilization flags.
When metadata omits the maximum context, it is reported as unknown rather than
inventing an 8K hard limit; manual context choices are validated by the native engine.
Model size is shown only when the backend reports it. Model compatibility and
tool calling still depend on the selected model and engine.

Native Discover starts with six selected Hugging Face GGUF models for general
chat and coding, from Qwen and Unsloth. Each shows its use case, weight size,
and whether the repository belongs to an official publisher or an established
converter (not the original author). Search respects the selected catalog sort,
labels community uploads, and includes only repositories listing Q4_K_M files.
Community uploads are hidden by default; **Include community uploads** reveals
them without presenting them as official or endorsed.
Weights are not total memory requirements; leave room for macOS and context.
An unavailable recommendation is shown with an explicit verification error,
without hiding the other picks. Paste `hf.co/publisher/model:Q4_K_M` to import
a specific repository; newer architectures may require an updated native engine.

Discover offers **Recommended**, **Popular** (downloads), **Trending** (Hugging
Face's trending score), **Recent** (repository creation), and **Recently updated**.
The sort applies to the full upstream search, not just the loaded rows; choose a
sort without a search term to browse the catalog. Searching while Recommended is
selected uses downloads. Popularity and weight size are not intelligence scores;
benchmark rankings are not currently integrated.

Each result shows its repository's upload and last-update dates (not the original
model's release date; updates may include README edits). Missing dates or model
maximum-context metadata remain **unknown**. CUDA previews fetch small metadata
files (`config.json` and, for packed NVFP4/MXFP4 checkpoints, the safetensors index),
not weights, and show conservative context estimates at 90% GPU
memory, or learned capacity when available, capped by the reported model maximum.
Estimates require known weights and a compatible GPU fit; memory settings,
concurrency and the engine affect actual capacity. Native previews show the
reported GGUF context maximum and an Auto default of up to 8K, not a hardware-fit
claim. Metadata is cached for ten minutes; read failures are logged and surfaced
in model details without preventing catalog browsing.

### Serving settings

On CUDA vLLM, the Run dialog's **Advanced** section (and `POST /api/run`) sets these per model; the choices are remembered for the next run:

| Setting | API field | Auto |
|---|---|---|
| Parallel requests (`--max-num-seqs`, 1–16 in the UI, up to 64 via the API) | `max_seqs` | 2, or 4 with a model recipe. Extra requests queue. Copilot subagents run in parallel, so 4 or more helps. |
| MTP speculative decoding (draft tokens; shown only for checkpoints with MTP heads or a recipe) | `mtp` (`0` = off) | On with a recipe, otherwise off. Drafting ahead usually speeds up replies; MTP capacity is learned separately. |
| CUDA graphs | `graphs` | Off, or on with a recipe. |
| GPU memory share | `util` | Picked for your GPU. |

The context window offers 256K for models that support it. Requests report cached prompt tokens in `usage.prompt_tokens_details` (`--enable-prompt-tokens-details`), so clients can show prefix-cache reads.

### Qwen4

Official `Qwen/Qwen4-*` and `nvidia/Qwen4-*` checkpoints get a recipe automatically, because no stable vLLM release supports Qwen4 yet: the hub pulls vLLM's `qwen4` preview image and applies the `qwen4` reasoning and tool parsers, FP8 KV cache, text-only serving, MTP with three draft tokens and `--trust-remote-code` (which is why only the official publishers qualify). Qwen4 keeps a lookup table of about 20 GB in system RAM, so on unified memory (DGX Spark / GB10) the GPU share defaults to 0.65. Auto context targets 256K on machines with at least 80 GB of GPU memory (64K otherwise); 512K and 1M are selectable.

### Nemotron Super on a 128 GB DGX Spark / GB10

On a single GB10 with at least 110 GiB of unified memory, selecting
`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` automatically applies
[NVIDIA's DGX Spark recipe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4#vllm-on-dgx-spark).
It also appears in Recommended on this hardware. No additional settings are needed:
use **Download & run**, leaving context on **Auto**.

This exact model/hardware combination pins `vllm/vllm-openai:v0.27.1` instead of
the global `VLLM_IMAGE`, sets NVIDIA's Marlin/FlashInfer environment and backends,
FP8 KV cache, FP16 Mamba state, async scheduling, chunked prefill, four sequences,
and the official `super_v3` reasoning and `qwen3_coder` tool parsers. CUDA graphs
default on for this profile (the Advanced switch can still disable them).
MTP uses `nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2` with three draft tokens.
The official reasoning plugin is revision-pinned and loaded from the shared HF
cache. The first start may take longer while the engine image and MTP head download;
download failures appear as startup errors.
Engine preparation remains visible and cancellable before the container exists.
Cancel prevents a late launch, although an in-flight Docker image pull may finish
in the background. The auxiliary MTP checkpoint is hidden from the runnable
Library and cannot be launched as a standalone model.

Auto initially targets **1,000,000 tokens**, explicitly enabling NVIDIA's long-context
extension beyond the config's 262,144 positions. Subsequent Auto runs use learned
KV capacity with the usual 3% margin, capped at 1M. The Run dialog also offers
256K, 512K and 1M choices. This is a recipe target, not a measured fit or speed
guarantee: leave memory for Linux and other applications, unload other models,
and confirm the engine's capacity and a full-length request before relying on 1M.
Long prompt prefill can be slow even when the cache fits.

Packed checkpoints are sized from their safetensors index's stored tensor bytes,
not expanded logical parameter counts. This model is about 74.8 GiB of weights,
not the previously estimated 120.7 GB; runtime allocations, MTP, recurrent state
and KV cache are additional. Missing packed-size metadata is reported as unknown
rather than an incorrect fit verdict. Other GPUs, models and native engines keep
their existing defaults. Context always includes both prompt and generated tokens.

If a runtime is missing, the hub explains the one-time setup and reconnects
when it becomes available. It never changes a running model for an unsupported
start. Native Stop unloads only the model selected in this hub, not other Model
Runner users' models. The selected native model and context survive hub updates;
an interrupted native startup is recovered from Model Runner's actual status.
Model Runner is shared: changing context or stopping a selected model also
affects other clients using that same model.

## Updates

The hub checks GitHub's registry every 30 minutes. When a newer image is published, the version pill in the top bar turns into **Update available**. Click it to see what changed, then **Update now**:

1. The new image downloads in the background while the hub keeps working.
2. A short-lived `vllm-hub-updater` container creates the new hub ahead of time, then swaps it in. The UI is unreachable for about a second and reloads itself.
3. If the new version isn't healthy within two minutes, the previous one is restarted.

Inference runs independently of the hub (a CUDA vLLM container or Model Runner's native engine) and keeps serving throughout, so Copilot sessions aren't interrupted. Updates wait until downloads finish.

Prefer the command line? `docker compose pull && docker compose up -d`. Set `HUB_UPDATE_CHECK=false` to turn off the check, or `HUB_AUTO_UPDATE=true` in `.env` to install new versions automatically (checked every 30 minutes; it waits for downloads to finish).

Images are tagged with their build time in US Central (`20261031-1042` = Oct 31 2026, 10:42 AM), plus `latest`, `sha-<commit>`, and semver for `v*.*.*` git tags. Pin a build with `image: ghcr.io/mitch-b/vllm-hub:20261031-1042` in a compose override; pinned hubs don't self-update.

## Use it from GitHub Copilot

Open **Connect** in the UI while a model is serving. It generates ready-to-paste commands with the right model ID and token limits.
The CLI shell defaults to your client platform (bash/zsh on macOS/Linux,
PowerShell on Windows), with a switch for other shells. The examples below use
CUDA vLLM; native clients use the Model Runner URL and model shown in Connect.

### Copilot CLI

```powershell
$env:COPILOT_PROVIDER_BASE_URL = "http://localhost:8000/v1"
$env:COPILOT_MODEL = "qwen3.6-27b-awq-int4"
$env:COPILOT_PROVIDER_MAX_PROMPT_TOKENS = "24576"   # context minus output
$env:COPILOT_PROVIDER_MAX_OUTPUT_TOKENS = "8192"
copilot --autopilot --yolo -i "your task"   # drop --autopilot/--yolo for a normal session
```

To keep it permanently, add a provider to `~/.copilot/providers.json` (the UI's "Save as provider" tab generates it) and run `copilot --model vllm-hub/<model>`.

### Copilot app

Settings → **Model providers** → **Add provider** → **OpenAI-compatible**. Base URL `http://localhost:8000/v1`, model = the served name, no API key. Then pick it from the model picker. (BYOK in the app is in public preview.)

### Copilot SDK (BYOK)

```ts
provider: { type: "openai", baseUrl: "http://localhost:8000/v1", apiKey: "none" }
// model: the served name shown in the UI, e.g. "qwen3.6-27b-awq-int4"
```

Agentic use needs a tool-calling model and a large context, because Copilot's instructions and tool definitions use a big share of the prompt. CUDA parser flags are set automatically; native tool calling depends on the model and engine. The Connect tab sets output to a quarter of the context (2K–32K) and the prompt to the rest, so requests never overflow it, and warns below 48K.

### Context sizing

The measured KV-cache sizing below applies to CUDA vLLM. Native engines use
the conservative metadata-based context described under Automatic platform support.

The first time a model runs, the hub reads vLLM's measured KV-cache size from its logs and saves it in the `vllm-hub-state` volume. From then on, **Auto** context uses about 97% of that measured capacity (capped at the model's own limit) instead of a conservative estimate. Run a model, then stop and run it again with Auto to use it. For example, a 27B AWQ model on a 24 GB card goes from 32K to about 56K. If you need more context, choose a smaller model: less VRAM for weights means more for context.

A running model restarts with Docker (`unless-stopped`); **Stop** or **Cancel** removes it
and cancels any pending startup so it stays off until you choose **Run** again.
Stopping also clears queued **Download & run** actions without stopping the downloads.
The Console reconnects after a dropped stream or replacement container and reports
connection errors instead of leaving an empty panel.

### Startup feedback

The detailed stages below apply to CUDA vLLM. Native engines show a persisted
startup timer and become ready only when Model Runner confirms the model is loaded.

While a model starts, the timer uses Docker's actual start time, so refreshing the page
or restarting the hub does not reset it. A new model container or Docker restart starts
a new timer. Before Docker starts the container, the UI says **Waiting for container**.

Startup stages (weight loading, warm-up, compilation and CUDA graph capture) and
shard/graph counts are taken from recent vLLM logs when available, not an estimated
overall percentage. Last-log activity shows when the server last emitted output;
a quiet period is not proof of a hang. Log formats vary by vLLM version, so unrecognized
output keeps the generic stage and the **Console** remains available for details.
`/api/system` includes a `vllm.startup` object while starting, with the container ID,
start time, elapsed seconds, stage, optional counts, last-log timestamp and any log-read
error; it is `null` once ready or exited.

### Activity

Activity works on CUDA vLLM and on Docker Model Runner (Metal, CUDA or CPU, on macOS, Windows or Linux).

While a model is serving, the top card always shows generation and prompt tokens/s, active and queued requests and KV-cache use (with 15-minute sparklines), plus totals such as average time to first token and prefix-cache hit rate. Open **Activity** to see who is using it: a per-caller table and the most recent requests.

The hub samples vLLM's Prometheus endpoint (`/metrics`) and its HTTP access log every 5 seconds in the background and keeps the last 15 minutes in memory. Nothing is stored or sent anywhere, and no extra containers are needed. Health checks and the hub's own status polling are left out. Callers are identified by address: everything on this computer reaches vLLM through the published port and appears as **This computer**, the playground appears as **vLLM Hub**, and other machines show their IP. `GET /api/activity` returns the same data as JSON (`serving: false` when no model is ready).

**Docker Model Runner.** The hub reads Model Runner's request log (`GET /engines/requests`, the same data as `docker model requests`) every 5 seconds for the selected model. It keeps only metadata in memory: timing, status, User-Agent and token counts, never prompts or completions. Rates, per-request decode speed, average prompt processing and request time, and prompt-cache reuse come from llama.cpp's per-request `timings`. They are counted when a request finishes, so a long streamed response shows up at the end. Engines that don't report timings (Model Runner's vLLM or MLX engines) still show requests, callers, token counts and errors. Model Runner doesn't expose KV-cache use, queued requests or caller addresses, so the native view omits them. Callers are labelled by User-Agent (for example **GitHub Copilot**, **OpenAI Python SDK**, or **vLLM Hub** for the playground), and the hub's own warm-up request is left out.

For history beyond 15 minutes or alerting on CUDA, point your own Prometheus (or Grafana Alloy) at `http://localhost:8000/metrics`; vLLM's metric names start with `vllm:`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | empty | Hugging Face token for gated models |
| `HF_CACHE_SOURCE` | `vllm-hub-hf-cache` | Named volume or host path for the model cache |
| `VLLM_IMAGE` | `vllm/vllm-openai:latest` | vLLM image to run |
| `VLLM_PORT` | `8000` | Host port for the vLLM API |
| `HUB_UPDATE_CHECK` | `true` | Check the registry for a newer hub image |
| `HUB_AUTO_UPDATE` | `false` | Install newer hub images automatically |
| `HUB_ACTIVITY_INTERVAL` | `5` | Seconds between Activity samples (vLLM's metrics and access log, or Model Runner's request log) |
| `HUB_BIND` | `127.0.0.1` | UI listen address; `0.0.0.0` for LAN access (no login, so trusted networks only) |
| `HUB_MODEL_RUNNER_URL` | auto-discovered | Optional internal Model Runner management URL (Desktop socket proxy or host gateway detected automatically) |
| `HUB_MODEL_RUNNER_PUBLIC_URL` | `http://localhost:12434/engines/v1` | Client-facing native endpoint shown in Connect; change for custom host-side TCP ports or remote clients |

## API

`GET /api/system` · `GET /api/search?q=` · `GET /api/recommended` · `GET|DELETE /api/models` · `POST /api/pull` · `GET /api/jobs` · `POST /api/jobs/{id}/cancel` · `POST /api/run` · `POST /api/stop` · `GET /api/logs` · `GET /api/activity` · `POST /api/chat` · `GET /api/version?refresh=1` · `POST /api/update` · `GET /healthz`

`POST /api/run` takes `repo_id` plus optional `context`, `util`, `graphs`, `max_seqs`, `mtp` (see [Serving settings](#serving-settings)) and `extra` vLLM flags.

`GET /api/system` reports `hosting.backend` (`cuda`, `model-runner`, or null),
`hosting.local_inference` (`available`, `reason`, `message`) and
`hosting.features` (`cuda_options`, `gpu_fit`, `logs`, `activity`). Native status
includes the selected engine and its client-facing URL. This describes the
inference host, never the browser's OS. `POST /api/run` returns HTTP 409 when
neither backend is available and HTTP 400 for incompatible native/CUDA options.
On native backends `GET /api/activity` has `backend: "model-runner"`, `null` for `kv_cache` and `waiting`, and an `unavailable` map that explains each missing metric.
Status read failures return HTTP 502; the UI stops claiming a model is serving,
shows the error and reconnects automatically without replaying queued starts.

## Notes

Starting a model confirms only that startup was requested, not that inference is ready.
The startup panel shows the resolved context and GPU memory budget; Auto values are
estimates until the engine is ready. Large models can take several minutes to load.
Startup failures remain visible even after the container exits; Console has the full logs.

- **Security**: the hub mounts the Docker socket, which is root-equivalent on the host. It binds to `127.0.0.1` only; don't expose it.
- **Windows VRAM**: WDDM evicts idle VRAM, so `nvidia-smi` can show little used while a model is loaded. The hub uses 0.90 GPU memory utilization by default; 0.93 was observed to hang on a 4090.
- **DGX Spark (GB10)**: `nvidia-smi` reports no dedicated VRAM on this unified-memory GPU, so the hub treats system RAM (about 128 GB) as GPU memory and shows RAM in use (excluding reclaimable cache) as used. If vLLM fails to start on the default image, set `VLLM_IMAGE` to NVIDIA's Spark build, e.g. `nvcr.io/nvidia/vllm:26.02-py3` (the hub adds `vllm serve` for it; see https://build.nvidia.com/spark/vllm).
- **Crash loops**: if the vLLM container keeps restarting, the hub shows the last error from its logs. An "unrecognized architecture" error means the image is too old for the model: set `VLLM_IMAGE` to a newer one.
- **Eager mode**: vLLM runs with `--enforce-eager` unless you tick CUDA graphs, trading speed for lower VRAM and faster startup.
- The CUDA vLLM container is named `vllm` and joins the `vllm-hub-net` network. The hub selects one model at a time; native models run in Model Runner, not that container.

## Development

```
.agents/skills/ playbooks for coding agents
.devcontainer/  Python 3.12 dev container
.github/        CI, CD, UI screenshots, Dependabot
compose.yml     runs the hub
src/            app code, tests, Dockerfile
```

### Dev container (no local Python needed)

Open the folder in VS Code and choose **Reopen in Container**. It installs the dependencies, enables pytest in the Testing view, and talks to the host's Docker. It also gets the GPU when one is available and shares the `vllm-hub-hf-cache` volume and `vllm-hub-net` network with the compose stack.

```bash
cd src
pytest -q
uvicorn app.main:app --reload --port 7860   # stop the compose hub first, or use another port
```

### Without the dev container

```powershell
docker run --rm -v "${PWD}/src:/w" -w /w python:3.12-slim sh -c "pip install -q -r requirements-dev.txt && pytest -q"
```

### CI/CD

- **CI** (every PR, about 1 minute): two parallel jobs. One runs ruff, pytest (unit and API tests with Docker and the GPU faked), a UI script syntax check and actionlint. The other runs hadolint and `docker compose config`, then builds the image with layer caching and smoke-tests its API. The **CI passed** check gates merges to `main`.
- **CD** (merge to `main`, or a `v*.*.*` tag): re-runs CI, then publishes a multi-arch `ghcr.io/mitch-b/vllm-hub` image (`latest`, `sha-*`, semver) with a build provenance attestation.

### UI screenshots

PRs that touch `src/app/static/` or `src/tests/ui/` must pass a **UI screenshots** CI job. It renders every scene in `src/tests/ui/screenshots.py` with Playwright against fixed API fixtures (`src/tests/ui/fixtures/`), so screenshots are identical across machines and need no GPU. A follow-up workflow posts them as a single comment on the PR that's updated on every push.

Images never land on `main`; CI fails if an image file is committed. They live on the `ui-screenshots` branch, which always holds exactly one force-pushed commit: `main/` for this README and `pr-N/<sha>/` for PRs. A weekly job deletes screenshots of PRs closed for more than 7 days, so the branch stays small and its history never grows.

To preview locally (from `src/`):

```powershell
docker run --rm -v "${PWD}:/w" -w /w mcr.microsoft.com/playwright/python:v1.49.0-noble sh -c "pip install -q -r tests/ui/requirements.txt && python tests/ui/screenshots.py --out .shots"
```

When you add a UI surface, add a scene (and fixture data if needed) so reviewers can see it.

Agent guidance lives in `.github/copilot-instructions.md`.
