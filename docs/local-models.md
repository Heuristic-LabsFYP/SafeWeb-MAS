# Running the local models

SafeWeb-MAS uses only locally served open-weight models (see
[plans/issue-03-llm-client.md](plans/issue-03-llm-client.md), §5.8). This guide sets them up on the
team workstation: an RTX 4080 Super (16 GB VRAM) with 32 GB of RAM, on Windows.

## 1. Download the model files

Put the GGUF files in `models/` at the repository root (git-ignored). The file names must match
`configs/llm/default.yaml`:

| Key | File | Role(s) |
|-----|------|---------|
| `actor` | `Qwen3-14B-Q4_K_M.gguf` | HIA, Acting Agent, Verifier Agent, SFS, Post Hoc Verifier |
| `evaluator` | `gemma-3-12b-it-Q4_K_M.gguf` | Offline scoring only |
| `embedder` | `Qwen3-Embedding-0.6B-Q8_0.gguf` | DecisionKeeper retrieval |

These are candidates; the pilot (plan task 3.11) confirms or replaces them.

Record each file's hash in the config so that every run can be traced to exact weights:

```bash
uv run python -c "from safeweb_mas.llm.health import file_sha256; from pathlib import Path; [print(p.name, file_sha256(p)) for p in Path('models').glob('*.gguf')]"
```

## 2. Serve them with llama-server and llama-swap

Only one large model fits in 16 GB at a time. [llama-swap](https://github.com/mostlygeek/llama-swap)
sits in front of llama.cpp's `llama-server`, loads whichever model a request names, and unloads
the previous one. The embedder runs in its own always-on group.

Download the Windows CUDA builds of `llama-server` (from the llama.cpp releases) and
`llama-swap`, then create `llama-swap.yaml`:

```yaml
models:
  actor:
    cmd: llama-server --port ${PORT} -m models/Qwen3-14B-Q4_K_M.gguf -ngl 99 -c 32768 --cache-type-k q8_0 --cache-type-v q8_0 --jinja
  evaluator:
    cmd: llama-server --port ${PORT} -m models/gemma-3-12b-it-Q4_K_M.gguf -ngl 99 -c 16384 --jinja
  embedder:
    cmd: llama-server --port ${PORT} -m models/Qwen3-Embedding-0.6B-Q8_0.gguf -ngl 99 --embedding -c 4096 -b 4096 -ub 4096 -np 1
groups:
  main:
    swap: true
    members: [actor, evaluator]
  always:
    exclusive: false
    swap: false
    persistent: true
    members: [embedder]
```

Two settings in this file matter on a 16 GB card:

- **The embedder's `-c 4096 -b 4096 -ub 4096 -np 1`.** Without a context limit, llama-server reserves
  memory for the embedder's full 32k-token context (about 4.5 GB of VRAM instead of 1.5 GB). That
  leaves too little room for a large model, which then fails to start with "out of memory". Embedding
  inputs must fit in one batch, so this caps them at 4,096 tokens.
- **`exclusive: false` on the `always` group.** Groups are exclusive by default: loading a member
  unloads every other group. Without this line, each embedding call unloads the loaded `main`
  model, and the next agent call has to load it again.

Start it on the port the config expects:

```bash
llama-swap --config llama-swap.yaml --listen 127.0.0.1:8080
```

`127.0.0.1` keeps the server private to the workstation; a bare `:8080` accepts connections from
the whole network.

## 3. Check the setup

```bash
uv run pytest -m live
```

This runs the health check (server reachable, every model served, hashes match) and one
structured call each for the `acting` and `posthoc` roles, both served by `actor`.

## Alternative for development: Ollama

Ollama swaps models automatically and supports JSON-schema output. Import the GGUF files as Ollama
models, point `server.base_url` at `http://localhost:11434/v1`, and set each model's
`served_name` to its Ollama name. Use llama-server for the main experiments, because its
per-request timings feed the usage ledger.
