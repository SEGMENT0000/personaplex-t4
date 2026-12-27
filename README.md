# PersonaPlex-7B on a free Colab T4 (4-bit, real-time)

Run [NVIDIA PersonaPlex-7B-v1](https://huggingface.co/nvidia/personaplex-7b-v1) — a 7B full-duplex speech-to-speech model — on a **free Google Colab T4** (12.7 GB RAM, 14.6 GiB VRAM) with a public web link, while keeping voice quality as high as the hardware allows.

This repo contains the Colab notebook, a low-RAM 4-bit loader/optimizer patch for the [`cookertron/personaplex-7b-quantized`](https://github.com/cookertron/personaplex-7b-quantized) fork, and a script that rebuilds the notebook from source.

## Quick start (Colab)

1. **Accept the model license** on Hugging Face for `nvidia/personaplex-7b-v1`, then create a read token at <https://huggingface.co/settings/tokens>.
2. Open `personaplex/PersonaPlex-T4-Colab.ipynb` in Colab (`File -> Upload notebook`, or `File -> Open notebook -> GitHub` once this repo is on GitHub).
3. In Colab, add a **Secret** named `HF_TOKEN` with your token (key icon in the left sidebar) and enable notebook access for it. No token is stored in this repo or in the notebook.
4. `Runtime -> Change runtime type -> T4 GPU -> Save`.
5. `Runtime -> Run all`.
   - First run downloads ~16.7 GB, re-shards and quantizes the model, then loads it: budget **10–30 minutes**.
   - Cell 5 prints a public `https://<random>.trycloudflare.com` link (also written to `/content/PP_URL.txt`).
6. Open the link in Chrome. **Allow the microphone** when Chrome asks (a new tunnel hostname is a new origin, so it asks once per launch), pick a voice or keep the defaults, and click **Connect**.
7. Keep the Colab tab open while using the link. The free runtime expires and the link dies with it. Re-running cell 5 prints a new link.

**Zero spend:** this is designed for free Colab only. If Colab shows a GPU usage-limit dialog, close it — do not click Pay As You Go.

## What is in this repo

```
README.md
.gitignore
personaplex/
  PersonaPlex-T4-Colab.ipynb   Ready-to-run 7-cell Colab notebook (generated; embeds the files below)
  pp_quant_patch.py            Low-RAM 4-bit loader + runtime optimizations (written to /content by the notebook)
  pp_start.py                  Launcher: installs the patch and runs moshi.server / moshi.offline
  build_notebook.py            Rebuilds PersonaPlex-T4-Colab.ipynb from pp_quant_patch.py + pp_start.py
  test_overlap_loop.py         CPU unit tests for the stream-overlapped opus loop + server patch
  test_streaming_shards.py     CPU smoke test for the shard re-writing logic
```

## What the patch does

- **Fits in 12.7 GB RAM.** The stock 4-bit fork loads the full 16.7 GB checkpoint into CPU RAM before quantizing, which OOMs on a free T4. `pp_quant_patch.py` streams the checkpoint tensor-by-tensor, re-shards it to disk, quantizes the main transformer linears to **NF4 4-bit**, and never holds the full checkpoint in RAM.
- **Keeps quality in fp16.** Only the transformer's attention out-projection and feed-forward / gating linears are 4-bit. The audio depformer (all 16 steps), all embeddings, the attention QKV projections, the 16 audio output heads (`linears`) and the text head (`text_linear`) stay in fp16. Mimi stays fp32 (fp16 Mimi was tested and is slower and numerically worse). Everything runs in fp16 because the T4 has no native bf16.
- **Speed on a T4:**
  - LM transformer, depformer, embeddings/codes and Mimi encode/decode run as CUDA graphs.
  - The server's duplicate second Mimi codec is neutralized (its output was discarded).
  - Mimi's streaming conv/conv-transpose caches are made graph-safe.
  - The opus loop is pipelined on three CUDA streams (Mimi encode, LM step, Mimi decode + async D2H) with a one-frame (~80 ms) output delay (`PP_OVERLAP=1`, default).
  - Each Mimi graph is captured **on the stream that replays it** (`s_enc` for encode, `s_dec` for decode). Capturing on PyTorch's process-wide default capture stream instead shares that stream's cuBLAS workspaces between graphs replayed concurrently on different streams, which can hang the GPU inside a split-K GEMM kernel under an input backlog.

## Measured on a free T4

| workload | result |
|---|---|
| Buffered (unpaced) WebSocket input, 300-frame bursts | **~74–81 ms per 80 ms audio frame** (best run 73.8 ms mean with GPU-event breakdown: encode ~14.8 ms, LM ~73.9 ms, decode ~11.5 ms — encode/decode hide behind the LM step) |
| Browser UI with real-time audio | **~81–83 ms per frame**, median ~81 ms, with occasional missed audio (~1–4 % in long continuous sessions) |
| Memory | VRAM ~9.68 GiB allocated / ~10.1 GiB reserved; fits the free T4 |
| GPU clocks | T4 is power-capped (~60 W of 70 W); SM ~1.0 GHz loaded; no software tuning raised it |

**Honest expectation:** borderline / slightly slower than real time. Normal turn-taking conversation with pauses works; glitch-free continuous full-duplex audio does not. Voice quality has not been judged by a formal listening test. Numbers in the notebook intro are kept in sync with the latest runs.

## Rebuilding the notebook

```bash
python personaplex/build_notebook.py
# optional custom output path:
PERSONAPLEX_NOTEBOOK_OUT=/path/to/out.ipynb python personaplex/build_notebook.py
```

Only the Python standard library is needed. The script embeds `pp_quant_patch.py` and `pp_start.py` verbatim into the notebook and syntax-checks every code cell. There are no credentials in the generated notebook.

## Tests (CPU-only)

The tests do not need a GPU (they need `torch` and `numpy`; the shard test also needs `safetensors`):

```bash
python personaplex/test_streaming_shards.py   # shard re-writing smoke test, tiny tensors
python personaplex/test_overlap_loop.py       # overlapped vs sequential loop equivalence + server.py patch test
```

`test_overlap_loop.py` also runs the `moshi/server.py` patch when `/content/personaplex-7b-quantized` exists (e.g. in a Colab runtime).

## Environment variables

| variable | default | meaning |
|---|---|---|
| `HF_TOKEN` | — | Hugging Face read token for the gated model (notebook reads it from env or a Colab secret) |
| `PP_QUANTIZE` | `4bit` | quantization passed to the loader (`4bit` / `8bit`) |
| `PP_REPO` | `/content/personaplex-7b-quantized/moshi` | path to the cloned fork |
| `PP_OVERLAP` | `1` | `1` = pipelined encode/LM/decode opus loop, `0` = stock sequential loop |
| `PP_TIMING` | `0` with overlap, `1` otherwise | per-step timing (synchronizes every step; diagnostic only) |
| `PP_OVERLAP_PROFILE` | `0` | `1` adds GPU-event averages (`gpu enc … lm … dec … ms`) to every 50-frame log line |
| `PP_CUDAGRAPH` | `1` | `0` disables LM/depformer CUDA graphs |
| `PP_MIMI_GRAPH` | `1` | `0` disables Mimi encode/decode CUDA graphs |

## Troubleshooting

- **Clicking Connect does nothing / page stays on the homepage:** Chrome's microphone permission prompt is waiting. Allow it (in Chrome the prompt appears in the toolbar; `Alt+Shift+A` allows while the tab is focused), then the conversation view opens and connects by itself.
- **First connect takes 10–20 s:** the server is encoding the voice/text system prompt and running the first (warming) steps.
- **Choppy or lagging replies:** expected on a free T4. Check the server log (`/content/pp_server.log`) for `[pp-overlap]` 50-frame lines: under 4.00 s per 50 frames is faster than real time. Pauses between turns help.
- **Link stopped working:** the Colab runtime disconnected or expired. Re-run cell 5 (new URL), or `Runtime -> Run all` if the runtime was recycled.
- **Model download fails:** make sure the `nvidia/personaplex-7b-v1` license is accepted on your Hugging Face account and the `HF_TOKEN` secret is attached to the notebook.
- **GPU usage-limit dialog in Colab:** free GPU quota is exhausted for the day. Wait for it to reset (or use another free account); never buy compute units for this project.

## Credits and upstream

- Model: [NVIDIA PersonaPlex-7B-v1](https://huggingface.co/nvidia/personaplex-7b-v1) and the [Kyutai moshi](https://github.com/kyutai-labs/moshi) codebase.
- 4-bit fork: [`cookertron/personaplex-7b-quantized`](https://github.com/cookertron/personaplex-7b-quantized) (the notebook pins commit `d0a77bf3ed76c6fe45f089a0e19c101285651471`, falling back to current HEAD).
- This repository's patch, launcher and notebook are unofficial and not affiliated with NVIDIA or Kyutai. Use of the model is subject to NVIDIA's model license.
