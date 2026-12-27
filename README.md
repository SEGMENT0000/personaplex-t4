# PersonaPlex-7B on a free Colab T4

Run [NVIDIA PersonaPlex-7B-v1](https://huggingface.co/nvidia/personaplex-7b-v1) — a 7B full-duplex speech-to-speech model — in 4-bit on a **free Google Colab T4** (12.7 GB RAM, 14.56 GiB usable VRAM), with a browser UI behind a public HTTPS link.

The core of the repo is [`personaplex/pp_quant_patch.py`](personaplex/pp_quant_patch.py), a low-RAM 4-bit loader and inference patch for the [`cookertron/personaplex-7b-quantized`](https://github.com/cookertron/personaplex-7b-quantized) fork. [`personaplex/PersonaPlex-T4-Colab.ipynb`](personaplex/PersonaPlex-T4-Colab.ipynb) is a 7-cell Colab notebook that installs it, starts the server, and prints a public link.

| | |
|---|---|
| **Model** | PersonaPlex-7B-v1, frozen: main transformer linears NF4 4-bit, quality-critical layers fp16 / fp32 |
| **Hardware** | Free Colab T4 — 12.7 GB RAM, 14.56 GiB usable VRAM, 70 W power cap |
| **Loaded footprint** | 9.68 GiB VRAM allocated, 10.08 GiB reserved |
| **Throughput** | 73.8–80.5 ms per 80 ms frame, buffered engine · 81.1–82.6 ms per frame, browser UI |
| **Reality check** | About 1.0× real time; 1–3.5% missed audio in long UI sessions; not glitch-free full-duplex |

## What is new here, and what isn't

The model, the server, the 4-bit recipe and the quantization math all existed before. The missing piece was loading and running them on free-tier hardware at close to real time. That gap is what this repo fills.

| Preexisting upstream | Added in this repo |
|---|---|
| **PersonaPlex-7B-v1** weights and architecture (NVIDIA) | **Streaming loader and quantizer.** Streams the checkpoint tensor-by-tensor, re-shards it (~1 GiB shards) into the layout bitsandbytes expects, quantizes the main linears to NF4, and never holds the full checkpoint in RAM |
| **moshi** inference and server code (Kyutai) | **CUDA-graph enablement.** The fork turned graphs off whenever bitsandbytes was present; re-enabled for the transformer, depformer, embeddings and code heads with eager fallback |
| **`cookertron/personaplex-7b-quantized`**: the NF4 recipe (which layers become 4-bit, which stay fp16) | **Graph-safe Mimi.** Replaced view-reassigning streaming conv caches with persistent in-place buffers, then captured whole Mimi encode/decode steps as CUDA graphs |
| **bitsandbytes** NF4, **PyTorch** CUDA graphs, **cloudflared** | **Three-stream overlap.** Encode, LM step and decode run on separate CUDA streams with events, allocator `record_stream`, and pinned async D2H copies |
| — | **Dead code removal.** The server built two identical Mimi codecs and ran both; the second one's output was discarded, so it is now a no-op |
| — | **Hang diagnosis and fix.** Traced a live GPU freeze to PyTorch's shared default graph-capture stream and captured each Mimi graph on its own replay stream |
| — | **Packaging and measurement.** Colab notebook, launcher, CPU tests, and the numbers below |

Nothing here is pre-quantized weights, and the quantization format is not invented here: the notebook downloads the full 16.7 GB checkpoint and quantizes it on the T4 at boot. The stock fork loads that checkpoint into CPU RAM first, which OOMs on a free T4. The loader here streams it and fits inside the 12.7 GB of RAM.

## How it works

### Fitting a 7B model into 12.7 GB of RAM

- The model is built on the `meta` device first, then filled tensor-by-tensor from the downloaded `model.safetensors`.
- Tensors are re-sharded to disk as ≤ 1 GiB safetensors files (main transformer 13.1 GiB in 12 shards, depformer 2.5 GiB in 3 shards), in the layout `accelerate` / `bitsandbytes` expects.
- Only the transformer's attention out-projection and feed-forward / gating linears are quantized to **NF4**. Everything that affects audio quality stays wide:

| Component | Precision |
|---|---|
| Attention out-projection, feed-forward / gating linears | NF4 4-bit |
| Audio depformer (all 16 steps) | fp16 |
| Embeddings (text, audio, depformer) | fp16 |
| Attention QKV projection (`in_proj_weight`) | fp16, raw weights |
| Audio output heads (`linears`, 16 codebooks), `text_linear` | fp16 |
| Mimi codec (encoder, decoder, quantizer) | fp32 |

On a warm VM, loading takes about four minutes: re-shard 160 s, quantize and load ~86 s. (First run on a fresh VM also downloads ~16.7 GB.) Loaded VRAM: **9.68 GiB allocated, 10.08 GiB reserved**.

### Pipelining one 80 ms frame across three CUDA streams

A frame is 80 ms of audio (1920 samples at 24 kHz), and the LM produces one frame's worth of audio + text tokens per step. Running Mimi encode → LM → Mimi decode back-to-back on the default stream took longer than 80 ms, so the loop now pipelines them:

![Overlapped audio path](docs/architecture.svg)

- **`s_enc`**: H2D copy of the input chunk, graphed Mimi encode, private clone of the codes.
- **`s_lm`** (default stream): waits for `ev_enc`, runs the graphed transformer and 16 depformer steps, clones the output tokens.
- **`s_dec`**: waits for `ev_tok`, runs graphed Mimi decode, copies PCM and the text token asynchronously into pinned host buffers.
- The host flushes the *previous* frame while the LM works on the current one: wait on `ev_out`, Opus-encode, send over the WebSocket. Output is one frame (~80 ms) behind the input. `PP_OVERLAP=0` restores the stock sequential loop.

Encode and decode are hidden behind the LM step, which is the bottleneck (see the measurement below).

### The bug worth knowing about: graph capture streams

The first overlap build hung the server on a second session while the GPU spun at 100% utilization. `py-spy` put the main thread in `Event.synchronize` inside `_flush`; `nvidia-smi` showed ~51 W and no Xid, and a fresh child process could still use the GPU. The cause was one missing argument: graphs were captured with `torch.cuda.graph(g)` and no `stream=`.

In PyTorch that uses the process-wide `graph.default_capture_stream`, shared by every capture — the LM graphs and both Mimi graphs. Captured kernels bake in the capture stream's cuBLAS/cuDNN workspace buffers. Under an input backlog, the loop replays graphs on `s_lm`, `s_enc` and `s_dec` at the same time, so two replays can race inside one split-K GEMM workspace and spin forever.

The fix is to capture each Mimi graph on the stream that will replay it:

```python
cap_stream = torch.cuda.current_stream()   # s_enc for encode, s_dec for decode
if cap_stream == torch.cuda.default_stream(cap_stream.device):
    cap_stream = None                      # the default stream cannot capture
with cuda.graph(self.g, stream=cap_stream):
    self.o = self.fn(self.a)
```

Prompt-phase calls made from the default stream still pass `None`; those graphs are discarded by the reset before the overlapped loop starts. Replaying two unpaced 300-frame bursts back to back (the second one exercises the graph recapture) plus two real sessions on the fixed server produced no hang and no fallback lines.

## Measured performance

Everything below was measured on free Colab T4 instances. A *block* is 50 output frames (4 s of audio); the server logs one `[pp-overlap]` line per block. A frame is 80 ms, so 80 ms/frame is real time.

![Time per 80 ms audio frame](docs/perf-per-frame.svg)

| Run (UTC) | Workload | Blocks | Mean | Block range |
|---|---|---|---|---|
| 2026-12-26 | Buffered engine, GPU-event profiled | 5 | 73.8 ms | 72.6–74.4 ms |
| 2026-12-27 | Buffered engine, unpaced burst 1 | 5 | 77.3 ms | 76.0–78.4 ms |
| 2026-12-27 | Buffered engine, unpaced burst 2 | 5 | 80.5 ms | 79.1–81.1 ms |
| 2026-12-27 | Tunnel session | 21 | 81.0 ms | 79.0–84.7 ms |
| 2026-12-26 | Browser UI, 4 sessions (7,500 frames) | 150 | 82.6 ms | 79.7–86.6 ms |
| 2026-12-27 | Browser UI (1,650 frames) | 33 | 81.1 ms | 79.1–85.9 ms |

![Where the buffered frame time goes](docs/perf-stages.svg)

In plain terms: the buffered engine averages 74–80 ms per 80 ms frame (at or slightly faster than real time), while the browser UI averages 81–83 ms per frame (slightly slower), with a few percent of audio dropped in long sessions. Two UI snapshots from the browser's own stats:

- 2026-12-26: `Audio played 1:55.71 · Missed audio 0:04.09 · Latency 4.366 · buffer 0.001 / 0.120` (≈ 3.5% missed)
- 2026-12-27: `Audio played 1:45.51 · Missed audio 0:02.22 · Latency 2.124 · buffer 0.001 / 0.181` (≈ 2.1% missed; played advanced 11.77 s in 12.03 s of wall time)

The T4 is power-capped at ~60–62 W of its 70 W limit under this load, with the SM at ~1.0 GHz of 1590 MHz max (`-lgc 1590,1590` did not raise it). That is the hardware ceiling, not a software setting left on the table.

What these numbers do **not** say:

- No human listening test has judged voice quality. The graphed Mimi path was checked numerically against eager execution (bit-identical outputs).
- The ~7–9 ms/frame gap between the buffered engine and the browser UI was not isolated. Both used the same graphs and loop, so it is most likely client-side audio pacing and WebSocket scheduling rather than GPU compute.
- Run-to-run spread is real (73.8 to 82.6 ms means). The 2026-12-27 server ran without GPU-event profiling enabled; the 2026-12-26 engine run had `PP_OVERLAP_PROFILE=1`.
- The 2026-12-27 bursts were the recapture-path stress test, not a tuned benchmark: both ran clean with 299 audio messages and 69 text messages each.

## Run it on Colab

1. **Accept the model license** on Hugging Face for [`nvidia/personaplex-7b-v1`](https://huggingface.co/nvidia/personaplex-7b-v1), then create a read token at <https://huggingface.co/settings/tokens>.
2. Open [`personaplex/PersonaPlex-T4-Colab.ipynb`](personaplex/PersonaPlex-T4-Colab.ipynb) in Colab (`File -> Upload notebook`, or `File -> Open notebook -> GitHub`).
3. Add a Colab **Secret** named `HF_TOKEN` with your token (key icon in the left sidebar) and enable notebook access. No credentials live in this repo.
4. `Runtime -> Change runtime type -> T4 GPU -> Save`.
5. `Runtime -> Run all`. First run downloads ~16.7 GB and takes 10–30 minutes; cell 5 prints a public `https://<random>.trycloudflare.com` link (also written to `/content/PP_URL.txt`).
6. Open the link in Chrome. **Allow the microphone** when Chrome asks (each new tunnel hostname is a new origin), pick a voice or keep the defaults, and click **Connect**.
7. Keep the Colab tab open while using the link. Free runtimes expire; re-running cell 5 prints a new link.

**Zero spend:** this is built for free Colab only. If Colab shows a GPU usage-limit dialog, close it — do not click Pay As You Go.

## Rebuild the notebook and run the tests

```bash
# rebuild personaplex/PersonaPlex-T4-Colab.ipynb from pp_quant_patch.py + pp_start.py (stdlib only)
python personaplex/build_notebook.py
# custom output path:
PERSONAPLEX_NOTEBOOK_OUT=/path/to/out.ipynb python personaplex/build_notebook.py

# CPU-only tests: need torch + numpy; the shard test also needs safetensors
python personaplex/test_streaming_shards.py   # shard re-writing smoke test on tiny tensors
python personaplex/test_overlap_loop.py       # overlapped loop == sequential loop, plus the server.py patch test
```

`test_overlap_loop.py` also runs the `moshi/server.py` patch when `/content/personaplex-7b-quantized` exists (for example inside a Colab runtime).

## Repository layout

```
README.md
.gitignore
docs/
  architecture.svg        overlapped audio path diagram
  perf-per-frame.svg      per-frame time across runs
  perf-stages.svg         GPU stage time: encode, LM, decode, overlap
personaplex/
  PersonaPlex-T4-Colab.ipynb   ready-to-run 7-cell Colab notebook (generated)
  pp_quant_patch.py            low-RAM 4-bit loader + runtime optimizations
  pp_start.py                  launcher: installs the patch, runs moshi.server / moshi.offline
  build_notebook.py            rebuilds the notebook from the two files above
  test_overlap_loop.py         CPU unit tests for the overlapped opus loop + server patch
  test_streaming_shards.py     CPU smoke test for the shard re-writing logic
```

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | — | Hugging Face read token for the gated model (notebook reads a Colab secret or env var) |
| `PP_QUANTIZE` | `4bit` | quantization passed to the loader (`4bit` / `8bit`) |
| `PP_REPO` | `/content/personaplex-7b-quantized/moshi` | path to the cloned fork |
| `PP_OVERLAP` | `1` | `1` = pipelined encode / LM / decode loop, `0` = stock sequential loop |
| `PP_TIMING` | `0` with overlap, `1` otherwise | per-step timing; synchronizes every step, diagnostic only |
| `PP_OVERLAP_PROFILE` | `0` | `1` adds GPU-event averages (`gpu enc … lm … dec … ms`) to every 50-frame line |
| `PP_CUDAGRAPH` | `1` | `0` disables LM / depformer CUDA graphs |
| `PP_MIMI_GRAPH` | `1` | `0` disables Mimi encode / decode CUDA graphs |

## Troubleshooting

- **Clicking Connect does nothing.** Chrome's microphone prompt is waiting (it appears in the toolbar, not in the page). Allow it — `Alt+Shift+A` works while the tab is focused — and the conversation view opens and connects by itself.
- **First connect takes 10–20 s.** The server is loading the voice prompt, encoding the text prompt, and running the first steps.
- **Replies lag or chop.** Expected on a free T4. Check `/content/pp_server.log` for `[pp-overlap]` block lines; under 4.00 s per 50 frames is faster than real time. Pauses between speakers help.
- **Link stopped working.** The Colab runtime disconnected or expired. Re-run cell 5 (new URL), or `Runtime -> Run all` if the runtime was recycled.
- **Model download fails.** Confirm the `nvidia/personaplex-7b-v1` license is accepted on your Hugging Face account and the `HF_TOKEN` secret is attached to the notebook.
- **Colab shows a GPU usage-limit dialog.** Free GPU quota is exhausted for now; wait for it to reset. Never buy compute units for this project.

## Limitations and next steps

- **The LM step (~74 ms/frame) is the limiter.** Ideas not tried: a faster 4-bit GEMV path for batch size 1 on sm_75 than bitsandbytes picks, and trimming Python gaps between the transformer and the 16 depformer steps. Skipping depformer steps or using a smaller model would break quality and were not done.
- **Browser UI vs. buffered engine (~7–9 ms/frame).** A paced WebSocket probe with `PP_OVERLAP_PROFILE=1` would separate client pacing from GPU time.
- **Boot cost.** Every fresh VM downloads 16.7 GB and re-quantizes. Reusing quantized shards across restarts on the same VM was prototyped and dropped (unverified, extra state to keep consistent).
- **Voice quality** has only been checked informally; the audio is coherent speech, but nobody has run a proper listening test.

## Credits

- Model: [NVIDIA PersonaPlex-7B-v1](https://huggingface.co/nvidia/personaplex-7b-v1) and the [Kyutai moshi](https://github.com/kyutai-labs/moshi) codebase.
- 4-bit fork: [`cookertron/personaplex-7b-quantized`](https://github.com/cookertron/personaplex-7b-quantized); the notebook pins commit `d0a77bf3ed76c6fe45f089a0e19c101285651471` and falls back to the fork's current HEAD if unavailable.
- Libraries: bitsandbytes, PyTorch, sphn, cloudflared.
- This repository is unofficial and not affiliated with NVIDIA or Kyutai. Use of the model is subject to NVIDIA's model license.
