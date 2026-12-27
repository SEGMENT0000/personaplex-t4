"""Assemble PersonaPlex-T4-Colab.ipynb from the source files in this folder."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("PERSONAPLEX_NOTEBOOK_OUT", str(HERE / "PersonaPlex-T4-Colab.ipynb")))

patch_src = (HERE / "pp_quant_patch.py").read_text(encoding="utf-8").rstrip("\n")
start_src = (HERE / "pp_start.py").read_text(encoding="utf-8").rstrip("\n")

md_top = r"""# PersonaPlex-7B on a free Colab T4 (4-bit)

**Before running:** menu `Runtime` -> `Change runtime type` -> **T4 GPU** -> `Save`.

Then run the cells in order (play button on each, or `Runtime` -> `Run all`):

1. **Check GPU** - should show a Tesla T4.
2. **Install** - installs two small packages and downloads the PersonaPlex code (about 1-2 minutes). Colab's own torch/CUDA are left untouched.
3. **Write the low-RAM 4-bit loader** - makes the 7B model fit a free Colab T4 (12.7 GB RAM / 14.6 GB VRAM).
4. **Write the launcher**.
5. **Start PersonaPlex + public link** - the first run downloads about 16.7 GB and loads the model (10-30 minutes), then prints a public `https://....trycloudflare.com` link.

**What to expect**

- Only the transformer's big linear layers are stored 4-bit (NF4). The audio depformer, all embeddings, the attention QKV projections, the audio output heads and the text head stay in fp16, so quality stays close to the full 16-bit model while the 7B weights fit the T4.
- This is a 7B model on a free T4: the link works and you can talk to it, but replies can be slower than real time (some choppiness). That is a hardware limit of the free T4, not a bug.
- **Measured on a free T4 (2026-12-26/27):** with graph-replayed Mimi and overlapped encode/LM/decode streams, the engine takes ~74–81 ms per 80 ms audio frame for already-buffered input (the LM step is ~74 ms; encode/decode are hidden behind it), and ~81–83 ms/frame through the browser UI with real-time audio input. Expect borderline real-time with occasional buffered-audio drops during long continuous speech; normal turn-taking conversation is usable. The T4 is power-capped at ~1.0 GHz under this load, which is the main limit.
- The link only lives while this Colab tab stays open and free Colab GPU quota/runtime limits allow. If it stops working, run cell 5 again (~4–5 min; it prints a new link). Each restart gets a new `trycloudflare.com` URL.
"""

cell_check = r'''#@title 1. Check the GPU (must be a T4)
import subprocess, torch, shutil, psutil

print(subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
    capture_output=True, text=True,
).stdout.strip() or "nvidia-smi not found")

print("torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("native bf16 (not needed, we use fp16):", torch.cuda.is_bf16_supported(including_emulation=False))
    print("RAM GiB:", round(psutil.virtual_memory().total / 2**30, 1), "| disk free GiB:", round(shutil.disk_usage("/content").free / 2**30, 1))
else:
    raise SystemExit("No GPU! Runtime -> Change runtime type -> T4 GPU -> Save, then Run all again.")
'''

cell_install = r'''#@title 2. Install (about 1-2 minutes)
%cd /content
# Only two small packages; Colab's torch 2.14 / CUDA 13 / Python 3.13 are NOT touched.
!pip install -q --disable-pip-version-check bitsandbytes "sphn>=0.1.12,<0.2" 2>&1 | tail -n 5
!rm -rf /content/personaplex-7b-quantized
!git clone --depth 1 https://github.com/cookertron/personaplex-7b-quantized.git /content/personaplex-7b-quantized 2>&1 | tail -n 2
# Use the exact revision this notebook was built against (falls back to the fork's current HEAD).
!git -C /content/personaplex-7b-quantized fetch -q --depth 1 origin d0a77bf3ed76c6fe45f089a0e19c101285651471 2>&1 | tail -n 1; git -C /content/personaplex-7b-quantized checkout -q FETCH_HEAD || echo "Pinned revision unavailable, using current fork HEAD"
!git -C /content/personaplex-7b-quantized log -1 --oneline

# The fork's server.py has a stray markdown fence ("```") at the end, which is a SyntaxError.
# Strip fence-only lines from the cloned Python sources before importing anything.
import ast, pathlib
fixed = []
for _p in pathlib.Path("/content/personaplex-7b-quantized/moshi/moshi").rglob("*.py"):
    _lines = _p.read_text(encoding="utf-8").splitlines(keepends=True)
    _kept = [l for l in _lines if not l.lstrip().startswith("```")]
    if len(_kept) != len(_lines):
        ast.parse("".join(_kept))
        _p.write_text("".join(_kept), encoding="utf-8")
        fixed.append(str(_p))
print("sanitized fork sources:", fixed)

import importlib.metadata as md, sys
for name in ["torch", "bitsandbytes", "sphn", "accelerate", "safetensors", "huggingface_hub", "einops", "sentencepiece", "aiohttp", "numpy"]:
    try:
        print(f"{name:18s} {md.version(name)}")
    except Exception as e:
        print(f"{name:18s} MISSING ({e})")

# The fork is used straight from its clone; no pip install of the fork is needed.
sys.path.insert(0, "/content/personaplex-7b-quantized/moshi")
import torch, moshi
from moshi.models import loaders
print("moshi imported from:", moshi.__file__)
print("torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
'''

cell_patch = "%%writefile /content/pp_quant_patch.py\n" + patch_src + "\n"
cell_start = "%%writefile /content/pp_start.py\n" + start_src + "\n"

cell_launch = r'''#@title 5. Start PersonaPlex + public link (first run: 10-30 min)
import glob, os, re, shutil, socket, subprocess, sys, time
from pathlib import Path

# Hugging Face token for the gated model. Set a Colab secret named HF_TOKEN
# (key icon in the left sidebar) or export HF_TOKEN before running this cell.
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        HF_TOKEN = ""
if not HF_TOKEN:
    raise RuntimeError(
        "Missing Hugging Face token. Create a read token at https://huggingface.co/settings/tokens "
        "(the nvidia/personaplex-7b-v1 license must be accepted on that account), add it as a Colab "
        "secret named HF_TOKEN, and re-run this cell."
    )
PORT = 8998
ROOT = Path("/content")
SERVER_LOG = ROOT / "pp_server.log"
TUNNEL_LOG = ROOT / "pp_tunnel.log"
URL_FILE = ROOT / "PP_URL.txt"

env = os.environ.copy()
env.update({
    "HF_TOKEN": HF_TOKEN,
    "HUGGING_FACE_HUB_TOKEN": HF_TOKEN,
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "NO_TORCH_COMPILE": "1",
    "PYTHONUNBUFFERED": "1",
    "PP_QUANTIZE": "4bit",
    "PP_OVERLAP": "1",
})

def tail(path, n=40):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except Exception:
        return ""

def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False

# stop an earlier run of this notebook (so this cell can safely be re-run)
subprocess.run("pkill -f /content/pp_start.py; pkill -f cloudflared", shell=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(15):
    if not port_open(PORT):
        break
    time.sleep(1)
for d in glob.glob("/content/pp_quant_*"):
    shutil.rmtree(d, ignore_errors=True)

slog = open(SERVER_LOG, "wb")
server = subprocess.Popen(
    [sys.executable, "-u", str(ROOT / "pp_start.py"), "--quantize", "4bit", "--port", str(PORT), "--host", "127.0.0.1"],
    cwd=str(ROOT), env=env, stdout=slog, stderr=subprocess.STDOUT, start_new_session=True,
)

print("Loading PersonaPlex 4-bit on the T4. First run: download ~16.7 GB (quiet for a few minutes), re-shard, quantize. 10-30 minutes.")
print("Progress (last log line):")
t0 = time.time(); last = 0.0; ready = False
while True:
    if port_open(PORT):
        ready = True
        break
    rc = server.poll()
    lines = [l.strip() for l in tail(SERVER_LOG, 200).splitlines() if l.strip()]
    if rc is not None:
        print(f"\nServer process exited early (code {rc}). Last log lines:\n" + tail(SERVER_LOG, 60))
        break
    if time.time() - t0 > 75 * 60:
        print("\nTimed out after 75 minutes. Last log lines:\n" + tail(SERVER_LOG, 60))
        break
    if time.time() - last > 15:
        last = time.time()
        print(f"[{int(last - t0):5d}s] {lines[-1][:170] if lines else 'starting ...'}", flush=True)
    time.sleep(3)

if not ready:
    raise RuntimeError("PersonaPlex server did not start - see the log lines above (scroll up).")

print(f"\nServer is running on port {PORT}. Starting the public https tunnel ...")
time.sleep(2)

# ---- cloudflared: public https URL -> http://127.0.0.1:8998 ----
CF = Path("/usr/local/bin/cloudflared")
if not CF.exists():
    subprocess.run(
        "wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared "
        "|| curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared; "
        "chmod +x /usr/local/bin/cloudflared",
        shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

url = None
if CF.exists():
    tlog = open(TUNNEL_LOG, "wb")
    tunnel = subprocess.Popen([str(CF), "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
                              env=env, stdout=tlog, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 60:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tail(TUNNEL_LOG, 200))
        if m:
            url = m.group(0)
            break
        if tunnel.poll() is not None:
            break
        time.sleep(1)
    if not url:
        print("cloudflared did not report a URL. Its log:\n" + tail(TUNNEL_LOG, 20))

# ---- backup: Colab's own https proxy ----
proxy = None
try:
    from google.colab.output import eval_js
    proxy = eval_js(f"google.colab.kernel.proxyPort({PORT})")
    if proxy is not None:
        proxy = str(proxy).strip().strip("\"'")
except Exception as e:
    print("(Colab proxy URL not available:", e, ")")

URL_FILE.write_text((url or "") + "\n" + (proxy or "") + "\n")

print("=" * 78)
if url:
    print(" LINK IS READY - open this in Chrome:\n\n   " + url + "\n")
elif proxy:
    print(" Use this backup link in Chrome:\n\n   " + proxy + "\n")
else:
    print(" No public link could be created. Re-run this cell, or check the logs above.")
print(" 1) Keep this Colab tab open while using it (the link dies if Colab disconnects).")
print(" 2) Allow the microphone when the browser asks.")
print(" 3) Pick a voice, type a role prompt (or keep the default), allow the microphone and click Connect.")
print("=" * 78)
print("\nLast server log lines:\n" + tail(SERVER_LOG, 8))
'''

md_bottom = r"""### How to use the link

1. Open the printed `https://....trycloudflare.com` link in Chrome.
2. Click **Allow** for the microphone.
3. Choose a voice (e.g. `NATM0`, `NATF0`, ...), type the role / persona prompt (or keep the default), allow the microphone and click **Connect**.

### If something goes wrong

- **It is loading for a long time** - normal on the first run: 16.7 GB download + re-shard + 4-bit quantization + warm-up. The log stays quiet during the download; watch the progress lines printed every 15 seconds.
- **The link stopped working** - the Colab runtime disconnected or was recycled. Run cell 5 again (it restarts everything and prints a new link). If the runtime was fully recycled, use `Runtime` -> `Run all`.
- **See the full server log** - add a new code cell with `print(open('/content/pp_server.log').read()[-4000:])`.
- **Check realtime speed** - the log prints `[pp-overlap ...] opus loop mode: overlapped ...` at session start and a `50 frames in X.XXs: avg wall ... ms/frame, ...x realtime` line every 50 output frames (one output frame = 80 ms of audio; under 4.00 s per 50 frames means faster than realtime). With overlap on, audio/text output is delayed by one frame (~80 ms) versus the stock sequential loop. For a diagnostic comparison, launch with `PP_OVERLAP=0` (stock sequential loop, no lag) and optionally `PP_TIMING=1` (adds per-step timing but synchronizes every step, so it disables overlap benefits).
- **No microphone / audio is slow** - the free T4 is the weakest GPU Colab offers, and a 7B full-duplex speech model is borderline on it even with graphs + overlap. If replies lag behind real time, try `PP_OVERLAP=1` (default) and check the 50-frame log lines; sequential fallback is expected to be slower.

### Optional: offline WAV test (only in a fresh runtime, with the server stopped)

`Runtime` -> `Disconnect and delete runtime`, reconnect, run cells 1-4, then add a code cell:

```python
!cd /content/personaplex-7b-quantized/moshi && HF_TOKEN=<your HF token> PP_QUANTIZE=4bit \
  python /content/pp_start.py offline --voice-prompt NATM1.pt \
  --input-wav assets/test/input_assistant.wav --seed 42424242 \
  --output-wav /content/output.wav --output-text /content/output.json
```

Then download `/content/output.wav` from the Files panel on the left. The offline test reloads the 4-bit model from the Hugging Face cache, so expect another 5-10 minutes; its `output.json` contains the generated text tokens.

### Quality vs speed

- **Kept in fp16 on purpose:** audio depformer (all 16 codebooks), all embeddings, every attention QKV projection, all 16 audio output heads (`linears`), and the text head (`text_linear`).
- **4-bit NF4:** the transformer's attention output projections and feed-forward / gating layers (the bulk of the 7B parameters). This is what makes the model fit the T4 with room for the KV cache and Mimi.
- **Speed features patched in at launch:** the duplicate second Mimi codec is neutralized; the LM transformer/depformer run as CUDA graphs; Mimi encode/decode run as whole-step CUDA graphs; and the opus loop pipelines Mimi encode on one CUDA stream, the LM step on the default stream, and Mimi decode + async D2H copies on a third stream (`PP_OVERLAP=1`, default). `PP_OVERLAP=0` restores the stock sequential loop; `PP_TIMING=1` enables per-step sync timing for diagnosis only.
- If you later want a bit more precision and the runtime shows spare VRAM, the fork also supports `--quantize 8bit` (~12 GB weights, tighter fit, slower); 4-bit is the recommended default on a free T4.

### Privacy note

This notebook does not contain any credentials. Cell 5 reads your Hugging Face token from a Colab secret named `HF_TOKEN` (or from the `HF_TOKEN` environment variable) so the gated model can be downloaded; keep that secret private. The `nvidia/personaplex-7b-v1` license must be accepted on your Hugging Face account for the download to work.
"""


def code_cell(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def md_cell(src):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "name": "PersonaPlex-T4-Colab.ipynb"},
        "accelerator": "GPU",
    },
    "cells": [
        md_cell(md_top),
        code_cell(cell_check),
        code_cell(cell_install),
        code_cell(cell_patch),
        code_cell(cell_start),
        code_cell(cell_launch),
        md_cell(md_bottom),
    ],
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, OUT.stat().st_size, "bytes;", len(nb["cells"]), "cells")

# sanity: python compile every code cell except the %%writefile magics (compile the written files instead)
import ast
for name, src in [("pp_quant_patch.py", patch_src), ("pp_start.py", start_src)]:
    ast.parse(src)
    print("syntax ok:", name)
ast.parse(cell_check)
ast.parse(cell_launch)
print("syntax ok: cells")
