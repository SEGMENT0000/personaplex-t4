"""Colab launcher: installs the low-RAM quantized loader, then runs moshi.server or moshi.offline.

Usage:
  python /content/pp_start.py --quantize 4bit --port 8998          -> PersonaPlex web server
  python /content/pp_start.py offline --voice-prompt NATM1.pt ...   -> offline WAV test
"""
import os
import runpy
import sys

# The fork is used straight from its clone (no pip install needed, and no
# chance of pip touching Colab's torch).
REPO = os.environ.get("PP_REPO", "/content/personaplex-7b-quantized/moshi")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import ast
import pathlib


def _sanitize_fork_sources() -> None:
    """The fork's server.py ends with a stray markdown fence (```` ``` ````)
    that is a SyntaxError.  Strip such lines from the cloned Python files."""
    fixed = []
    for path in pathlib.Path(REPO, "moshi").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        kept = [line for line in lines if not line.lstrip().startswith("```")]
        if len(kept) == len(lines):
            continue
        try:
            ast.parse("".join(kept))
        except SyntaxError as exc:
            print(f"pp_start: could not sanitize {path}: {exc}", flush=True)
            continue
        path.write_text("".join(kept), encoding="utf-8")
        fixed.append(str(path))
    if fixed:
        print("pp_start: stripped stray markdown fences from:", fixed, flush=True)


_sanitize_fork_sources()

from pp_quant_patch import install_patch  # noqa: E402

QUANT = os.environ.get("PP_QUANTIZE", "4bit")
install_patch(default_quantize=QUANT)

mode = sys.argv[1] if len(sys.argv) > 1 else "server"
if mode == "offline":
    del sys.argv[1]
    runpy.run_module("moshi.offline", run_name="__main__")
else:
    runpy.run_module("moshi.server", run_name="__main__")
