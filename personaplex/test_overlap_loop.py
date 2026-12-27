#!/usr/bin/env python3
"""CPU unit tests for the stream-overlapped opus loop + server.py patch.

Needs only torch + numpy (runs on a CPU-only Colab runtime):
    python test_overlap_loop.py

Checks:
  1. _pp_overlapped_opus_loop (with the synchronous fake stream runtime)
     emits exactly the same encode inputs, LM inputs, decoded pcm and text
     messages as the stock sequential loop, minus the final one-frame-lag
     output; codes handed to the LM are cloned away from Mimi's reused graph
     output buffer.
  2. No-output sessions (fewer frames than the LM delay) exit cleanly.
  3. _patch_server_opus_loop rewrites the real fork server.py into the
     adapter form, compiles, and is idempotent.
"""
import asyncio
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

for _cand in ("/content", str(Path(__file__).resolve().parent)):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)
import pp_quant_patch as pp  # noqa: E402

FRAME = 8
MAX_DELAY = 3
N_FRAMES = 14
TEXT_SEQ = [0, 3, 5, 7, 0, 11, 3, 13, 17, 0, 19, 3, 23, 29, 31, 37]


class FakeTokenizer:
    def id_to_piece(self, token):
        return f"▁w{token}"


class NoopMimi:
    def encode(self, *a, **k):
        return None

    def decode(self, *a, **k):
        return None


class FakeMimi:
    """Mimics the graphed Mimi: returns FIXED reused output buffers."""

    def __init__(self):
        self._codes_buf = torch.zeros(1, 8, 1, dtype=torch.long)
        self._pcm_buf = torch.zeros(1, 1, FRAME * 2, dtype=torch.float32)
        self.enc_n = 0
        self.dec_n = 0
        self.code_inputs = []
        self.decode_inputs = []

    def encode(self, chunk):
        self.enc_n += 1
        base = int(round(float(chunk.flatten()[0]) * 10.0))
        val = (base * 100 + self.enc_n) % 100000 + 1
        self._codes_buf.fill_(val)  # same buffer object on every call
        self.code_inputs.append(val)
        return self._codes_buf  # (1, 8, 1) like real Mimi

    def decode(self, codes):
        self.dec_n += 1
        c = int(codes[0, 0, 0].item())
        off = int(codes[0, 1, 0].item()) if codes.shape[1] > 1 else 0
        self.decode_inputs.append((c, off, self.dec_n))
        vals = torch.tensor(
            [c * 0.001 + self.dec_n * 0.01 + off * 0.0001 + j * 0.1 for j in range(FRAME)],
            dtype=torch.float32,
        )
        self._pcm_buf[0, 0, :FRAME] = vals
        self._pcm_buf[0, 0, FRAME:] = -vals
        return self._pcm_buf[:, :, :FRAME]  # view into the reused buffer


class _LM:
    dep_q = 16


class FakeLMGen:
    def __init__(self, mimi):
        self.lm_model = _LM()
        self.mimi = mimi
        self.offset = 0
        self.inputs = []

    def step(self, input_tokens):
        self.offset += 1
        assert tuple(input_tokens.shape) == (1, 8, 1), tuple(input_tokens.shape)
        aliased = input_tokens.data_ptr() == self.mimi._codes_buf.data_ptr()
        c = int(input_tokens[0, 0, 0].item())
        self.inputs.append((c, aliased))
        if self.offset <= MAX_DELAY:
            return None
        out = torch.zeros(1, 17, 1, dtype=torch.long)
        k = self.offset - MAX_DELAY  # 1-based output frame index
        out[0, 0, 0] = TEXT_SEQ[(k - 1) % len(TEXT_SEQ)]
        for q in range(16):
            out[0, 1 + q, 0] = (c + 3 * q + k) % 2048
        return out


class FakeReader:
    def __init__(self, chunks):
        self.chunks = [np.asarray(c, dtype=np.float32) for c in chunks]
        self.i = 0
        self.drained = False

    def read_pcm(self):
        if self.i < len(self.chunks):
            out = self.chunks[self.i]
            self.i += 1
            if len(out) == 0:
                return out  # mid-stream empty read
            return out
        self.drained = True
        return np.zeros(0, dtype=np.float32)


class FakeWs:
    def __init__(self):
        self.sent = []

    async def send_bytes(self, msg):
        self.sent.append(bytes(msg))
        await asyncio.sleep(0)


class FakeWriter:
    def __init__(self):
        self.frames = []

    def append_pcm(self, arr):
        self.frames.append(np.array(arr, dtype=np.float32, copy=True))


def make_chunks(n_frames):
    total = n_frames * FRAME
    xs = np.array([((s * 7) % 23) / 10.0 for s in range(total)], dtype=np.float32)
    sizes = [3, 0, 13, 7, 21, 1, 34, 9, 50, 17, 8, 5]
    chunks = []
    pos = 0
    i = 0
    while pos < total:
        sz = min(sizes[i % len(sizes)], total - pos)
        chunks.append(xs[pos : pos + sz])
        pos += sz
        i += 1
    return chunks


async def run_one(chunks, overlap, runtime=None):
    mimi = FakeMimi()
    lm = FakeLMGen(mimi)
    state = SimpleNamespace(
        frame_size=FRAME,
        device=torch.device("cpu"),
        mimi=mimi,
        other_mimi=NoopMimi(),
        lm_gen=lm,
        text_tokenizer=FakeTokenizer(),
    )
    reader = FakeReader(chunks)
    writer = FakeWriter()
    ws = FakeWs()
    if overlap:
        runtime = runtime if runtime is not None else pp._FakeOverlapRuntime()
        await pp._pp_overlapped_opus_loop(
            state, ws, reader, writer, lambda: reader.drained, runtime=runtime
        )
    else:
        await pp._pp_sequential_opus_loop(state, ws, reader, writer, lambda: reader.drained)
    return {"mimi": mimi, "lm": lm, "frames": writer.frames, "texts": ws.sent, "rt": runtime}


class RecordingRuntime(pp._FakeOverlapRuntime):
    """Fake runtime that records allocator hints and stream ordering calls."""

    def __init__(self):
        super().__init__()
        self.records = []
        self.ops = []
        self._ev_n = 0
        self._ev_names = {}
        self._stream_names = {
            id(self.s_lm): "s_lm",
            id(self.s_enc): "s_enc",
            id(self.s_dec): "s_dec",
        }

    def _sname(self, s):
        return self._stream_names.get(id(s), "?")

    def event(self):
        ev = super().event()
        self._ev_n += 1
        self._ev_names[id(ev)] = f"ev{self._ev_n}"
        return ev

    def record(self, ev, s):
        self.ops.append(("record", self._ev_names[id(ev)], self._sname(s)))

    def wait(self, s, ev):
        self.ops.append(("wait", self._sname(s), self._ev_names[id(ev)]))

    def record_stream(self, t, s):
        which = "s_lm" if s is self.s_lm else "s_dec" if s is self.s_dec else "other"
        self.records.append((tuple(t.shape), which))


def test_equivalence():
    chunks = make_chunks(N_FRAMES)
    seq = asyncio.run(run_one(chunks, overlap=False))
    ovl = asyncio.run(run_one(chunks, overlap=True))

    n_out = N_FRAMES - MAX_DELAY
    assert len(seq["frames"]) == n_out, len(seq["frames"])
    assert len(ovl["frames"]) == n_out - 1, len(ovl["frames"])

    want_pcm = np.concatenate(seq["frames"][:-1])
    got_pcm = np.concatenate(ovl["frames"])
    assert np.array_equal(got_pcm, want_pcm), "pcm differs from sequential reference"

    assert ovl["texts"] == seq["texts"][:-1], (ovl["texts"], seq["texts"][:-1])
    assert [c for c, _ in ovl["lm"].inputs] == [c for c, _ in seq["lm"].inputs], "LM input codes differ"
    assert all(not aliased for _, aliased in ovl["lm"].inputs), "LM got the reused Mimi codes buffer"
    assert all(aliased for _, aliased in seq["lm"].inputs), "fake sequential aliasing expectation changed"
    assert ovl["mimi"].code_inputs == seq["mimi"].code_inputs, "encode calls differ"
    assert ovl["mimi"].decode_inputs == seq["mimi"].decode_inputs, "decode inputs differ"

    # text messages: suppressed tokens 0 and 3 are never sent
    sent_tokens = TEXT_SEQ[: n_out - 1]
    want_msgs = [b"\x02" + f" w{t}".encode() for t in sent_tokens if t not in (0, 3)]
    assert ovl["texts"] == want_msgs, (ovl["texts"], want_msgs)
    print(
        f"PASS equivalence: {N_FRAMES} in-frames -> seq {len(seq['frames'])} outputs, "
        f"overlap {len(ovl['frames'])} outputs (+1 frame lag), {len(ovl['texts'])} text msgs"
    )


def test_cross_stream_records():
    chunks = make_chunks(N_FRAMES)
    rt = RecordingRuntime()
    out = asyncio.run(run_one(chunks, overlap=True, runtime=rt))
    n_steps = N_FRAMES
    n_toks = N_FRAMES - MAX_DELAY
    code_recs = [r for r in rt.records if r[1] == "s_lm"]
    tok_recs = [r for r in rt.records if r[1] == "s_dec"]
    assert len(code_recs) == n_steps, (len(code_recs), n_steps)
    assert len(tok_recs) == n_toks, (len(tok_recs), n_toks)
    assert all(r[0] == (1, 8, 1) for r in code_recs), code_recs[:3]
    assert all(r[0] == (1, 17, 1) for r in tok_recs), tok_recs[:3]
    assert len(out["frames"]) == n_toks - 1
    # Stream ordering: first op is ev_init recorded on s_lm, and both side
    # streams wait for it before touching Mimi state (ev1=ev_enc, ev2=ev_tok,
    # ev3/ev4=ev_out pool, ev5=ev_init).
    assert rt.ops[:3] == [
        ("record", "ev5", "s_lm"),
        ("wait", "s_enc", "ev5"),
        ("wait", "s_dec", "ev5"),
    ], rt.ops[:5]
    n_enc_rec = sum(1 for op in rt.ops if op == ("record", "ev1", "s_enc"))
    n_enc_wait = sum(1 for op in rt.ops if op == ("wait", "s_lm", "ev1"))
    assert n_enc_rec == n_enc_wait == N_FRAMES, (n_enc_rec, n_enc_wait)
    i_rec_tok = rt.ops.index(("record", "ev2", "s_lm"))
    n_tok_wait = sum(1 for op in rt.ops if op == ("wait", "s_dec", "ev2"))
    assert n_tok_wait == n_toks, (n_tok_wait, n_toks)
    assert rt.ops.index(("wait", "s_dec", "ev2")) > i_rec_tok
    print(
        f"PASS cross-stream record_stream: {len(code_recs)} codes on s_lm, "
        f"{len(tok_recs)} token tensors on s_dec; init ordering + per-step waits OK"
    )


def test_entry_cpu_fallback():
    chunks = make_chunks(N_FRAMES)
    mimi = FakeMimi()
    lm = FakeLMGen(mimi)
    state = SimpleNamespace(
        frame_size=FRAME,
        device=torch.device("cpu"),
        mimi=mimi,
        other_mimi=NoopMimi(),
        lm_gen=lm,
        text_tokenizer=FakeTokenizer(),
    )
    reader = FakeReader(chunks)
    writer = FakeWriter()
    ws = FakeWs()
    # Default env has PP_OVERLAP=1, but a CPU device must take the sequential path.
    asyncio.run(pp.pp_opus_loop_entry(state, ws, reader, writer, lambda: reader.drained))
    assert len(writer.frames) == N_FRAMES - MAX_DELAY, len(writer.frames)
    ref = asyncio.run(run_one(chunks, overlap=False))
    assert np.array_equal(np.concatenate(writer.frames), np.concatenate(ref["frames"]))
    assert ws.sent == ref["texts"]
    print(f"PASS entry cpu fallback: {len(writer.frames)} outputs, {len(ws.sent)} text msgs (sequential)")


def test_no_output():
    chunks = make_chunks(MAX_DELAY - 1)
    seq = asyncio.run(run_one(chunks, overlap=False))
    ovl = asyncio.run(run_one(chunks, overlap=True))
    assert seq["frames"] == [] and ovl["frames"] == []
    assert seq["texts"] == [] and ovl["texts"] == []
    assert len(seq["lm"].inputs) == len(ovl["lm"].inputs) == MAX_DELAY - 1
    print("PASS no-output session exits cleanly")


def test_server_patch():
    real_server = Path("/content/personaplex-7b-quantized/moshi/moshi/server.py")
    if not real_server.is_file():
        print(f"SKIP server patch: {real_server} not found (clone the fork first)")
        return
    tmp = Path(tempfile.mkdtemp(prefix="pp_patch_test_"))
    try:
        (tmp / "moshi").mkdir()
        (tmp / "moshi" / "__init__.py").write_text("", encoding="utf-8")
        server_copy = tmp / "moshi" / "server.py"
        shutil.copyfile(real_server, server_copy)
        orig = server_copy.read_text(encoding="utf-8")
        assert "async def opus_loop():" in orig and "async def send_loop():" in orig
        # a stray markdown fence in the fork is stripped by pp_start before install
        lines = [ln for ln in orig.splitlines(keepends=True) if not ln.lstrip().startswith("```")]
        server_copy.write_text("".join(lines), encoding="utf-8")
        orig_clean = server_copy.read_text(encoding="utf-8")

        saved_moshi = sys.modules.pop("moshi", None)
        sys.path.insert(0, str(tmp))
        try:
            import moshi  # noqa: F401

            assert Path(moshi.__file__).resolve().parent == (tmp / "moshi").resolve()
            ok = pp._patch_server_opus_loop(verbose=False)
            assert ok is True, "patch returned False"
            patched = server_copy.read_text(encoding="utf-8")
            assert "pp_opus_loop_entry" in patched
            assert "all_pcm_data" not in patched.split("async def send_loop():")[0]
            compile(patched, str(server_copy), "exec")
            assert "lambda: close" in patched
            # show the adapter block
            i = patched.index("async def opus_loop():")
            print("ADAPTER BLOCK:")
            print(patched[i : i + 420])
            # idempotent
            assert pp._patch_server_opus_loop(verbose=False) is True
            assert server_copy.read_text(encoding="utf-8") == patched
        finally:
            sys.path.remove(str(tmp))
            for k in [k for k in sys.modules if k == "moshi" or k.startswith("moshi.")]:
                sys.modules.pop(k, None)
            if saved_moshi is not None:
                sys.modules["moshi"] = saved_moshi
        print(
            f"PASS server patch: {len(orig_clean)} -> {len(patched)} bytes, compiles, idempotent, "
            f"removed {len(orig_clean.splitlines()) - len(patched.splitlines())} lines"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    tests = [
        ("equivalence", test_equivalence),
        ("cross_stream_records", test_cross_stream_records),
        ("entry_cpu_fallback", test_entry_cpu_fallback),
        ("no_output", test_no_output),
        ("server_patch", test_server_patch),
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"PPTEST {'ALL PASS' if failed == 0 else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
