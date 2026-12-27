"""T4-friendly (12.7 GB RAM) 4-bit PersonaPlex loader.

Replaces ``moshi.models.loaders.get_moshi_lm`` at runtime.

Why this exists
---------------
The cookertron 4-bit fork loads the whole 16.7 GB ``model.safetensors`` into
CPU RAM before quantizing.  A free Colab T4 runtime only has 12.7 GB RAM, so
that OOMs.  This version streams the checkpoint tensor-by-tensor, re-shards it
to disk (~1 GiB shards) in the exact layout accelerate/bitsandbytes expects,
quantizes the main transformer linears to NF4 4-bit, and never holds the full
checkpoint in RAM.

Quality: the audio depformer, all embeddings, the attention QKV projections
(raw fp16 parameters), the output heads (``linears``) and the text head
(``text_linear``) stay in fp16; only the transformer's out-projection and
feed-forward / gating linears are 4-bit.

Everything runs in float16 because Tesla T4 (sm_75) has no native bf16.
"""
from __future__ import annotations

import asyncio
import functools
import gc
import json
import os
import shutil
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_MAX_SHARD_BYTES = 1024 ** 3  # 1 GiB
_DEPFORMER_MARK = "depformer"


def _log(msg: str) -> None:
    print(f"[pp-patch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _ShardWriter:
    """Accumulates tensors and writes them as <=1 GiB safetensors shards."""

    def __init__(self, folder: str, prefix: str, record_map: dict | None):
        self.folder = folder
        self.prefix = prefix
        self.record_map = record_map
        self.idx = 0
        self.buf: dict = {}
        self.bytes = 0

    def add(self, key: str, tensor: torch.Tensor) -> None:
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self.buf[key] = tensor
        self.bytes += tensor.numel() * tensor.element_size()
        if self.bytes >= _MAX_SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        name = f"{self.prefix}-{self.idx:05d}.safetensors"
        save_file(self.buf, os.path.join(self.folder, name))
        if self.record_map is not None:
            for k in self.buf:
                self.record_map[k] = name
        self.idx += 1
        self.buf = {}
        self.bytes = 0


def _stream_checkpoint_to_shards(src_path: str, model_sd: dict, copy_missing_weights: bool, out_dir: str):
    """Re-shard model.safetensors without loading it fully into RAM.

    Returns ``(main_dir, depformer_shard_paths)``.  ``main_dir`` contains
    ``model-000NN.safetensors`` plus ``model.safetensors.index.json`` and is
    directly loadable by ``accelerate.utils.load_and_quantize_model``.
    The depformer tensors (which stay unquantized) are written separately.
    """
    t0 = time.time()
    src = safe_open(str(src_path), framework="pt", device="cpu")
    src_keys = list(src.keys())
    src_set = set(src_keys)
    model_keys = list(model_sd.keys())
    _log(f"checkpoint has {len(src_keys)} tensors; model expects {len(model_keys)}")

    # Same rule as the cookertron loader: keys the model needs but the
    # checkpoint lacks are filled by copying codebooks 0..7 -> 8..15.
    fill_plan: dict[str, str] = {}
    if copy_missing_weights:
        to_replace = ["gating", "linears", "depformer_in", "depformer_emb", "emb"]
        for name in model_keys:
            if name in src_set:
                continue
            for old, new in zip(range(8), range(8, 16)):
                for rep in to_replace:
                    needle = f"{rep}.{new}."
                    if needle in name:
                        cand = name.replace(needle, f"{rep}.{old}.")
                        if cand in src_set:
                            fill_plan[name] = cand
                            break
                if name in fill_plan:
                    break
    _log(f"keys to fill by copying codebooks 0-7 -> 8-15: {len(fill_plan)}")

    main_dir = os.path.join(out_dir, "main")
    dep_dir = os.path.join(out_dir, "depformer")
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(dep_dir, exist_ok=True)

    weight_map: dict[str, str] = {}
    main_w = _ShardWriter(main_dir, "model", weight_map)
    dep_w = _ShardWriter(dep_dir, "depformer", None)
    stats = {"main": 0, "depformer": 0}
    n_done = 0
    n_expanded = 0

    def emit(key: str, tensor: torch.Tensor) -> None:
        nbytes = tensor.numel() * tensor.element_size()
        if _DEPFORMER_MARK in key:
            dep_w.add(key, tensor)
            stats["depformer"] += nbytes
        else:
            main_w.add(key, tensor)
            stats["main"] += nbytes

    for key in src_keys:
        t = src.get_tensor(key)
        # cookertron patch 1: depformer self-attn weights come in an
        # 8-codebook layout; duplicate them to cover 16 codebooks.
        # (The fork repeats the tensor along dim 0; its
        # copy_missing_weights=False branch slices a meta tensor and cannot
        # work, so always duplicate.)
        if "depformer" in key and "self_attn" in key and key in model_sd:
            target_shape = tuple(model_sd[key].shape)
            if tuple(t.shape) != target_shape:
                t = torch.cat([t, t], dim=0)
                n_expanded += 1
                if tuple(t.shape) != target_shape:
                    _log(f"WARNING: after expansion {key}: {tuple(t.shape)} != {target_shape}")
        emit(key, t)
        del t
        n_done += 1
        if n_done % 150 == 0:
            _log(f"  re-sharded {n_done}/{len(src_keys)} source tensors ...")

    # cookertron patch 2: emit copies for keys missing from the checkpoint.
    # .clone() is required: safetensors' get_tensor for the same source key
    # returns tensors sharing storage, and save_file refuses shards with
    # shared-memory tensors (e.g. gating.0.weight + gating.8.weight).
    for name, cand in fill_plan.items():
        t = src.get_tensor(cand).clone()
        emit(name, t)
        del t

    main_w.flush()
    dep_w.flush()

    dep_shards = [
        os.path.join(dep_dir, f"depformer-{i:05d}.safetensors") for i in range(dep_w.idx)
    ]
    del src, fill_plan
    gc.collect()

    main_total = sum(
        os.path.getsize(os.path.join(main_dir, f))
        for f in os.listdir(main_dir)
        if f.endswith(".safetensors")
    )
    with open(os.path.join(main_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": main_total}, "weight_map": weight_map}, f)

    _log(
        "re-shard done in %.0fs: main=%.1f GiB (%d shards, %d expanded), depformer=%.1f GiB (%d shards)"
        % (
            time.time() - t0,
            stats["main"] / 2**30,
            main_w.idx,
            n_expanded,
            stats["depformer"] / 2**30,
            dep_w.idx,
        )
    )
    return main_dir, dep_shards


def get_moshi_lm_streaming(
    loaders,
    filename,
    copy_missing_weights: bool = True,
    device="cuda",
    dtype=None,
    delays=None,
    quantize: str = "4bit",
):
    """Memory-safe equivalent of ``loaders.get_moshi_lm(..., quantize=...)``."""
    from accelerate import init_empty_weights
    from accelerate.utils import BnbQuantizationConfig, load_and_quantize_model
    from moshi.modules.gating import ActivationGating

    # ActivationGating uses F.linear directly, which cannot take bnb weights.
    # Route it through module calls (same patch as the cookertron loader).
    def _gating_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_in(x)
        B, T, _ = x.shape
        x = x.view(B, T, 2, -1)
        x = self.activation(x[..., 0, :]) * x[..., 1, :]
        x = self.linear_out(x)
        return x

    ActivationGating.forward = _gating_forward

    compute_dtype = torch.float16  # T4 has no native bf16
    lm_kwargs = dict(loaders._lm_kwargs)
    lm_kwargs["dep_q"] = 16
    if delays is not None:
        lm_kwargs["delays"] = delays

    _log(f"building meta model (dtype={compute_dtype}, quantize={quantize})")
    with init_empty_weights():
        model = loaders.LMModel(device=torch.device("meta"), dtype=compute_dtype, **lm_kwargs)
    model_sd = model.state_dict()

    work_parent = "/content" if os.path.isdir("/content") else None
    work_dir = tempfile.mkdtemp(prefix="pp_quant_", dir=work_parent)
    try:
        main_dir, dep_shards = _stream_checkpoint_to_shards(
            str(filename), model_sd, copy_missing_weights, work_dir
        )
        del model_sd
        gc.collect()

        # Keep depformer tensors away from the quantizer.
        real_depformer = model.depformer
        real_depformer_in = model.depformer_in
        real_depformer_emb = model.depformer_emb
        real_depformer_text_emb = getattr(model, "depformer_text_emb", None)
        model.depformer = nn.Identity()
        model.depformer_in = nn.Identity()
        model.depformer_emb = nn.Identity()
        if real_depformer_text_emb is not None:
            model.depformer_text_emb = nn.Identity()

        dev = torch.device(device)
        if dev.type == "cuda":
            dev = torch.device("cuda", torch.cuda.current_device())

        # Keep the audio output heads (33M params) and the text head
        # (131M params) in fp16 for quality; they are tiny next to the
        # transformer and are already loaded in fp16 on the GPU.  Passing an
        # explicit skip list also avoids accelerate's get_keys_to_not_convert
        # deepcopy of the meta model.
        bnb_config = BnbQuantizationConfig(
            load_in_4bit=(quantize == "4bit"),
            load_in_8bit=(quantize == "8bit"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            llm_int8_threshold=6.0,
            torch_dtype=compute_dtype,
            skip_modules=["linears", "text_linear"],
        )

        _log("quantizing main transformer linears to NF4 (fp16 compute) and loading them onto the GPU ...")
        t0 = time.time()
        model = load_and_quantize_model(
            model,
            bnb_quantization_config=bnb_config,
            weights_location=main_dir,
            device_map={"": str(dev)},
            offload_folder=None,
            offload_state_dict=False,
        )
        _log(f"quantized main transformer ready in {time.time() - t0:.0f}s")

        # Restore depformer modules, load their (unquantized) weights in fp16.
        model.depformer = real_depformer
        model.depformer_in = real_depformer_in
        model.depformer_emb = real_depformer_emb
        if real_depformer_text_emb is not None:
            model.depformer_text_emb = real_depformer_text_emb

        _log(f"loading depformer weights ({len(dep_shards)} shard(s)) ...")
        for shard_path in dep_shards:
            sd = load_file(shard_path, device="cpu")
            model.load_state_dict(sd, assign=True, strict=False)
            del sd
            gc.collect()
        for module in (
            model.depformer,
            model.depformer_in,
            model.depformer_emb,
            real_depformer_text_emb,
        ):
            if module is not None:
                module.to(device=dev, dtype=compute_dtype)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.eval()

        # Fused fp16 RMSNorm (F.rms_norm) is one kernel instead of ~8 small
        # ones per norm.  The upstream model keeps the norm scales in fp32
        # (rms_norm_f32); cast them to the compute dtype so the fused kernel
        # can run directly on the fp16 activations.
        try:
            from moshi.modules.transformer import RMSNorm as _RMSNorm

            n_norm = 0
            for module in model.modules():
                if isinstance(module, _RMSNorm):
                    if module.alpha.dtype != compute_dtype:
                        module.alpha.data = module.alpha.data.to(compute_dtype)
                    module.dtype = None
                    n_norm += 1
            _log(f"prepared {n_norm} RMSNorm layers for fused fp16 normalization")
        except Exception as exc:  # noqa: BLE001
            _log(f"RMSNorm fp16 preparation skipped: {type(exc).__name__}: {exc}")

        meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
        meta_buffers = [n for n, b in model.named_buffers() if b.device.type == "meta"]
        if meta_params or meta_buffers:
            _log(
                f"WARNING: {len(meta_params)} params / {len(meta_buffers)} buffers still on meta: "
                f"{meta_params[:8]} {meta_buffers[:8]}"
            )
        if torch.cuda.is_available():
            _log(
                "model ready; VRAM allocated = %.2f GiB, reserved = %.2f GiB"
                % (torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30)
            )
        else:
            _log("model ready")
        return model
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()


def _patch_voice_prompt_loader() -> None:
    """torch >= 2.6 defaults to weights_only=True; the .pt voice prompts are
    trusted files from the official voices.tgz and load with weights_only=False."""
    from moshi.models.lm import LMGen

    if getattr(LMGen.load_voice_prompt_embeddings, "_pp_t4_patch", False):
        return

    def load_voice_prompt_embeddings(self, path: str):
        self.voice_prompt = path
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.voice_prompt_audio = None
        # The upstream .pt files were saved from a bf16 model.  Mixing bf16
        # embeddings with our fp16 weights promotes residual adds to fp32 and
        # breaks the fp16 text head, so cast everything to the loaded dtype.
        model_dtype = self.lm_model.emb[0].weight.dtype
        self.voice_prompt_embeddings = state["embeddings"].to(
            device=self.lm_model.device, dtype=model_dtype
        )
        self.voice_prompt_cache = state["cache"].to(
            device=self.lm_model.device, dtype=torch.long
        )

    load_voice_prompt_embeddings._pp_t4_patch = True
    LMGen.load_voice_prompt_embeddings = load_voice_prompt_embeddings


def _install_graphsafe_mimi_streaming(verbose: bool = True) -> None:
    """Make Mimi's streaming conv caches safe to capture in a CUDA graph.

    The upstream streaming convs store ``previous`` / ``partial`` as *views* of
    freshly allocated outputs.  Replaying a captured graph reuses the same
    buffers, so those views alias the new output and corrupt the overlap-add
    cache.  Re-copy the overlap region into persistent buffers with in-place
    ``copy_`` / ``add_`` operations instead; behaviour is bit-identical to the
    eager implementation (verified: identical codes and waveforms).
    """
    import math

    from moshi.modules import streaming as _st

    if getattr(_st.RawStreamingConv1d.forward, "_pp_graphsafe", False):
        return

    def _conv1d(self, input):
        stride = self.stride[0]
        kernel = (self.kernel_size[0] - 1) * self.dilation[0] + 1
        state = self._streaming_state
        if state is None:
            return torch.nn.Conv1d.forward(self, input)
        previous = state.previous
        if previous is not None:
            input = torch.cat([previous, input], dim=-1)
        B, C, T = input.shape
        num_frames = max(0, int(math.floor((T - kernel) / stride) + 1))
        offset = num_frames * stride
        new_prev = input[..., offset:]
        buf = getattr(state, "_pp_prev_buf", None)
        if buf is not None and buf.shape == new_prev.shape and buf.dtype == new_prev.dtype:
            buf.copy_(new_prev)
            state.previous = buf
        else:
            buf = new_prev.clone()
            state._pp_prev_buf = buf
            state.previous = buf
        if num_frames > 0:
            input_length = (num_frames - 1) * stride + kernel
            return torch.nn.Conv1d.forward(self, input[..., :input_length])
        return torch.empty(B, self.out_channels, 0, device=input.device, dtype=input.dtype)

    def _convtr(self, x):
        B, C, T = x.shape
        stride = self.stride[0]
        kernel = self.kernel_size[0]
        state = self._streaming_state
        if state is None:
            return torch.nn.ConvTranspose1d.forward(self, x)
        if T == 0:
            return torch.empty(B, self.out_channels, 0, device=x.device, dtype=x.dtype)
        out = torch.nn.ConvTranspose1d.forward(self, x)
        OT = out.shape[-1]
        PT = kernel - stride
        if PT <= 0:
            return out
        partial = state.partial
        buf = getattr(state, "_pp_partial_buf", None)
        ok = buf is not None and buf.shape == (B, self.out_channels, PT) and buf.dtype == out.dtype
        if partial is not None:
            seg = out[..., :PT]
            if ok:
                seg.add_(buf)
            else:
                seg.add_(partial)
            if self.bias is not None:
                seg.sub_(self.bias[:, None])
        if ok:
            buf.copy_(out[..., OT - PT:])
        else:
            buf = out[..., OT - PT:].clone()
            state._pp_partial_buf = buf
        state.partial = buf
        return out[..., : OT - PT]

    _conv1d._pp_graphsafe = True
    _convtr._pp_graphsafe = True
    _st.RawStreamingConv1d.forward = _conv1d
    _st.RawStreamingConvTranspose1d.forward = _convtr
    if verbose:
        _log("graph-safe Mimi streaming conv caches installed")


def _wrap_mimi_graphs(inst, verbose: bool = True) -> None:
    """Run the first Mimi codec's encode/decode as whole-step CUDA graphs.

    Mimi launches ~1000 tiny kernels per frame (Python/launch bound on the T4),
    while the actual GPU work is only a few ms.  Graph replay cuts a full
    encode+decode from ~22 ms to ~9 ms per frame.  Graphs are invalidated on
    ``reset_streaming`` / ``_start_streaming`` and recaptured on the next two
    calls with the same input shape, so normal sessions stay graph-replayed
    while one-off shapes (e.g. voice prompts) fall back to eager mode.  Each
    graph is captured on the CUDA stream that will replay it (encode on
    s_enc, decode on s_dec) so concurrently replayed graphs never share a
    capture-stream workspace.
    """
    if os.environ.get("PP_MIMI_GRAPH", "1") != "1":
        return
    if not torch.cuda.is_available() or getattr(inst, "_pp_graph_wrapped", False):
        return
    try:
        from torch import cuda
        import moshi.utils.compile as _mcomp
    except Exception as exc:  # noqa: BLE001
        _log(f"Mimi CUDA graph wrap skipped: {type(exc).__name__}: {exc}")
        return

    versions = {"n": 0}
    wrappers = []

    def _disable_inner():
        st = getattr(inst, "_streaming_state", None)
        if st is None:
            return
        for name in ("graphed_tr_enc", "graphed_tr_dec"):
            g = getattr(st, name, None)
            if g is not None:
                g.disable = True

    class _GraphCall:
        def __init__(self, fn, name):
            self.fn = fn
            self.name = name
            self.g = None
            self.a = None
            self.o = None
            self.key = None
            self.mode = 0
            self.captures = 0
            self.failed = False

        def invalidate(self):
            self.g = None
            self.a = None
            self.o = None
            self.key = None
            self.mode = 0

        def __call__(self, t):
            if self.failed or not isinstance(t, torch.Tensor) or not t.is_cuda:
                return self.fn(t)
            key = (versions["n"], tuple(t.shape), t.dtype)
            if key != self.key:
                self.invalidate()
                self.key = key
            if self.g is None:
                if self.mode == 0:
                    self.mode = 1
                    with torch.no_grad():
                        return self.fn(t)
                try:
                    self.a = t.clone()
                    self.g = cuda.CUDAGraph()
                    # Capture on the stream this graph will be replayed on
                    # (s_enc for encode, s_dec for decode), not on torch's
                    # process-wide default_capture_stream.  Graphs captured
                    # on that one shared stream bake in its cuBLAS/cuDNN
                    # workspace buffers; replaying them concurrently on
                    # s_lm / s_enc / s_dec would then race inside split-K
                    # GEMM reductions and can wedge the GPU (100% spin,
                    # events never complete).  One capture stream per replay
                    # stream keeps each graph's workspaces private to it.
                    cap_stream = torch.cuda.current_stream()
                    if cap_stream == torch.cuda.default_stream(cap_stream.device):
                        # The default stream cannot be captured.  Prompt-phase
                        # calls made from it use torch's side stream; their
                        # graphs are dropped by the reset before the loop.
                        cap_stream = None
                    with _mcomp._set_in_cuda_graph():
                        with torch.no_grad():
                            with cuda.graph(self.g, stream=cap_stream):
                                self.o = self.fn(self.a)
                    self.captures += 1
                    self.g.replay()
                except Exception as exc:  # noqa: BLE001
                    self.g = None
                    self.a = None
                    self.o = None
                    self.failed = True
                    print(
                        f"[pp-opt] Mimi {self.name} CUDA graph capture failed, eager fallback: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    return self.fn(t)
                if verbose:
                    print(f"[pp-opt] Mimi {self.name} CUDA graph active (replay)", flush=True)
                return self.o
            self.a.copy_(t)
            self.g.replay()
            return self.o

    wrappers.append(_GraphCall(inst.encode, "encode"))
    wrappers.append(_GraphCall(inst.decode, "decode"))

    def _invalidate_all():
        versions["n"] += 1
        for w in wrappers:
            w.invalidate()

    orig_reset = inst.reset_streaming
    orig_start = inst._start_streaming
    orig_stop = getattr(inst, "_stop_streaming", None)

    def _reset(*args, **kwargs):
        _invalidate_all()
        out = orig_reset(*args, **kwargs)
        _disable_inner()
        return out

    def _start(*args, **kwargs):
        _invalidate_all()
        out = orig_start(*args, **kwargs)
        _disable_inner()
        return out

    def _stop(*args, **kwargs):
        _invalidate_all()
        return orig_stop(*args, **kwargs)

    inst.encode = wrappers[0]
    inst.decode = wrappers[1]
    inst.reset_streaming = _reset
    inst._start_streaming = _start
    if orig_stop is not None:
        inst._stop_streaming = _stop
    inst._pp_graph_wrapped = True
    if verbose:
        _log("Mimi encode/decode CUDA graph wrappers installed")


def _install_runtime_optimizations(verbose: bool = True) -> None:
    """Speed fixes for realtime use on a free T4.

    1. ``moshi/server.py`` creates two identical Mimi codecs (``mimi`` and
       ``other_mimi``) and runs encode/decode on both, discarding the second
       result.  Make the second codec a no-op; saves two full Mimi passes per
       frame.
    2. The fork disables CUDA graphs whenever bitsandbytes layers are present.
       We re-enable them (``PP_CUDAGRAPH=1``, default) through a safe wrapper
       that falls back to eager execution if capture/replay fails.  Graphs
       remove the per-step Python/kernel-launch overhead of the main
       transformer and the 16-step depformer loop - the main reason a T4
       cannot keep up with realtime audio.
    3. Optional per-step timing log (``PP_TIMING=1``) to verify the realtime
       factor.  It synchronizes the device every step, so it defaults to off
       while the stream-overlapped opus loop (``PP_OVERLAP=1``, default) is
       enabled; the overlapped loop logs wall-clock throughput itself.
    4. Whole-step CUDA graphs for Mimi encode/decode, built on graph-safe
       streaming conv caches, so the remaining ~20 ms/frame of Mimi launch
       overhead drops to a few ms.
    5. ``server.py`` opus_loop is redirected to :func:`pp_opus_loop_entry`,
       which runs Mimi encode/decode on their own CUDA streams in parallel
       with the LM step (see ``_pp_overlapped_opus_loop``).
    """
    import moshi.models.loaders as _loaders
    import moshi.models.lm as _lm
    from moshi.models.lm import LMGen

    # --- 1. second Mimi codec is unused -------------------------------------
    if not getattr(_loaders.get_mimi, "_pp_skip_patch", False):
        orig_get_mimi = _loaders.get_mimi
        created = {"n": 0}

        def get_mimi(*args, **kwargs):
            inst = orig_get_mimi(*args, **kwargs)
            created["n"] += 1
            if created["n"] == 1:
                _wrap_mimi_graphs(inst, verbose)
            else:
                inst.encode = lambda *a, **k: None
                inst.decode = lambda *a, **k: None
                if verbose:
                    _log("second Mimi codec made a no-op (server.py discards its output)")
            return inst

        get_mimi._pp_skip_patch = True
        _loaders.get_mimi = get_mimi

    # --- 1b. graph-safe Mimi streaming state --------------------------------
    try:
        _install_graphsafe_mimi_streaming(verbose)
    except Exception as exc:  # noqa: BLE001
        _log(f"graph-safe Mimi streaming patch skipped: {type(exc).__name__}: {exc}")

    # --- 2. CUDA graphs with bitsandbytes ----------------------------------
    use_graphs = os.environ.get("PP_CUDAGRAPH", "1") == "1"
    overlap_on = os.environ.get("PP_OVERLAP", "1") == "1"
    # Sync-based per-step timing calls torch.cuda.synchronize() around every LM
    # step, which serializes the device and defeats stream overlap.  It is
    # therefore opt-in (PP_TIMING=1) while overlap is enabled; the overlapped
    # opus loop logs wall-clock throughput itself ([pp-overlap]).
    timing_on = os.environ.get("PP_TIMING", "0" if overlap_on else "1") == "1"
    _prof = {"last": {}}

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    _timed_names = ("forward_codes", "depformer_step")
    if use_graphs and not getattr(_lm.CUDAGraphed, "_pp_safe_patch", False):
        base = _lm.CUDAGraphed

        class SafeCUDAGraphed(base):  # type: ignore[misc, valid-type]
            def __init__(self, func, warmup_steps: int = 1, disable: bool = False):
                # On CUDA ignore the bitsandbytes => disable flag, but fall back
                # eagerly if capture or replay raises.  Without CUDA honor the
                # caller's disable flag so CPU use never attempts capture.
                super().__init__(
                    func,
                    warmup_steps=warmup_steps,
                    disable=disable if not torch.cuda.is_available() else False,
                )

            def __call__(self, *args, **kwargs):
                name = getattr(self, "_pp_name", None)
                if name is None:
                    name = getattr(getattr(self, "func", None), "__name__", "?")
                    self._pp_name = name
                track = timing_on and name in _timed_names
                if track:
                    _sync()
                    t0 = time.perf_counter()
                if self.disable:
                    out = self.func(*args, **kwargs)
                else:
                    try:
                        out = super().__call__(*args, **kwargs)
                    except Exception as exc:  # noqa: BLE001
                        print(
                            "[pp-opt] CUDA graph capture/replay failed, using eager mode: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        self.disable = True
                        self._graph = None
                        self._output = None
                        self._args = None
                        out = self.func(*args, **kwargs)
                if track:
                    _sync()
                    _prof["last"][name] = time.perf_counter() - t0
                self._pp_calls = getattr(self, "_pp_calls", 0) + 1
                if not getattr(self, "_pp_logged", False) and self._pp_calls >= 4:
                    self._pp_logged = True
                    if self.disable:
                        state = "disabled/eager"
                    elif self._graph is not None:
                        state = "ACTIVE"
                    else:
                        state = "NOT captured"
                    print(f"[pp-opt] {name} CUDA graph: {state}", flush=True)
                return out

        SafeCUDAGraphed._pp_safe_patch = True
        _lm.CUDAGraphed = SafeCUDAGraphed
        if verbose:
            _log("CUDA graphs re-enabled for the 4-bit LM (safe fallback to eager)")

    # --- 3. fused RMSNorm and fast streaming depformer attention -----------
    try:
        import torch.nn.functional as _F
        import moshi.modules.transformer as _tr

        if hasattr(_F, "rms_norm") and not getattr(_tr._rms_norm, "_pp_fused", False):
            _orig_rms = _tr._rms_norm

            def _fast_rms_norm(x, alpha, dtype, eps):
                if x.is_cuda and x.dtype in (torch.float16, torch.float32, torch.bfloat16):
                    w = alpha.reshape(-1)
                    if w.dtype != x.dtype:
                        w = w.to(x.dtype)
                    return _F.rms_norm(x, (x.shape[-1],), w, eps)
                return _orig_rms(x, alpha, dtype, eps)

            _fast_rms_norm._pp_fused = True
            _tr._rms_norm = _fast_rms_norm
            if verbose:
                _log("fused CUDA RMSNorm enabled (F.rms_norm)")

        if not getattr(_tr.StreamingMultiheadAttention.forward, "_pp_fast_streaming", False):
            _orig_attn_forward = _tr.StreamingMultiheadAttention.forward

            def _fast_attn_forward(self, query, key, value):
                state = self._streaming_state
                T = query.shape[1]
                if (
                    state is not None
                    and self.weights_per_step
                    and T == 1
                    and self.rope is None
                    and self.context is None
                    and self.causal
                    and state.kv_cache.capacity == self.weights_per_step
                    and state.offset_cpu < self.weights_per_step
                ):
                    # Depformer streaming: capacity == weights_per_step (16),
                    # state is recreated each frame, positions are visited
                    # 0..15 in order.  Write the new K/V directly at slot
                    # offset_cpu and attend only over the valid prefix,
                    # instead of building a 16-slot mask and ring indexes.
                    pos = state.offset_cpu
                    projected = _tr.multi_linear(
                        self.weights_per_step, self.in_proj_weight, query, pos
                    )
                    b = projected.shape[0]
                    q, k, v = projected.view(
                        b, 1, 3, self.num_heads, self.embed_dim // self.num_heads
                    ).permute(2, 0, 3, 1, 4)
                    cache = state.kv_cache.cache
                    cache[0][:, :, pos : pos + 1].copy_(k)
                    cache[1][:, :, pos : pos + 1].copy_(v)
                    keys = cache[0][:, :, : pos + 1]
                    vals = cache[1][:, :, : pos + 1]
                    out = _F.scaled_dot_product_attention(
                        q, keys, vals, None, dropout_p=0.0
                    )
                    out = out.permute(0, 2, 1, 3).reshape(b, 1, self.embed_dim)
                    out = _tr.multi_linear(
                        self.weights_per_step, self.out_proj.weight, out, pos
                    )
                    state.offset.add_(1)
                    state.offset_cpu += 1
                    return out
                return _orig_attn_forward(self, query, key, value)

            _fast_attn_forward._pp_fast_streaming = True
            _tr.StreamingMultiheadAttention.forward = _fast_attn_forward
            if verbose:
                _log("fast streaming depformer attention enabled")
    except Exception as exc:  # noqa: BLE001
        _log(f"norm/attention optimization skipped: {type(exc).__name__}: {exc}")

    # --- 4. per-step timing -------------------------------------------------
    if timing_on and not getattr(LMGen.step, "_pp_timed", False):
        orig_step = LMGen.step
        stat = {"n": 0, "step": 0.0, "main": 0.0, "depth": 0.0, "other": 0.0, "t": time.time()}

        @functools.wraps(orig_step)
        def step(self, *args, **kwargs):
            _prof["last"].pop("forward_codes", None)
            _prof["last"].pop("depformer_step", None)
            _sync()
            t0 = time.perf_counter()
            out = orig_step(self, *args, **kwargs)
            _sync()
            dt = time.perf_counter() - t0
            last = _prof["last"]
            main = last.get("forward_codes", 0.0)
            depth = last.get("depformer_step", 0.0)
            stat["step"] += dt
            stat["main"] += main
            stat["depth"] += depth
            stat["other"] += max(0.0, dt - main - depth)
            stat["n"] += 1
            if stat["n"] >= 50:
                n = stat["n"]
                elapsed = time.time() - stat["t"]
                ms = lambda key: stat[key] / n * 1000.0
                print(
                    f"[pp-time {time.strftime('%H:%M:%S')}] {n} frames in {elapsed:.1f}s: "
                    f"avg step {ms('step'):.1f} ms (main {ms('main'):.1f}, "
                    f"depth {ms('depth'):.1f}, rest {ms('other'):.1f}), "
                    f"{elapsed / (n * 0.08):.2f}x realtime",
                    flush=True,
                )
                stat.update(n=0, step=0.0, main=0.0, depth=0.0, other=0.0, t=time.time())
            return out

        step._pp_timed = True
        LMGen.step = step


# ---------------------------------------------------------------------------
# Stream-overlapped server loop
# ---------------------------------------------------------------------------
# server.py's stock opus_loop runs encode -> LM step -> decode sequentially on
# the default CUDA stream.  With graphed Mimi that is ~75 ms LM + ~9 ms Mimi
# per 80 ms frame, i.e. slower than realtime on a T4.  The loop below runs
#   s_enc : H2D copy, Mimi encode(t), private copy of the codes
#   s_lm  : LMGen.step(t)          (default stream, CUDA-graphed LM)
#   s_dec : Mimi decode(t), async D2H copy of pcm + text token into pinned RAM
# concurrently, and writes out frame t-1 while LM(t) runs on the GPU, so the
# ~9 ms of Mimi work can hide behind the LM step.  Output is delayed by one
# frame (~80 ms) versus the stock loop.

_PP_LOOP_MODE_LOGGED = {"mode": None}
_PP_SERVER_ADAPTER_MARK = "pp_opus_loop_entry"


def _pp_log_loop_mode(mode: str, extra: str = "") -> None:
    if _PP_LOOP_MODE_LOGGED["mode"] == mode:
        return
    _PP_LOOP_MODE_LOGGED["mode"] = mode
    print(f"[pp-overlap {time.strftime('%H:%M:%S')}] opus loop mode: {mode}{extra}", flush=True)


class _CudaOverlapRuntime:
    """CUDA streams/events/device-copies used by the overlapped opus loop."""

    def __init__(self, device):
        self.device = device
        self.s_lm = torch.cuda.current_stream(device)
        self.s_enc = torch.cuda.Stream(device=device)
        self.s_dec = torch.cuda.Stream(device=device)

    def stream(self, s):
        return torch.cuda.stream(s)

    def event(self, timing=False):
        return torch.cuda.Event(enable_timing=bool(timing))

    def record(self, ev, s):
        ev.record(s)

    def wait(self, s, ev):
        s.wait_event(ev)

    def clone(self, t):
        # Called while the producing stream is current; enqueues the copy there.
        return t.clone()

    def record_stream(self, t, s):
        # Cross-stream use: keep the caching allocator from reusing the block
        # until stream s has passed the point where t was last used.
        t.record_stream(s)

    def copy_in(self, cpu_tensor):
        # Called inside stream(s_enc); small pageable H2D copy.
        return cpu_tensor.to(device=self.device)[None, None]

    def pinned_copy(self, t):
        # Called inside stream(s_dec); true async D2H into pinned host memory.
        buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        buf.copy_(t, non_blocking=True)
        return buf

    def elapsed_ms(self, start, end):
        return float(start.elapsed_time(end))

    def synchronize(self):
        # Drain every stream the loop touched.  The side streams are needed so
        # no decode/encode is still using Mimi streaming state when the next
        # session resets it in place; s_lm is needed because a later session's
        # default-stream reset must not race a decode that waits on s_lm.
        self.s_enc.synchronize()
        self.s_dec.synchronize()
        self.s_lm.synchronize()


class _FakeOverlapRuntime:
    """Synchronous CPU stand-in for ``_CudaOverlapRuntime`` (unit tests only)."""

    class _Stream:
        def wait_event(self, ev):
            pass

        def synchronize(self):
            pass

    class _Event:
        def record(self, stream=None):
            pass

        def synchronize(self):
            pass

    def __init__(self, device=None):
        self.device = device
        self.s_lm = self._Stream()
        self.s_enc = self._Stream()
        self.s_dec = self._Stream()

    def stream(self, s):
        return nullcontext()

    def event(self, timing=False):
        return self._Event()

    def record(self, ev, s):
        pass

    def wait(self, s, ev):
        pass

    def clone(self, t):
        return t.clone()

    def record_stream(self, t, s):
        pass

    def copy_in(self, cpu_tensor):
        return cpu_tensor[None, None]

    def pinned_copy(self, t):
        return t.clone()

    def elapsed_ms(self, start, end):
        return 0.0

    def synchronize(self):
        pass


async def _pp_sequential_opus_loop(state, ws, opus_reader, opus_writer, is_closed):
    """Faithful copy of the fork's stock sequential opus_loop (fallback path)."""
    all_pcm_data = None

    while True:
        if is_closed():
            return
        await asyncio.sleep(0.001)
        pcm = opus_reader.read_pcm()
        if pcm.shape[-1] == 0:
            continue
        if all_pcm_data is None:
            all_pcm_data = pcm
        else:
            all_pcm_data = np.concatenate((all_pcm_data, pcm))
        while all_pcm_data.shape[-1] >= state.frame_size:
            chunk = all_pcm_data[: state.frame_size]
            all_pcm_data = all_pcm_data[state.frame_size:]
            chunk = torch.from_numpy(chunk)
            chunk = chunk.to(device=state.device)[None, None]
            codes = state.mimi.encode(chunk)
            _ = state.other_mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = state.lm_gen.step(codes[:, :, c : c + 1])
                if tokens is None:
                    continue
                assert tokens.shape[1] == state.lm_gen.lm_model.dep_q + 1
                main_pcm = state.mimi.decode(tokens[:, 1:9])
                _ = state.other_mimi.decode(tokens[:, 1:9])
                main_pcm = main_pcm.cpu()
                opus_writer.append_pcm(main_pcm[0, 0].numpy())
                text_token = tokens[0, 0, 0].item()
                if text_token not in (0, 3):
                    _text = state.text_tokenizer.id_to_piece(text_token)  # type: ignore
                    _text = _text.replace("▁", " ")
                    msg = b"\x02" + bytes(_text, encoding="utf8")
                    await ws.send_bytes(msg)


async def _pp_overlapped_opus_loop(state, ws, opus_reader, opus_writer, is_closed, runtime=None):
    """Pipelined encode / LM / decode loop on separate CUDA streams.

    Per output frame t (steady state):
      1. s_enc: H2D chunk(t), Mimi encode(t), clone the codes (the Mimi graph
         wrapper reuses one output buffer), record ev_enc.
      2. s_lm : wait ev_enc, LMGen.step(t), clone the returned token tensor
         (tiny), record ev_tok.
      3. Flush pending frame t-1 on the host: wait its decode event, append
         pcm, send text.  This host wait overlaps LM(t) on the GPU.
      4. s_dec: wait ev_tok, Mimi decode(t), async D2H of pcm + text token into
         pinned host buffers, record ev_out -> becomes the new pending frame.
    In steady state the LM stream has a new step queued before the previous
    one finishes, while encode(t+1) and decode(t) run on the side streams.
    """
    if runtime is None:
        runtime = _CudaOverlapRuntime(state.device)
    s_lm = runtime.s_lm
    s_enc = runtime.s_enc
    s_dec = runtime.s_dec
    ev_enc = runtime.event()
    ev_tok = runtime.event()
    ev_out_pool = (runtime.event(), runtime.event())
    ev_out_idx = 0
    # Side streams must not touch Mimi streaming state until all work already
    # queued on the default stream has finished.  handle_chat ran the voice
    # prompt LM steps and mimi.reset_streaming() on that stream just before
    # spawning this task; without this handshake s_enc/s_dec could mutate the
    # same streaming tensors while queued default-stream kernels (including the
    # reset writes) are still pending on the GPU.
    ev_init = runtime.event()
    runtime.record(ev_init, s_lm)
    runtime.wait(s_enc, ev_init)
    runtime.wait(s_dec, ev_init)

    frame_size = state.frame_size
    text_tokenizer = state.text_tokenizer
    all_pcm_data = None
    pending = None  # (pcm_cpu_pinned, tok_cpu_pinned, ev_out[, prof_tuple])
    out_stat = {"frames": 0, "mark": 0, "last": None}
    prof_on = os.environ.get("PP_OVERLAP_PROFILE", "0") == "1"
    prof_stat = {"enc": 0.0, "lm": 0.0, "dec": 0.0, "n": 0}

    async def _flush(pend):
        nonlocal ev_out_idx
        if len(pend) == 4:
            pcm_cpu, tok_cpu, ev, prof_ev = pend
        else:
            pcm_cpu, tok_cpu, ev, prof_ev = pend[0], pend[1], pend[2], None
        ev.synchronize()  # waits only for decode + copies on s_dec
        if prof_ev is not None:
            # All events for this frame are complete: ev_out was recorded after
            # decode, which waited for LM, which waited for encode.
            enc_ms = runtime.elapsed_ms(prof_ev[0], prof_ev[1])
            lm_ms = runtime.elapsed_ms(prof_ev[2], prof_ev[3])
            dec_ms = runtime.elapsed_ms(prof_ev[4], prof_ev[5])
            prof_stat["enc"] += enc_ms
            prof_stat["lm"] += lm_ms
            prof_stat["dec"] += dec_ms
            prof_stat["n"] += 1
        opus_writer.append_pcm(pcm_cpu[0, 0].numpy())
        text_token = int(tok_cpu.item())
        if text_token not in (0, 3):
            _text = text_tokenizer.id_to_piece(text_token)
            _text = _text.replace("▁", " ")
            msg = b"\x02" + bytes(_text, encoding="utf8")
            await ws.send_bytes(msg)
        now = time.perf_counter()
        if out_stat["last"] is None:
            out_stat["last"] = now
            out_stat["mark"] = 0
        out_stat["frames"] += 1
        n = out_stat["frames"] - out_stat["mark"]
        if n >= 50:
            elapsed = now - out_stat["last"]
            out_stat["last"] = now
            out_stat["mark"] = out_stat["frames"]
            extra = ""
            if prof_on:
                pn = max(1, prof_stat["n"])
                extra = (
                    f" | gpu enc {prof_stat['enc'] / pn:.1f} lm {prof_stat['lm'] / pn:.1f} "
                    f"dec {prof_stat['dec'] / pn:.1f} ms (n={prof_stat['n']})"
                )
                prof_stat["enc"] = prof_stat["lm"] = prof_stat["dec"] = 0.0
                prof_stat["n"] = 0
            print(
                f"[pp-overlap {time.strftime('%H:%M:%S')}] {n} frames in {elapsed:.2f}s: "
                f"avg wall {elapsed / n * 1000.0:.1f} ms/frame, "
                f"{elapsed / (n * 0.08):.2f}x realtime "
                f"(total outputs {out_stat['frames']}){extra}",
                flush=True,
            )

    try:
        while True:
            if is_closed():
                return
            await asyncio.sleep(0.001)
            pcm = opus_reader.read_pcm()
            if pcm.shape[-1] == 0:
                continue
            if all_pcm_data is None:
                all_pcm_data = pcm
            else:
                all_pcm_data = np.concatenate((all_pcm_data, pcm))
            while all_pcm_data.shape[-1] >= frame_size:
                chunk = all_pcm_data[:frame_size]
                all_pcm_data = all_pcm_data[frame_size:]
                chunk_t = torch.from_numpy(chunk)

                # 1) Mimi encode on s_enc; keep a private copy of the codes:
                #    the graphed encode returns a fixed output buffer that the
                #    next encode(t+1) overwrites while LM(t) may still read it.
                if prof_on:
                    pe0, pe1 = runtime.event(timing=True), runtime.event(timing=True)
                with runtime.stream(s_enc):
                    chunk_gpu = runtime.copy_in(chunk_t)
                    if prof_on:
                        runtime.record(pe0, s_enc)
                    codes = state.mimi.encode(chunk_gpu)
                    codes_keep = runtime.clone(codes)
                    if prof_on:
                        runtime.record(pe1, s_enc)
                    runtime.record(ev_enc, s_enc)

                for c in range(int(codes_keep.shape[-1])):
                    # 2) LM step on the LM (default) stream, queued behind
                    #    the previous step.
                    runtime.wait(s_lm, ev_enc)
                    runtime.record_stream(codes_keep, s_lm)
                    if prof_on:
                        pl0, pl1 = runtime.event(timing=True), runtime.event(timing=True)
                        runtime.record(pl0, s_lm)
                    tokens = state.lm_gen.step(codes_keep[:, :, c : c + 1])
                    if prof_on:
                        runtime.record(pl1, s_lm)
                    tok_keep = None
                    if tokens is not None:
                        assert tokens.shape[1] == state.lm_gen.lm_model.dep_q + 1
                        tok_keep = runtime.clone(tokens)
                        runtime.record_stream(tok_keep, s_dec)
                        runtime.record(ev_tok, s_lm)

                    # 3) Flush frame t-1 while LM(t) runs on the GPU.
                    if pending is not None:
                        prev, pending = pending, None
                        await _flush(prev)

                    # 4) Launch decode(t) on s_dec; it waits for LM(t)'s tokens
                    #    and runs during LM(t+1).
                    if tok_keep is not None:
                        if prof_on:
                            pd0, pd1 = runtime.event(timing=True), runtime.event(timing=True)
                        ev_out = ev_out_pool[ev_out_idx]
                        ev_out_idx ^= 1
                        with runtime.stream(s_dec):
                            runtime.wait(s_dec, ev_tok)
                            if prof_on:
                                runtime.record(pd0, s_dec)
                            main_pcm = state.mimi.decode(tok_keep[:, 1:9])
                            pcm_cpu = runtime.pinned_copy(main_pcm)
                            tok_cpu = runtime.pinned_copy(tok_keep[0, 0, 0])
                            if prof_on:
                                runtime.record(pd1, s_dec)
                            runtime.record(ev_out, s_dec)
                        if prof_on:
                            pending = (pcm_cpu, tok_cpu, ev_out, (pe0, pe1, pl0, pl1, pd0, pd1))
                        else:
                            pending = (pcm_cpu, tok_cpu, ev_out)
    finally:
        # Drain side-stream work before the session lock is released and the
        # next session resets Mimi/LM streaming state in place.
        try:
            runtime.synchronize()
        except Exception:  # noqa: BLE001
            pass


async def pp_opus_loop_entry(state, ws, opus_reader, opus_writer, is_closed):
    """Entry point called by the patched ``moshi/server.py`` opus_loop task."""
    dev_type = getattr(state.device, "type", None) or str(state.device).split(":")[0]
    runtime = None
    if (
        os.environ.get("PP_OVERLAP", "1") == "1"
        and dev_type == "cuda"
        and torch.cuda.is_available()
    ):
        try:
            runtime = _CudaOverlapRuntime(state.device)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[pp-overlap] could not create CUDA streams ({type(exc).__name__}: {exc}); "
                "using sequential loop",
                flush=True,
            )
            runtime = None
    if runtime is None:
        _pp_log_loop_mode("sequential")
        await _pp_sequential_opus_loop(state, ws, opus_reader, opus_writer, is_closed)
        return
    _pp_log_loop_mode("overlapped (encode / LM / decode on separate CUDA streams)")
    await _pp_overlapped_opus_loop(
        state, ws, opus_reader, opus_writer, is_closed, runtime=runtime
    )


def _patch_server_opus_loop(verbose: bool = True) -> bool:
    """Redirect ``moshi/server.py``'s ``opus_loop`` to :func:`pp_opus_loop_entry`.

    Must run before ``moshi.server`` is imported (``pp_start.py`` calls
    ``install_patch`` first).  Idempotent; leaves the file untouched and
    returns False if the expected block is not found.
    """
    try:
        import moshi

        server_path = Path(moshi.__file__).resolve().parent / "server.py"
        src = server_path.read_text(encoding="utf-8")
        if _PP_SERVER_ADAPTER_MARK in src:
            return True
        lines = src.splitlines(keepends=True)
        start = None
        end = None
        indent = ""
        for i, line in enumerate(lines):
            stripped = line.strip()
            if start is None:
                if stripped == "async def opus_loop():":
                    start = i
                    indent = line[: len(line) - len(line.lstrip())]
            elif (
                stripped == "async def send_loop():"
                and line.startswith(indent)
                and not line.startswith(indent + " ")
            ):
                end = i
                break
        if start is None or end is None or end <= start:
            _log("server.py opus_loop block not found; sequential loop left in place")
            return False
        step = indent + "    "
        adapter = [
            f"{indent}async def opus_loop():\n",
            f"{step}# Stream-overlap adapter installed by pp_quant_patch.\n",
            f"{step}from pp_quant_patch import pp_opus_loop_entry as _pp_opus_loop_entry\n",
            f"{step}await _pp_opus_loop_entry(self, ws, opus_reader, opus_writer, lambda: close)\n",
            "\n",
        ]
        new_src = "".join(lines[:start] + adapter + lines[end:])
        compile(new_src, str(server_path), "exec")  # never write broken source
        server_path.write_text(new_src, encoding="utf-8")
        if verbose:
            _log(f"server.py opus_loop patched for stream overlap ({server_path})")
        return True
    except Exception as exc:  # noqa: BLE001
        _log(f"server.py opus_loop patch skipped: {type(exc).__name__}: {exc}")
        return False


def install_patch(default_quantize: str = "4bit", verbose: bool = True):
    """Monkey-patch ``moshi.models.loaders.get_moshi_lm`` in the current process."""
    import moshi.models.loaders as loaders

    _patch_voice_prompt_loader()
    _install_runtime_optimizations(verbose)
    _patch_server_opus_loop(verbose)

    orig_get_moshi_lm = loaders.get_moshi_lm
    if getattr(orig_get_moshi_lm, "_pp_t4_patch", False):
        return

    def get_moshi_lm(
        filename,
        copy_missing_weights: bool = True,
        device="cpu",
        dtype=torch.bfloat16,
        delays=None,
        quantize=None,
    ):
        q = quantize or default_quantize
        if filename is not None and q:
            return get_moshi_lm_streaming(
                loaders,
                filename,
                copy_missing_weights=copy_missing_weights,
                device=device,
                dtype=dtype,
                delays=delays,
                quantize=q,
            )
        return orig_get_moshi_lm(
            filename,
            copy_missing_weights=copy_missing_weights,
            device=device,
            dtype=dtype,
            delays=delays,
            quantize=quantize,
        )

    get_moshi_lm._pp_t4_patch = True
    loaders.get_moshi_lm = get_moshi_lm
    if verbose:
        _log(f"installed streaming {default_quantize} loader patch (fp16, low-RAM)")
