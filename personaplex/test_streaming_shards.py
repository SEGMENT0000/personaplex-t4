"""Offline smoke test for pp_quant_patch._stream_checkpoint_to_shards (CPU, tiny tensors)."""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC = Path(__file__).resolve().parent / "pp_quant_patch.py"
spec = importlib.util.spec_from_file_location("pp_quant_patch", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

g = torch.Generator().manual_seed(0)

# What the real checkpoint contains.
src = {
    "transformer.layers.0.linear1.weight": torch.randn(8, 4, generator=g),
    "transformer.layers.0.self_attn.out_proj.weight": torch.randn(4, 4, generator=g),
    "transformer.layers.0.self_attn.in_proj_weight": torch.randn(12, 4, generator=g),
    "emb.0.weight": torch.randn(10, 4, generator=g),
    "linears.0.weight": torch.randn(5, 4, generator=g),
    "gating.0.weight": torch.randn(8, 4, generator=g),
    "depformer_in.0.weight": torch.randn(4, 4, generator=g),
    "depformer_emb.0.weight": torch.randn(10, 4, generator=g),
    "depformer_text_emb.weight": torch.randn(10, 4, generator=g),
    # 8-codebook layout, model expects 16 -> must be duplicated along dim 0
    "depformer.layers.0.self_attn.in_proj_weight": torch.randn(8, 4, generator=g),
    "depformer.layers.0.linear1.weight": torch.randn(8, 4, generator=g),
    # Unexpected extra key in checkpoint (fork relies on strict=False)
    "unexpected.extra.weight": torch.randn(2, 2, generator=g),
}
# What model.state_dict() expects (meta shapes).
model_sd = {
    "transformer.layers.0.linear1.weight": torch.empty(8, 4),
    "transformer.layers.0.self_attn.out_proj.weight": torch.empty(4, 4),
    "transformer.layers.0.self_attn.in_proj_weight": torch.empty(12, 4),
    "emb.0.weight": torch.empty(10, 4),
    "linears.0.weight": torch.empty(5, 4),
    "gating.0.weight": torch.empty(8, 4),
    # keys 0..7 present in checkpoint, 8..15 missing -> copy from 0..7
    "gating.8.weight": torch.empty(8, 4),
    "depformer_in.8.weight": torch.empty(4, 4),
    "depformer_emb.8.weight": torch.empty(10, 4),
    "depformer_text_emb.weight": torch.empty(10, 4),
    "depformer.layers.0.self_attn.in_proj_weight": torch.empty(16, 4),
    "depformer.layers.0.linear1.weight": torch.empty(8, 4),
}

work = Path(tempfile.mkdtemp(prefix="pp_test_"))
try:
    src_path = work / "model.safetensors"
    save_file(src, src_path)
    out_dir = work / "out"
    out_dir.mkdir()
    main_dir, dep_shards = mod._stream_checkpoint_to_shards(str(src_path), model_sd, True, str(out_dir))

    index = json.loads((Path(main_dir) / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    print("main dir files:", sorted(os.listdir(main_dir)))
    print("main weight_map:", sorted(wm))
    print("dep shards:", [Path(p).name for p in dep_shards])

    main = {}
    for f in set(wm.values()):
        main.update(load_file(os.path.join(main_dir, f)))
    dep = {}
    for p in dep_shards:
        dep.update(load_file(p))

    # 1) no depformer keys in main, all non-depformer keys present (incl. fill + extra)
    assert not [k for k in main if "depformer" in k], "depformer key leaked into main shards"
    for k in model_sd:
        if "depformer" not in k:
            assert k in main, f"missing main key {k}"
    assert "unexpected.extra.weight" in main

    # 2) all depformer keys present, nothing main leaked
    for k in model_sd:
        if "depformer" in k:
            assert k in dep, f"missing dep key {k}"
    assert not [k for k in dep if "depformer" not in k], "main key leaked into dep shards"

    # 3) fill keys copied from codebook 0
    assert torch.equal(main["gating.8.weight"], src["gating.0.weight"])
    assert torch.equal(dep["depformer_in.8.weight"], src["depformer_in.0.weight"])
    assert torch.equal(dep["depformer_emb.8.weight"], src["depformer_emb.0.weight"])

    # 4) self_attn expansion is [t; t] along dim 0
    exp = torch.cat([src["depformer.layers.0.self_attn.in_proj_weight"]] * 2, dim=0)
    assert torch.equal(dep["depformer.layers.0.self_attn.in_proj_weight"], exp)

    # 5) untouched tensors round-trip exactly (dtype included)
    for k in src:
        if k.startswith("depformer"):
            if "self_attn" in k:
                continue
            assert torch.equal(dep[k], src[k]) and dep[k].dtype == src[k].dtype, k
        else:
            assert torch.equal(main[k], src[k]) and main[k].dtype == src[k].dtype, k

    # 6) model.load_state_dict(..., assign=True, strict=False) works on a real nn.Module
    #    for depformer-style keys against meta parameters.
    class FakeDep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.depformer_in = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4, bias=False) for _ in range(9)]
            )
            self.depformer_emb = torch.nn.ModuleList(
                [torch.nn.Embedding(10, 4) for _ in range(9)]
            )
            self.depformer_text_emb = torch.nn.Embedding(10, 4)
            self.depformer = torch.nn.Module()
            self.depformer.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.depformer.layers[0].self_attn = torch.nn.Module()
            self.depformer.layers[0].self_attn.in_proj_weight = torch.nn.Parameter(torch.empty(16, 4))
            self.depformer.layers[0].linear1 = torch.nn.Linear(4, 8, bias=False)
    # Rebuild the fake under the real meta-device init to mimic the loader.
    from accelerate import init_empty_weights
    with init_empty_weights():
        fake = FakeDep()
        # resize index 8 expectations to match our toy (embedding 10x4 etc.)
    # only load the keys our fake shares: load with strict=False
    res = fake.load_state_dict(dep, assign=True, strict=False)
    missing_expected = set(fake.state_dict()) - set(dep)
    assert set(res.missing_keys) == missing_expected, (res.missing_keys, missing_expected)
    assert not res.unexpected_keys, res.unexpected_keys
    loaded = fake.state_dict()
    assert not [k for k in dep if loaded[k].device.type == "meta"], "loaded param left on meta"
    assert not [n for n, b in fake.named_buffers() if b.device.type == "meta"], "meta buffers left"
    assert fake.depformer_in[8].weight.dtype == torch.float32

    print("ALL STREAMING-LOADER CHECKS PASSED")
finally:
    shutil.rmtree(work, ignore_errors=True)
