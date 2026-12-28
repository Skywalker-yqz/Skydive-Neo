"""Exercise every supported Qwen4 TP layout using tensor shapes only. No CUDA, audio or network."""

import itertools
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "oss/engine"))
import qwen4_model as m
import tp_qwen4_mtp_engine as tp
from skydive_paths import QWEN4_MODEL_DIR_DEFAULT

base = QWEN4_MODEL_DIR_DEFAULT
meta = torch.device("meta")
shapes = {}
wm = {}
used = set()


def read_shapes():
    global wm
    wm = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    for sh in sorted(set(wm.values())):
        with safe_open(str(base / sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                assert wm[k] == sh and k not in shapes, k
                s = f.get_slice(k)
                shapes[k] = (
                    s.get_shape(),
                    getattr(
                        torch,
                        {
                            "BF16": "bfloat16",
                            "F16": "float16",
                            "F32": "float32",
                            "I64": "int64",
                            "I32": "int32",
                        }[s.get_dtype()],
                    ),
                )
    assert len(shapes) == len(wm) == 1466


class Slice:
    def __init__(self, key):
        self.t = torch.empty(shapes[key][0], device=meta, dtype=shapes[key][1])

    def get_shape(self):
        return self.t.shape

    def __getitem__(self, i):
        return self.t[i]


class MockOpen:
    def __init__(self, f, **kw):
        self.fn = Path(f).name

    def get_slice(self, key):
        assert wm[key] == self.fn
        used.add(key)
        return Slice(key)

    def get_tensor(self, key):
        return self.get_slice(key).t

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@torch.no_grad()
def test(size, rank, mode):
    e = object.__new__(tp.TPShardedQwen4MTPEngine)
    e.device = meta
    e.tp_rank = rank
    e.tp_size = size
    e.tp_group = None
    e.ext_tp = None
    e.qwen4_dir = base
    e.cfg = tp.Qwen4TextSpec.from_model_dir(base)
    cfg = e.cfg
    e.num_layers = cfg.num_layers
    e.dL = cfg.hidden_size
    e.n_q_local = cfg.num_attention_heads // size
    e.n_kv_local = max(1, cfg.num_key_value_heads // size)
    e.kv_start = rank * cfg.num_key_value_heads // size
    e.inter_local = cfg.moe_intermediate_size // size
    e.gdn_k_local = cfg.linear_num_key_heads // size
    e.gdn_v_local = cfg.linear_num_value_heads // size
    e.l_layer_to_st = {ly: i for i, ly in enumerate(m.QWEN4_COUPLED_16_LAYERS)}
    e.moe_quant = mode
    e.use_draft_head_int8 = mode != "bf16"
    e._load_sharded_qwen4_weights()
    head = tp.TPQwen4NativeMTPHead(
        base,
        cfg=cfg,
        tp_rank=rank,
        tp_size=size,
        tp_group=None,
        device=meta,
        p2p=None,
        ext_tp=None,
        moe_scratch=[None] * 5,
        moe_quant=mode,
    )
    assert len(e.layers) == 40 and e.n_fa == 10 and e.n_gdn == 30
    assert e.lm_head_local.shape == (cfg.vocab_size // size, 2048)
    assert head.qkv_w.shape[-1] == 2048
    return e, head


def main():
    import argparse

    global base
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qwen4-dir", type=Path, default=base)
    ns = ap.parse_args()
    if not __debug__:
        ap.error("Run without python -O so that assertions remain enabled.")
    base = ns.qwen4_dir
    read_shapes()
    print("Qwen4 tensor headers", len(shapes))
    unused = {
        "mtp.layers.0.self_attn.indexer." + k + ".weight"
        for k in ("index_qk_proj", "k_layernorm", "q_layernorm")
    }
    with patch.object(tp, "safe_open", MockOpen), patch.object(m, "safe_open", MockOpen):
        for size, mode in itertools.product([2, 4, 8], ["hybrid", "bf16", "int4", "int8"]):
            if size == 8 and mode in ("hybrid", "int8"):
                # The launcher rejects K=64 for 128-column groups before GPU initialization.
                continue
            used.clear()
            for rank in range(size):
                test(size, rank, mode)
            assert {x for x in set(wm) - used if not x.startswith("model.visual.")} == unused
            print(f"TP{size} {mode} | all ranks | {len(used)} tensors", flush=True)
        used.clear()
        for rank in range(8):
            with (
                patch.object(torch.distributed, "get_world_size", return_value=8),
                patch.object(torch.distributed, "get_rank", return_value=rank),
            ):
                q = m.FrozenQwen4Backbone(base, device=meta, shard_group=object())
                assert len(q.layers) == 40
        assert len(used) == 1102
        print("Training backbone | 8 shards | 40 layers | 1,102 tensors")


if __name__ == "__main__":
    main()
