#!/usr/bin/env python3
"""Check local Skydive-Neo model files and interfaces. Uses only the Python standard library."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    "oss": "7a9a9f431050df9369d31d736ede65614508f6f449da7589b12c9aa53cf938d2",
    "internal": "60661abeabe2a13b214117b640d53bd378c5ac43af197fd84e774198873a8a59",
    "desktop": "cf5ce8b08ba0365489c11cb3cca234aaa7882d884b98031c879c3cca21af72d5",
}
DEFAULT = HERE if (HERE / "oss" / "manifest.json").is_file() else HERE.parent / "Model"
COUPLED = [1, 3, 5, 7, 11, 13, 15, 19, 21, 23, 27, 29, 31, 35, 37, 39]
WIDTH = dict(BF16=2, F32=4, F16=2, U8=1, I8=1, I64=8)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def header(path):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        require(0 < size < 32 * 1024**2, f"Invalid header in {path}")
        raw = f.read(size)
    specs = json.loads(raw)
    metadata = specs.pop("__metadata__", {})
    end = 0
    for name, spec in sorted(specs.items(), key=lambda row: row[1]["data_offsets"]):
        lo, hi = spec["data_offsets"]
        shapes = spec["shape"]
        require(all(type(n) is int and n >= 0 for n in shapes), f"Invalid shape for {name}")
        require(
            lo == end and hi - lo == WIDTH[spec["dtype"]] * math.prod(shapes),
            f"Bad offsets for {name} in {path}",
        )
        end = hi
    require(end + size + 8 == path.stat().st_size, f"Wrong payload length in {path}")
    return specs, metadata, hashlib.sha256(raw).hexdigest()


def stations(bridge, names):
    for module in names:
        ids = {int(k.split(".")[1]) for k in bridge if k.startswith(module + ".")}
        require(ids == set(range(16)), f"Invalid station set in {module}")


def shape(bridge, key, expected):
    require(bridge[key]["shape"] == expected, f"Incompatible shape for {key}")


def check_index(folder, files, prefix, count):
    actual = {}
    for name, h in files.items():
        if name.startswith(prefix) and not name.startswith("vlm/layer_"):
            for tensor in h:
                require(tensor not in actual, f"Duplicate tensor {tensor}")
                actual[tensor] = Path(name).name
    index = json.loads((folder / prefix / "model.safetensors.index.json").read_text(encoding="utf-8"))
    require(len(actual) == count and index["weight_map"] == actual, f"Invalid index for {prefix}")
    return actual


def check_oss(base, headers, meta):
    bridge_name = "Skydive-Neo-OSS.safetensors"
    bridge = headers[bridge_name]
    manifest = json.loads(meta[bridge_name]["spec_json"])
    require(meta[bridge_name]["qwen4_native_protocol"] == "1", "Expected native Qwen4 chat protocol")
    require(
        manifest["l_coupled_layers"] == COUPLED and manifest["a_station_map"] == list(range(16)),
        "Wrong station placement",
    )
    require(
        manifest["scheme"] == "long_ema" and manifest["thinker_num_layers"] == 24,
        "Expected the long EMA bridge and 24 Thinker layers",
    )
    require(len(bridge) == 549, "Wrong OSS bridge tensor count")
    stations(bridge, ("link_A_L", "xkv_adapters"))
    shape(bridge, "neutral_emb_L", [2048])
    for link in ("link_A_L_embed", "link_A_L_ple"):
        shape(bridge, link + ".a.weight", [256, 2304])
        shape(bridge, link + ".b.weight", [2048, 256])
    for i in range(16):
        shape(bridge, f"xkv_adapters.{i}.ema_logit", [512])
        shape(bridge, f"link_A_L.{i}.s2b_moe_pre.a.weight", [384, 2304])
        shape(bridge, f"link_A_L.{i}.s2b_moe_pre.b.weight", [2048, 384])
    require(len(headers["hearing/streaming-aut.safetensors"]) == 525, "Invalid streaming encoder")
    thinker = check_index(base, headers, "hearing/thinker/", 9433)
    emb = "thinker.model.embed_tokens.weight"
    shape(headers["hearing/thinker/" + thinker[emb]], emb, [152064, 2048])
    require(
        {int(k.split(".")[3]) for k in thinker if k != emb and k.startswith("thinker.model.layers.")}
        == set(range(24)),
        "Wrong Thinker depth",
    )
    q = check_index(base, headers, "qwen4/", 1466)
    require(sum(k.startswith("model.visual.") for k in q) == 333, "Incomplete vision weights")
    require(sum(k.startswith("mtp.") for k in q) == 31, "Incomplete native MTP weights")
    shape(headers["qwen4/" + q["lm_head.weight"]], "lm_head.weight", [248320, 2048])
    config = json.loads((base / "qwen4/config.json").read_text(encoding="utf-8"))
    require(
        config["model_type"] == "qwen4_moe" and config["text_config"]["num_hidden_layers"] == 40,
        "Wrong language backbone",
    )


def check_internal(base, headers):
    bridge = headers["Skydive-Neo-Internal.safetensors"]
    require(len(bridge) == 455, "Wrong Internal bridge tensor count")
    stations(bridge, ("link_R_A", "tower_A", "link_A_L"))
    shape(bridge, "neutral_emb_L", [5120])
    shape(bridge, "link_A_L_embed.a.weight", [192, 2304])
    shape(bridge, "link_A_L_embed.b.weight", [5120, 192])
    check_index(base, headers, "vlm/", 351)
    require(len(headers["vlm/vision.safetensors"]) == 333, "Missing Internal vision weights")
    native = headers["vlm/embed_norm_head.safetensors"]
    draft = headers["Skydive-Neo-Internal-MTP.safetensors"]
    require(
        len(draft) == 15 and set(draft) == {k for k in native if k.startswith("mtp.")},
        "Incompatible MTP head",
    )
    for name in draft:
        for field in ("dtype", "shape"):
            require(native[name][field] == draft[name][field], f"Incompatible MTP tensor {name}")
    for i in range(64):
        require(
            any(k.endswith(".c8") for k in headers[f"vlm/layer_{i:02d}.safetensors"]),
            f"Missing Q8 layer {i}",
        )


def component(root, name, quick):
    base = root / name
    path = base / "manifest.json"
    require(
        sha(path) == PINS[name], f"Unrecognized manifest {path}. Use a matching code and model release."
    )
    specs = json.loads(path.read_text(encoding="utf-8"))["files"]
    headers, meta = {}, {}
    for rel, spec in specs.items():
        p = base / rel
        require(p.is_file(), f"Missing file {p}")
        require(p.stat().st_size == spec["bytes"], f"Wrong length for {p}. Check for an LFS pointer.")
        if p.suffix == ".safetensors":
            headers[rel], meta[rel], digest = header(p)
            require(digest == spec["header_sha256"], f"Changed header {p}")
        if not quick or p.suffix != ".safetensors":
            require(sha(p) == spec["sha256"], f"SHA-256 mismatch for {p}")
    if name == "oss":
        check_oss(base, headers, meta)
    elif name == "internal":
        check_internal(base, headers)
    count = sum(item["bytes"] for item in specs.values())
    print(f"{name} | {len(specs)} files | {count:,} bytes | verified", flush=True)
    if name == "internal":
        print(
            "Partial release. The private audio bundle is excluded and required for Internal inference."
        )
    return {path, *(base / rel for rel in specs)}


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SKYDIVE_MODEL") or DEFAULT))
    p.add_argument(
        "--arch",
        choices=("auto", "oss", "internal", "desktop", "all"),
        default="auto",
        help="auto checks all components present, all requires both architectures plus desktop",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Skip payload hashes for Safetensors only. Still check their sizes, headers and indices.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Require a clean release tree, including its documents and locks. Use on an extracted ZIP.",
    )
    a = p.parse_args()
    root = a.model_dir.expanduser().absolute()
    names = [a.arch]
    if a.arch == "all" or a.arch == "auto":
        names = ["oss", "desktop"]
        if a.arch == "all" or (root / "internal").exists():
            names.append("internal")
    if a.strict and a.arch not in ("auto", "all"):
        p.error("Use --arch auto or --arch all for strict checks")
    if a.quick:
        print("Quick check. Safetensors payload hashes are skipped.")
    files = set()
    for name in names:
        files.update(component(root, name, a.quick))
    if a.strict:
        hashes = root / "SHA256SUMS"
        extra = {hashes}
        expected = set()
        for line in hashes.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            require(
                Path(rel).as_posix() == rel
                and not Path(rel).is_absolute()
                and ".." not in Path(rel).parts,
                "Unsafe path",
            )
            path = root / rel
            require(path not in expected, f"Duplicate file {rel}")
            expected.add(path)
            if path not in files:
                require(
                    path.suffix.lower() in {".py", ".md", ".json"}
                    or path.name in {"LICENSE", "LICENSE-APACHE", ".gitattributes", ".gitignore"},
                    f"Unexpected file {rel}",
                )
                require(sha(path) == digest, f"Document or tool changed at {rel}")
            elif path.name == "manifest.json":
                require(digest == PINS[path.parent.name], f"Incorrect pin for {rel}")
            else:
                component_id = rel.split("/", 1)[0]
                entry = json.loads((root / component_id / "manifest.json").read_text(encoding="utf-8"))[
                    "files"
                ]
                require(
                    digest == entry[rel.split("/", 1)[1]]["sha256"], f"Incorrect checksum label {rel}"
                )
        require(files <= expected, "A pinned asset is missing in SHA256SUMS")
        actual = set()
        for path in root.rglob("*"):
            require(not path.is_symlink(), f"Unexpected link {path}")
            if not path.is_dir():
                actual.add(path)
        require(
            actual == expected | extra,
            f"File set differs from SHA256SUMS by {len(actual ^ (expected | extra))} file(s)",
        )
        print("Clean extracted tree and matching checksums.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, KeyError, TypeError) as error:
        sys.exit(f"Verification failed. {error}")
