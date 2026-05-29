#!/usr/bin/env python3
"""Reshard the single-shard CRCD webdataset on flare into a polaris-style
train/val split with multiple shards each, so VideoSAUR's
_check_workers_and_shards (num_workers <= num_shards/num_nodes) passes at
12-rank Aurora topologies.

Input: one tarball with 207 (label,video) pairs, no train/val split:
   /lus/flare/projects/AuroraGPT/ngetty/data/webdataset/CRCD/CRCD-000000.tar
Output (mirrors polaris_ref/cjepa/dataset/crcd/reshard.sh layout):
   <OUT_ROOT>/train/CRCD/CRCD-{000000..NNNNNN}.tar      (28 shards default)
   <OUT_ROOT>/val/CRCD/CRCD-{000000..MMMMMM}.tar        (41 shards default)
   <OUT_ROOT>/{train,val}/CRCD/metadata.json

Split: 166 train / 41 val (same ratio as polaris CRCD CSVs), deterministic
shuffle seeded by --seed. Re-runnable: overwrites in place.

Stdlib only — no webdataset / pip install required.
"""
import argparse
import io
import json
import os
import random
import tarfile
from pathlib import Path


DEFAULT_SRC = "/lus/flare/projects/AuroraGPT/ngetty/data/webdataset/CRCD/CRCD-000000.tar"
DEFAULT_OUT = "/lus/flare/projects/AuroraGPT/ngetty/data/webdataset/CRCD_split"
DEFAULT_TRAIN = 166
DEFAULT_VAL = 41
DEFAULT_TRAIN_SHARDS = 28  # matches polaris reshard.sh
DEFAULT_VAL_SHARDS = 41    # 1 sample/shard val so any 1-node topology has shards>=ranks
DEFAULT_SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=DEFAULT_SRC,
                   help="Source single-shard CRCD tarball.")
    p.add_argument("--out", default=DEFAULT_OUT,
                   help="Output root; train/CRCD/*.tar + val/CRCD/*.tar written here.")
    p.add_argument("--train-count", type=int, default=DEFAULT_TRAIN)
    p.add_argument("--val-count", type=int, default=DEFAULT_VAL)
    p.add_argument("--train-shards", type=int, default=DEFAULT_TRAIN_SHARDS)
    p.add_argument("--val-shards", type=int, default=DEFAULT_VAL_SHARDS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--shard-prefix", default="CRCD")
    return p.parse_args()


def read_all_samples(src_path):
    """Return {key: {ext: bytes}} from the source tarball, preserving entry order."""
    samples = {}
    order = []
    with tarfile.open(src_path, "r") as tin:
        for member in tin:
            if not member.isfile():
                continue
            # Webdataset convention: <key>.<ext...>
            name = member.name
            dot = name.find(".")
            if dot <= 0:
                continue
            key, ext = name[:dot], name[dot + 1:]
            buf = tin.extractfile(member).read()
            if key not in samples:
                samples[key] = {}
                order.append(key)
            samples[key][ext] = buf
    return samples, order


def write_shards(samples, keys, out_dir, n_shards, shard_prefix):
    """Round-robin distribute keys across n_shards tar files in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any existing CRCD-*.tar so partial state doesn't linger.
    for old in out_dir.glob(f"{shard_prefix}-*.tar"):
        old.unlink()

    # Even-as-possible chunking, preserving (label, video) sample pairs intact.
    per_shard = [keys[i::n_shards] for i in range(n_shards)]
    for shard_idx, shard_keys in enumerate(per_shard):
        if not shard_keys:
            # Empty shard would be useless and may confuse readers — skip silently
            # if we asked for more shards than samples.
            continue
        shard_path = out_dir / f"{shard_prefix}-{shard_idx:06d}.tar"
        with tarfile.open(shard_path, "w") as tout:
            for key in shard_keys:
                for ext, buf in samples[key].items():
                    info = tarfile.TarInfo(name=f"{key}.{ext}")
                    info.size = len(buf)
                    info.mode = 0o444
                    tout.addfile(info, io.BytesIO(buf))

    # webdataset-style metadata.json (matches polaris layout).
    meta = {
        "name": shard_prefix,
        "sample_count": len(keys),
        "shard_count": sum(1 for s in per_shard if s),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    args = parse_args()
    src = Path(args.src)
    out = Path(args.out)
    if not src.is_file():
        raise SystemExit(f"src not found: {src}")

    print(f"[reshard] reading {src}", flush=True)
    samples, order = read_all_samples(src)
    total = len(order)
    print(f"[reshard] {total} samples found", flush=True)

    want = args.train_count + args.val_count
    if want != total:
        print(f"[reshard] WARN: train+val={want} != total={total}; using total split")
        args.train_count = int(total * args.train_count / want)
        args.val_count = total - args.train_count

    # Deterministic split.
    rng = random.Random(args.seed)
    shuffled = list(order)
    rng.shuffle(shuffled)
    train_keys = sorted(shuffled[: args.train_count])
    val_keys = sorted(shuffled[args.train_count : args.train_count + args.val_count])
    print(f"[reshard] split: train={len(train_keys)} val={len(val_keys)} seed={args.seed}", flush=True)

    train_dir = out / "train" / args.shard_prefix
    val_dir = out / "val" / args.shard_prefix

    print(f"[reshard] writing train shards -> {train_dir} ({args.train_shards} shards)", flush=True)
    train_meta = write_shards(samples, train_keys, train_dir, args.train_shards, args.shard_prefix)
    print(f"[reshard] train metadata: {json.dumps(train_meta)}", flush=True)

    print(f"[reshard] writing val shards   -> {val_dir} ({args.val_shards} shards)", flush=True)
    val_meta = write_shards(samples, val_keys, val_dir, args.val_shards, args.shard_prefix)
    print(f"[reshard] val metadata:   {json.dumps(val_meta)}", flush=True)

    print("[reshard] done", flush=True)
    print()
    print("Update the videosaur yaml dataset.{train_shards,val_shards} to:")
    print(f'  train_shards: "{train_dir}/{args.shard_prefix}-{{000000..{train_meta["shard_count"]-1:06d}}}.tar"')
    print(f'  val_shards:   "{val_dir}/{args.shard_prefix}-{{000000..{val_meta["shard_count"]-1:06d}}}.tar"')


if __name__ == "__main__":
    main()
