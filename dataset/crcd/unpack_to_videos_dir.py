#!/usr/bin/env python3
"""Unpack the resharded CRCD webdataset into the loose-mp4 layout expected by
src/third_party/slotformer/base_slots/extract_videosaur.py:

    <data_root>/<dataset>_train/videos/*.mp4
    <data_root>/<dataset>_val/videos/*.mp4

The extractor globs that directory; we lift the .video.mp4 entries out of each
tar shard and write them with their wds keys as filenames (preserving the train/
val split that reshard_aurora.py produced).

Stdlib only. Re-runnable: overwrites any existing .mp4 with the same name.
"""
import argparse
import os
import tarfile
from pathlib import Path


DEFAULT_SRC_ROOT = "/lus/flare/projects/AuroraGPT/ngetty/data/webdataset/CRCD_split"
DEFAULT_OUT_ROOT = "/lus/flare/projects/AuroraGPT/ngetty/data/crcd_videos"
DEFAULT_DATASET = "crcd"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=DEFAULT_SRC_ROOT,
                   help="Root containing train/CRCD/*.tar and val/CRCD/*.tar.")
    p.add_argument("--out", default=DEFAULT_OUT_ROOT,
                   help="Out root. Writes <out>/<dataset>_{train,val}/videos/*.mp4.")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--shard-name", default="CRCD",
                   help="Shard subdir inside each split (CRCD by default).")
    return p.parse_args()


def unpack_split(src_dir, out_dir, split_name):
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    bytes_out = 0
    for shard in sorted(src_dir.glob("*.tar")):
        with tarfile.open(shard, "r") as t:
            for member in t:
                if not member.isfile() or not member.name.endswith(".video.mp4"):
                    continue
                key = member.name.split(".")[0]
                out_path = out_dir / f"{key}.mp4"
                buf = t.extractfile(member).read()
                out_path.write_bytes(buf)
                n += 1
                bytes_out += len(buf)
    print(f"[unpack] {split_name}: {n} mp4 -> {out_dir} ({bytes_out/1e6:.1f}MB)", flush=True)
    return n


def main():
    args = parse_args()
    src = Path(args.src)
    out = Path(args.out)

    train_src = src / "train" / args.shard_name
    val_src = src / "val" / args.shard_name
    if not train_src.is_dir() or not val_src.is_dir():
        raise SystemExit(f"src layout missing: {train_src} or {val_src}")

    train_out = out / f"{args.dataset}_train" / "videos"
    val_out = out / f"{args.dataset}_val" / "videos"

    print(f"[unpack] src={src} out={out} dataset={args.dataset}", flush=True)
    n_train = unpack_split(train_src, train_out, "train")
    n_val = unpack_split(val_src, val_out, "val")
    print(f"[unpack] done. {n_train} train + {n_val} val mp4 written.", flush=True)
    print()
    print("Run the extractor with:")
    print(f'  --data_root {out}')
    print(f'  --dataset {args.dataset}')


if __name__ == "__main__":
    main()
