#!/usr/bin/env python3
"""Same as make_variant_yaml.py but allows top-level path-dotted overrides.

Usage: make_variant_yaml_full.py <variant> <base> <out> KEY.PATH=VAL [...]

KEY.PATH supports nested keys, e.g.
  trainer.precision=bf16-mixed
  globals.BATCH_SIZE_PER_GPU=64
  dataset.num_workers=4
"""
import json
import sys
import yaml
from pathlib import Path


def parse_val(v):
    if v == "__DELETE__":
        return v
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def set_path(d, dotted, val):
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    if val == "__DELETE__":
        cur.pop(parts[-1], None)
    else:
        cur[parts[-1]] = val


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: make_variant_yaml_full.py <variant> <base> <out> KEY.PATH=VAL [...]")
    _, variant, base, out, *overrides = sys.argv
    cfg = yaml.safe_load(Path(base).read_text())
    for kv in overrides:
        k, _, v = kv.partition("=")
        set_path(cfg, k, parse_val(v))
    cfg.setdefault("experiment_name", f"variant_{variant}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(out)


if __name__ == "__main__":
    main()
