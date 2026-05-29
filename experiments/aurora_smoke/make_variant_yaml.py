#!/usr/bin/env python3
"""Materialize a variant yaml from the smoke base by patching trainer keys.

Usage: make_variant_yaml.py <variant_name> <base_yaml> <out_path> KEY=VAL [...]

Each KEY=VAL applies to trainer.<KEY> (or deletes if VAL == "__DELETE__").
"""
import json
import sys
import yaml
from pathlib import Path


def parse_val(v):
    if v == "__DELETE__":
        return v
    # JSON-parse so booleans and ints come through correctly.
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: make_variant_yaml.py <variant> <base> <out> KEY=VAL [...]")
    _, variant, base, out, *overrides = sys.argv
    cfg = yaml.safe_load(Path(base).read_text())
    trainer = cfg.setdefault("trainer", {})
    for kv in overrides:
        k, _, v = kv.partition("=")
        val = parse_val(v)
        if val == "__DELETE__":
            trainer.pop(k, None)
        else:
            trainer[k] = val
    cfg.setdefault("experiment_name", f"variant_{variant}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(out)


if __name__ == "__main__":
    main()
