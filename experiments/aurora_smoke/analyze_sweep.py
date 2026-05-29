#!/usr/bin/env python3
"""Aggregate sec/step from a videosaur variant sweep.

Looks for runs/vs_*/ directories, reads metrics + settings, prints a table
sorted by sec/step ascending.
"""
import csv
import sys
import yaml
from pathlib import Path


def analyze_run(run_dir):
    csvp = run_dir / "metrics" / "version_0" / "metrics.csv"
    settings = run_dir / "settings.yaml"
    if not csvp.is_file():
        return None
    rows = []
    with open(csvp) as f:
        for r in csv.DictReader(f):
            try:
                step = int(r["step"]) if r["step"] else None
                tl = float(r["train/loss"]) if r["train/loss"] else None
                rows.append((step, tl))
            except (KeyError, ValueError):
                continue
    train_rows = [(s, l) for s, l in rows if s is not None and l is not None]
    if len(train_rows) < 2:
        return None
    first_step, first_loss = train_rows[0]
    last_step, last_loss = train_rows[-1]

    if settings.is_file():
        start = settings.stat().st_mtime
    else:
        start = csvp.stat().st_ctime
    elapsed = csvp.stat().st_mtime - start

    raw = elapsed / max(1, last_step)

    warmup_skip = min(2, len(train_rows) - 2)
    steady_steps = last_step - train_rows[warmup_skip][0]
    total_logged_steps = last_step - first_step
    steady_sec = None
    if total_logged_steps > 0 and steady_steps > 0:
        steady_wall = elapsed * (steady_steps / total_logged_steps)
        steady_sec = steady_wall / steady_steps

    cfg = yaml.safe_load(settings.read_text()) if settings.is_file() else {}
    trainer = cfg.get("trainer", {}) or {}
    return {
        "variant": run_dir.name,
        "precision": trainer.get("precision", "fp32"),
        "strategy": trainer.get("strategy", "?"),
        "max_steps": trainer.get("max_steps", "?"),
        "last_step": last_step,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "wall_s": elapsed,
        "raw_sec_per_step": raw,
        "steady_sec_per_step": steady_sec,
    }


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/lus/flare/projects/ModCon/ngetty/cjepa/runs")
    runs = sorted(root.glob("vs_*"))
    rows = []
    for r in runs:
        info = analyze_run(r)
        if info is not None:
            rows.append(info)

    if not rows:
        print("no analyzable variant runs found")
        return

    rows.sort(key=lambda x: (x["steady_sec_per_step"] is None, x["steady_sec_per_step"] or 1e9))

    fmt = "{:<45} {:<11} {:<14} {:>6}/{:>3} {:>7} {:>10} {:>14}"
    print(fmt.format("variant", "precision", "strategy", "step", "max", "wall", "raw_s/step", "steady_s/step"))
    print("-" * 130)
    for r in rows:
        sval = f"{r['steady_sec_per_step']:.2f}" if r["steady_sec_per_step"] is not None else "n/a"
        print(fmt.format(
            r["variant"][:45],
            str(r["precision"])[:11],
            str(r["strategy"])[:14],
            r["last_step"],
            str(r["max_steps"]),
            f"{r['wall_s']:.0f}s",
            f"{r['raw_sec_per_step']:.2f}",
            sval,
        ))


if __name__ == "__main__":
    main()
