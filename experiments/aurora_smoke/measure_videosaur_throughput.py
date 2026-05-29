#!/usr/bin/env python3
"""Report videosaur step time from a metrics.csv + the file's mtime.

Used to compare optim variants. Drops the first warmup step.

Usage: python measure_videosaur_throughput.py <run_dir>
"""
import csv
import os
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: measure_videosaur_throughput.py <run_dir>")
    run = Path(sys.argv[1])
    csvp = run / "metrics" / "version_0" / "metrics.csv"
    settings = run / "settings.yaml"
    if not csvp.is_file():
        sys.exit(f"no metrics csv at {csvp}")

    # Read all rows.
    rows = []
    with open(csvp) as f:
        for r in csv.DictReader(f):
            try:
                step = int(r["step"]) if r["step"] else None
                tl = float(r["train/loss"]) if r["train/loss"] else None
                rows.append((step, tl, r.get("val/loss") or ""))
            except (KeyError, ValueError):
                continue

    # Steps that have a train/loss value.
    train_rows = [(s, l) for s, l, _ in rows if s is not None and l is not None]
    val_rows = [(s, v) for s, _, v in rows if s is not None and v]

    if not train_rows:
        print("no train rows yet")
        return

    last_step = train_rows[-1][0]
    first_step = train_rows[0][0]

    # mtime delta: settings.yaml is written at startup, metrics.csv keeps growing.
    if settings.is_file():
        start = settings.stat().st_mtime
    else:
        start = csvp.stat().st_ctime
    now_mtime = csvp.stat().st_mtime
    elapsed = now_mtime - start

    # Assume PL records train/loss every log_every_n_steps; deltas give per-step.
    # The first step takes much longer (lazy init + ipex.optimize warmup), drop it.
    print(f"run: {run.name}")
    print(f"  steps: {first_step} -> {last_step}  ({len(train_rows)} logged)")
    print(f"  train_loss: first={train_rows[0][1]:.4f} last={train_rows[-1][1]:.4f}")
    if val_rows:
        print(f"  val_loss: last={val_rows[-1][1]}")
    print(f"  wall: {elapsed:.1f}s from settings.yaml -> metrics.csv mtime")
    print(f"  raw sec/step: {elapsed / max(1, last_step):.2f}")
    if last_step > first_step:
        # Steady-state estimate: drop first logged step (which includes startup).
        # If we have at least 3 logged points, also drop first 2 to skip warmup.
        warmup_skip = min(2, len(train_rows) - 2) if len(train_rows) > 2 else 0
        steady_steps = last_step - train_rows[warmup_skip][0]
        # Steady wall: estimate by proportion of total wall.
        total_logged_steps = last_step - first_step
        if total_logged_steps > 0 and steady_steps > 0:
            steady_wall_frac = steady_steps / total_logged_steps
            steady_wall = elapsed * steady_wall_frac
            print(f"  steady sec/step (skip first {warmup_skip+1} logged): "
                  f"~{steady_wall / steady_steps:.2f}  ({steady_steps} steps in ~{steady_wall:.1f}s)")


if __name__ == "__main__":
    main()
