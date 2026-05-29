#!/usr/bin/env python3
"""Report steady-state per-rank phase timings + per-GPU clip-rate for a
predictor run that emitted log_r*.csv via src.utils.logging.PhaseTimer.

Drops the first 50 iters (warm-up) per the V-JEPA 2 measurement methodology.

Usage: analyze_phase_csv.py <run_dir> [--batch_size N] [--drop K]
"""
import argparse
import csv
import statistics
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", help="Dir containing log_r*.csv")
    p.add_argument("--batch_size", type=int, default=256,
                   help="Per-rank batch_size to translate iter_ms -> clips/sec/GPU.")
    p.add_argument("--drop", type=int, default=50,
                   help="Warm-up iterations to skip per rank.")
    return p.parse_args()


def median(xs):
    return statistics.median(xs) if xs else float("nan")


def main():
    args = parse_args()
    run = Path(args.run_dir)
    csvs = sorted(run.glob("log_r*.csv"))
    if not csvs:
        raise SystemExit(f"no log_r*.csv in {run}")

    per_rank = []
    for p in csvs:
        rows = list(csv.DictReader(open(p)))
        if len(rows) <= args.drop:
            print(f"  WARN {p.name}: only {len(rows)} rows, skipping (need > drop={args.drop})")
            continue
        steady = rows[args.drop:]
        fwds = [float(r["fwd_ms"]) for r in steady]
        bwds = [float(r["bwd_ms"]) for r in steady]
        opts = [float(r["opt_ms"]) for r in steady]
        iters = [float(r["iter_ms"]) for r in steady]
        per_rank.append({
            "file": p.name,
            "rank": int(p.stem.split("_r")[1]),
            "n_steady": len(steady),
            "fwd_med": median(fwds),
            "bwd_med": median(bwds),
            "opt_med": median(opts),
            "iter_med": median(iters),
            "iter_max": max(iters),
        })

    if not per_rank:
        raise SystemExit("no analyzable per-rank CSVs (all under warm-up threshold)")

    per_rank.sort(key=lambda r: r["rank"])

    print(f"run: {run.name}  ranks: {len(per_rank)}  drop: {args.drop}  batch_size: {args.batch_size}")
    print(f"{'rank':>4} {'fwd_ms':>9} {'bwd_ms':>9} {'opt_ms':>9} {'iter_ms':>9} {'max_ms':>9}")
    for r in per_rank:
        print(f"{r['rank']:>4} {r['fwd_med']:>9.2f} {r['bwd_med']:>9.2f} {r['opt_med']:>9.2f} {r['iter_med']:>9.2f} {r['iter_max']:>9.2f}")
    print("-" * 60)

    iter_meds = [r["iter_med"] for r in per_rank]
    fwd_meds = [r["fwd_med"] for r in per_rank]
    bwd_meds = [r["bwd_med"] for r in per_rank]
    opt_meds = [r["opt_med"] for r in per_rank]
    cluster_iter = median(iter_meds)
    cluster_max = max(iter_meds)
    print(f"  median iter_ms across ranks: {cluster_iter:.2f}")
    print(f"  slowest rank iter_ms:        {cluster_max:.2f}")
    print(f"  median fwd_ms:               {median(fwd_meds):.2f}")
    print(f"  median bwd_ms:               {median(bwd_meds):.2f}")
    print(f"  median opt_ms:               {median(opt_meds):.2f}")
    if cluster_iter > 0:
        clips_per_sec_per_gpu = args.batch_size * 1000 / cluster_iter
        total_clips_per_sec = clips_per_sec_per_gpu * len(per_rank)
        print(f"  per-GPU clips/sec:           {clips_per_sec_per_gpu:.2f}")
        print(f"  total clips/sec (job):       {total_clips_per_sec:.2f}")


if __name__ == "__main__":
    main()
