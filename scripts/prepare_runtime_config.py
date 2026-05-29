#!/usr/bin/env python3
# Rewrite a base config to a target (nodes x gpus-per-node) topology.
#
# Two modes (auto-detected by the config schema):
#   - videosaur  : a .yml at src/third_party/videosaur/configs/.../*.yml
#                  (has top-level `globals.NUM_GPUS` / `BATCH_SIZE_PER_GPU` /
#                  `trainer` block).
#   - predictor  : a .yaml at configs/config_train_causal_*.yaml
#                  (Hydra config; has top-level `batch_size`, `cache_dir`,
#                  `output_model_name`).
#
# By default we preserve the global batch size (weak scaling for parity).
# --strong-scale keeps per-rank batch fixed and grows global batch linearly.
#
# Output goes to <repo_root>/.runtime_configs/<topology>/<rel_path>.

import argparse
from pathlib import Path

import yaml


# Per-node accelerator counts we know how to scale. Polaris is 4; Aurora is 12
# (6 GPUs x 2 tiles with ZE_FLAT_DEVICE_HIERARCHY=FLAT). 6 and 24 left in for
# completeness (1 tile/GPU on Aurora, 2-node intra-rank groupings).
ALLOWED_GPUS_PER_NODE = {2, 4, 6, 8, 12, 24}
BASE_GPU_COUNT = 4  # baseline single-node config the YAMLs were authored for


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite a videosaur YAML or cjepa-predictor Hydra YAML for a "
            "target (nodes x gpus-per-node) topology."
        )
    )
    parser.add_argument("config", help="Path to the base YAML config")
    parser.add_argument("--root", required=True, help="Repository root")
    parser.add_argument(
        "--num-gpus", required=True, type=int,
        choices=sorted(ALLOWED_GPUS_PER_NODE),
        help="GPUs/tiles per node (4 on Polaris, 12 on Aurora).",
    )
    parser.add_argument("--num-nodes", type=int, default=1, help="Number of nodes.")
    parser.add_argument(
        "--strong-scale", action="store_true",
        help="Keep per-rank batch fixed (global batch grows with total GPU count). "
             "Default preserves global batch by shrinking per-rank batch.",
    )
    parser.add_argument(
        "--mode", choices=("auto", "videosaur", "predictor"), default="auto",
        help="Force a config-schema interpretation; default detects from keys.",
    )
    return parser.parse_args()


def topology_suffix(num_gpus: int, num_nodes: int, strong: bool) -> str:
    base = ""
    if num_nodes == 1 and num_gpus == BASE_GPU_COUNT:
        base = ""
    elif num_nodes == 1:
        base = f"_g{num_gpus}"
    else:
        base = f"_n{num_nodes}g{num_gpus}"
    if strong and base:
        base += "_strong"
    return base


def scale_local_batch(base_batch: int, total_gpus: int, strong_scale: bool) -> int:
    if strong_scale:
        return base_batch
    scaled = base_batch * BASE_GPU_COUNT
    if scaled % total_gpus != 0:
        raise ValueError(
            f"Cannot preserve global batch from base batch_size={base_batch} "
            f"with total_gpus={total_gpus}"
        )
    new_batch = scaled // total_gpus
    if new_batch < 1:
        raise ValueError(
            f"Scaled local batch would be invalid: base batch_size={base_batch}, "
            f"total_gpus={total_gpus}; use --strong-scale or pick fewer GPUs."
        )
    return new_batch


def detect_mode(cfg: dict) -> str:
    if "globals" in cfg and isinstance(cfg["globals"], dict) and "BATCH_SIZE_PER_GPU" in cfg["globals"]:
        return "videosaur"
    if "batch_size" in cfg and "predictor" in cfg:
        return "predictor"
    raise ValueError("Could not detect config schema; pass --mode explicitly.")


def rewrite_videosaur(cfg: dict, num_gpus: int, num_nodes: int, strong: bool) -> dict:
    total_gpus = num_gpus * num_nodes
    g = cfg.setdefault("globals", {})
    base_per_gpu = int(g["BATCH_SIZE_PER_GPU"])
    g["BATCH_SIZE_PER_GPU"] = scale_local_batch(base_per_gpu, total_gpus, strong)
    # NUM_GPUS in the videosaur yml is used to derive TOTAL_BATCH_SIZE for the
    # LR schedule (BASE_LR * TOTAL / 32). Make it the TOTAL across the job so
    # the LR rule still matches the global batch.
    g["NUM_GPUS"] = total_gpus

    trainer = cfg.setdefault("trainer", {})
    trainer["num_nodes"] = num_nodes
    trainer["devices"] = num_gpus
    return cfg


def rewrite_predictor(cfg: dict, num_gpus: int, num_nodes: int, strong: bool) -> dict:
    total_gpus = num_gpus * num_nodes
    base_batch = int(cfg["batch_size"])
    cfg["batch_size"] = scale_local_batch(base_batch, total_gpus, strong)

    # Annotate the cache_dir so each topology gets its own checkpoint dir,
    # preventing cross-topology resume confusion. cache_dir=null leaves it
    # alone (the trainer derives one from stable_worldmodel default).
    cache_dir = cfg.get("cache_dir")
    suffix = topology_suffix(num_gpus, num_nodes, strong)
    if cache_dir and suffix and isinstance(cache_dir, str):
        cfg["cache_dir"] = cache_dir.rstrip("/") + suffix

    # Same for output_model_name so checkpoints don't collide.
    if suffix and "output_model_name" in cfg:
        cfg["output_model_name"] = f"{cfg['output_model_name']}{suffix}"

    return cfg


def main():
    args = parse_args()

    repo_root = Path(args.root).resolve()
    config_path = Path(args.config).resolve()

    with config_path.open("r") as handle:
        cfg = yaml.safe_load(handle)

    mode = args.mode
    if mode == "auto":
        mode = detect_mode(cfg)

    if mode == "videosaur":
        cfg = rewrite_videosaur(cfg, args.num_gpus, args.num_nodes, args.strong_scale)
    elif mode == "predictor":
        cfg = rewrite_predictor(cfg, args.num_gpus, args.num_nodes, args.strong_scale)
    else:
        raise ValueError(f"unknown mode: {mode}")

    suffix = topology_suffix(args.num_gpus, args.num_nodes, args.strong_scale)
    runtime_dir = (
        f"g{args.num_gpus}" if args.num_nodes == 1
        else f"n{args.num_nodes}g{args.num_gpus}"
    )
    if args.strong_scale:
        runtime_dir += "_strong"
    runtime_root = repo_root / ".runtime_configs" / runtime_dir

    try:
        relative_cfg_path = config_path.relative_to(repo_root)
    except ValueError:
        relative_cfg_path = Path(config_path.name)
    output_path = runtime_root / relative_cfg_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

    print(output_path)


if __name__ == "__main__":
    main()
