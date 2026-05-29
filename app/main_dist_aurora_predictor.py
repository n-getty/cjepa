# Aurora (PBS + PALS/mpiexec, Intel XPU + oneCCL) multi-node launcher for the
# C-JEPA predictor.
#
# Two modes:
#   login-node (default): read the predictor Hydra config, materialize a job
#                         dir with params.yaml + a PBS script, qsub it.
#   compute-node (--train_mode): pin ZE_AFFINITY_MASK to this rank's tile,
#                                load params.yaml, dispatch to the per-dataset
#                                _slot trainer via DATASET_TO_TRAINER.
#
# Mirrors the Polaris analogue at polaris_ref/cjepa/app/main_dist_polaris_predictor.py;
# the Aurora-specific deltas are the ZE_AFFINITY_MASK preamble, the oneCCL env
# block lifted from vjepa2/app/main_dist_aurora.py, mpiexec --pmi=pmix, and
# torch.xpu.set_device(0) (not local_rank — the mask already narrowed visibility).

import argparse
import os
import sys


def _configure_threading_env():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(key, "1")


_configure_threading_env()


# Defensive: pin per-rank XPU visibility *before* any torch import. Without
# ZE_AFFINITY_MASK pinning, level-zero opens 144 contexts (12 ranks * 12 tiles)
# on a node which trips the L0 device-context limit.
if "--train_mode" in sys.argv:
    for var in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
                "OMPI_COMM_WORLD_LOCAL_RANK", "LOCAL_RANK"):
        if var in os.environ:
            os.environ["ZE_AFFINITY_MASK"] = os.environ[var]
            break
    # Aurora workaround: torch multiprocessing's file_descriptor sharing
    # exhausts file handles under XPU; file_system strategy stays bounded.
    os.environ.setdefault("MP_SOCKET_DIR", "/tmp")


import datetime
import importlib
import shutil
import subprocess
from pathlib import Path

import yaml
from loguru import logger


# Map dataset_name in the predictor cfg -> the _slot trainer module to dispatch.
DATASET_TO_TRAINER = {
    "clevrer": "src.train.train_causalwm_from_clevrer_slot",
    "crcd": "src.train.train_causalwm_from_crcd_slot",
    "phyre": "src.train.train_causalwm_from_phyre_slot",
    "pusht": "src.train.train_causalwm_from_pusht_slot",
}


parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, required=True,
                    help="Hydra YAML config file for the predictor.")
parser.add_argument("--folder", type=str, default=None,
                    help="Run directory; defaults to ./runs/predictor_<dataset>_<ts>.")
parser.add_argument("--account", type=str, default=os.environ.get("CJEPA_ACCOUNT", "AuroraGPT"))
parser.add_argument("--partition", type=str, default="debug",
                    help="Aurora queues: debug ≤2n×1h, debug-scaling 2–256n×1h, "
                         "prod routes to small/medium/large.")
parser.add_argument("--time", type=int, default=60, help="Wall time in minutes.")
parser.add_argument("--filesystems", type=str, default="home:flare")
parser.add_argument("--nodes", type=int, default=1)
parser.add_argument("--tasks_per_node", type=int, default=12,
                    help="Tiles per node (12 on Aurora: 6 GPUs * 2 tiles).")
parser.add_argument("--cpus_per_task", type=int, default=8,
                    help="mpiexec --depth value.")
parser.add_argument("--master_port", type=int, default=29500)
parser.add_argument("--no_copy_code", action="store_true",
                    help="Skip copying the code tree into <folder>/code.")
parser.add_argument("--extra_env", action="append", default=[],
                    help="Extra `KEY=VAL` env vars (repeatable).")
parser.add_argument("--venv", type=str, default=os.environ.get("PYTHON_BIN_VENV"),
                    help="Optional venv to activate after `module load frameworks`. "
                         "Aurora recommendation is no venv — install missing pkgs to --user.")
parser.add_argument("--depends_on", type=str, default=None,
                    help="PBS job id to depend on (afterok).")
parser.add_argument("--dry_run", action="store_true",
                    help="Write PBS script but don't qsub.")

# Compute-node-only flags
parser.add_argument("--train_mode", action="store_true",
                    help="Internal: signals execution on a compute node.")
parser.add_argument("--params_path", type=str, default=None,
                    help="Internal: path to params.yaml on the compute node.")


# ----------------------------------------------------------------------------
# Login-node: build PBS script and submit
# ----------------------------------------------------------------------------

def copy_code_folder(code_folder):
    ignore_patterns = ["__pycache__", ".vscode", ".git", "core*",
                       ".runtime_configs", "checkpoints", "runs", "logs",
                       "_logs", "_state"]
    if os.path.exists(code_folder):
        logger.info(f"Removing existing code folder: {code_folder}")
        shutil.rmtree(code_folder)
    shutil.copytree(".", code_folder, ignore=shutil.ignore_patterns(*ignore_patterns))


def build_pbs_script(*, folder, job_name, account, partition, walltime_minutes,
                     nodes, tasks_per_node, cpus_per_task, filesystems, master_port,
                     params_path, code_folder, extra_env, venv):
    nnodes = int(nodes)
    nranks = int(tasks_per_node)
    ndepth = int(cpus_per_task)
    ntotranks = nnodes * nranks

    hours, mins = divmod(int(walltime_minutes), 60)
    walltime = f"{hours:02d}:{mins:02d}:00"

    aurora_env = [
        "ulimit -c unlimited",
        "module load frameworks",
        f"source {venv}/bin/activate" if venv else "",
        # Tile addressing: split each GPU into 2 tiles → 12 tiles/node.
        "export ZE_FLAT_DEVICE_HIERARCHY=FLAT",
        "export MPICH_GPU_SUPPORT_ENABLED=1",
        # oneCCL multi-node block (torchtune CLAUDE.md "Production multi-node" row).
        "export CCL_PROCESS_LAUNCHER=pmix",
        "export CCL_ATL_TRANSPORT=mpi",
        "export CCL_KVS_MODE=mpi",
        "export CCL_KVS_USE_MPI_RANKS=1",
        "export CCL_CONFIGURATION=cpu_gpu_dpcpp",
        "export CCL_KVS_CONNECTION_TIMEOUT=600",
        "export CCL_OP_SYNC=1",
        # CCL_WORKER_COUNT=4 caused a 48x AllGather regression in torchtune.
        "export CCL_WORKER_COUNT=1",
        "export CCL_ALLREDUCE=ring",
        "export CCL_CHUNK_SIZE=16777216",
        # Slingshot 11 fabric.
        "export FI_PROVIDER=cxi",
        "export PYTHONFAULTHANDLER=1",
        "export TMPDIR=/tmp",
        f"export OMP_NUM_THREADS={ndepth}",
        # ALCF outbound HTTP proxy (wandb / hub).
        'export http_proxy="http://proxy.alcf.anl.gov:3128"',
        'export https_proxy="http://proxy.alcf.anl.gov:3128"',
        'export ftp_proxy="http://proxy.alcf.anl.gov:3128"',
        # cjepa-specific:
        "export HF_HUB_OFFLINE=1",
        "export WANDB_MODE=offline",
    ]
    aurora_env = [line for line in aurora_env if line]
    for kv in extra_env:
        aurora_env.append(f"export {kv}")

    master = [
        'if [[ -f "${PBS_NODEFILE:-}" ]]; then',
        '  MASTER_ADDR=$(head -n1 "$PBS_NODEFILE")',
        'else',
        '  MASTER_ADDR=$(hostname)',
        'fi',
        "export MASTER_ADDR",
        f"export MASTER_PORT={master_port}",
        f"export WORLD_SIZE={ntotranks}",
    ]

    script = f"""#!/bin/bash -l
#PBS -N {job_name}
#PBS -l select={nnodes}
#PBS -l walltime={walltime}
#PBS -l filesystems={filesystems}
#PBS -q {partition}
#PBS -A {account}

set -eo pipefail

echo "JOB START: $(date)"
echo "Nodes: {nnodes} Total ranks: {ntotranks} ppn: {nranks} cpus/task: {ndepth}"

cd {code_folder}
# nerv is vendored under src/third_party/nerv but its top-level pkg is named `nerv`,
# so it needs to be on PYTHONPATH explicitly (not just the repo root). Needed by
# any code path that touches the slot extractor; harmless otherwise.
export PYTHONPATH={code_folder}:{code_folder}/src/third_party/nerv

{chr(10).join(aurora_env)}

{chr(10).join(master)}

echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=$WORLD_SIZE"

mpiexec --pmi=pmix -n {ntotranks} -ppn {nranks} \\
    --cpu-bind depth --depth {ndepth} \\
    python -m app.main_dist_aurora_predictor --train_mode \\
        --fname {params_path} --params_path {params_path}

echo "JOB END: $(date)"
"""
    return script


def submit(args):
    with open(args.fname, "r") as f:
        params = yaml.safe_load(f)

    dataset = params.get("dataset_name", "clevrer")
    if dataset not in DATASET_TO_TRAINER:
        raise ValueError(
            f"dataset_name={dataset} in {args.fname} is not registered. "
            f"Known: {sorted(DATASET_TO_TRAINER)}"
        )

    folder = args.folder
    if not folder:
        ts = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        folder = os.path.join(
            os.getcwd(), "runs",
            f"predictor_{dataset}_n{args.nodes}g{args.tasks_per_node}_{ts}",
        )
    Path(folder).mkdir(parents=True, exist_ok=True)
    job_name = Path(folder.rstrip("/")).name

    code_folder = os.path.join(folder, "code")
    if args.no_copy_code:
        code_folder = os.getcwd()
    else:
        copy_code_folder(code_folder)

    params_path = os.path.join(folder, "params.yaml")
    with open(params_path, "w") as f:
        yaml.safe_dump(params, f, sort_keys=False)

    pbs = build_pbs_script(
        folder=folder, job_name=job_name, account=args.account,
        partition=args.partition, walltime_minutes=args.time,
        nodes=int(args.nodes), tasks_per_node=int(args.tasks_per_node),
        cpus_per_task=int(args.cpus_per_task), filesystems=args.filesystems,
        master_port=args.master_port, params_path=params_path,
        code_folder=code_folder, extra_env=args.extra_env, venv=args.venv,
    )

    pbs_path = os.path.join(folder, "_submit.pbs")
    with open(pbs_path, "w") as f:
        f.write(pbs)
    logger.info(f"PBS script: {pbs_path}")

    if args.dry_run:
        logger.info("dry run — not submitting")
        print(pbs_path)
        return

    qsub_cmd = ["qsub"]
    if args.depends_on:
        qsub_cmd += ["-W", f"depend=afterok:{args.depends_on}"]
    qsub_cmd.append(pbs_path)

    try:
        result = subprocess.run(qsub_cmd, capture_output=True, text=True,
                                check=True, cwd=folder)
        job_id = result.stdout.strip()
        logger.info(f"qsub: {job_id}")
        print(job_id)
    except FileNotFoundError:
        logger.error("qsub not found. Run from an Aurora login node.")
        raise
    except subprocess.CalledProcessError as e:
        logger.error(f"qsub failed: {e.stderr}")
        raise


# ----------------------------------------------------------------------------
# Compute-node: pin XPU, load cfg, dispatch to per-dataset _slot trainer
# ----------------------------------------------------------------------------

def run_training(args):
    from omegaconf import OmegaConf
    import torch

    # Register the `eval` and `eval_dummy` resolvers that Hydra would normally
    # set up for us. We bypass Hydra (load the rewritten yaml via OmegaConf
    # directly), so any `${eval:'expr'}` interpolation in the config fails
    # with "Unsupported interpolation type eval" when something calls
    # OmegaConf.to_container(cfg, resolve=True) — e.g. setup_wandb in the
    # trainer. Idempotent: skip if already registered (matters when the
    # launcher is imported twice in the same process).
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", lambda expr: eval(expr))
    if not OmegaConf.has_resolver("eval_dummy"):
        # videosaur's optimizer.lr uses ${eval_dummy: 'a/32*b', X, Y}.
        # Mirror the substitution behavior: replace 'a' and 'b' positionally.
        def _eval_dummy(expr, a, b):
            return eval(expr, {"a": a, "b": b})
        OmegaConf.register_new_resolver("eval_dummy", _eval_dummy)

    # IPEX provides XPU primitives + the oneccl_bindings_for_pytorch import
    # side effect required when _select_backend() falls back to ccl.
    try:
        import intel_extension_for_pytorch  # noqa: F401
    except Exception as e:
        logger.warning(f"intel_extension_for_pytorch not importable: {e}")

    # ZE_AFFINITY_MASK was pinned at module load (top-of-file, before torch
    # import). Do not repin here.
    if not os.environ.get("MASTER_ADDR"):
        nodefile = os.environ.get("PBS_NODEFILE")
        if nodefile and os.path.exists(nodefile):
            with open(nodefile) as f:
                os.environ["MASTER_ADDR"] = f.readline().strip()
    os.environ.setdefault("MASTER_PORT", str(args.master_port))

    # torch.multiprocessing default sharing strategy exhausts FDs under XPU
    # dataloader workers; file_system is the documented Aurora fallback.
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass

    # Pin the XPU tile for THIS rank BEFORE init_process_group. The valid
    # device index is 0 (ZE_AFFINITY_MASK already narrowed visibility),
    # NOT local_rank. init_process_group does not accept device_id on XPU
    # multi-node — it hangs DataLoader workers.
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.set_device(0)

    cfg_path = args.params_path or args.fname
    cfg = OmegaConf.load(cfg_path)

    dataset = cfg.get("dataset_name", "clevrer")
    trainer_mod_name = DATASET_TO_TRAINER.get(dataset)
    if trainer_mod_name is None:
        raise ValueError(
            f"No predictor trainer registered for dataset_name={dataset}. "
            f"Known: {sorted(DATASET_TO_TRAINER)}"
        )
    trainer_mod = importlib.import_module(trainer_mod_name)
    if not hasattr(trainer_mod, "_run_impl"):
        raise AttributeError(
            f"{trainer_mod_name}._run_impl not found — refactor the trainer to "
            "expose _run_impl(cfg) (see polaris_ref's train_causalwm_from_crcd_slot.py)."
        )
    trainer_mod._run_impl(cfg)


if __name__ == "__main__":
    args = parser.parse_args()
    if args.train_mode:
        run_training(args)
    else:
        submit(args)
