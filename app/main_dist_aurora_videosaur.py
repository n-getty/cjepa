# Aurora (PBS + PALS/mpiexec, Intel XPU + oneCCL) launcher for VideoSAUR slot
# pretraining.
#
# VideoSAUR is a PyTorch Lightning script. We launch one torchrun per node
# (mpiexec -ppn 1), which spawns the per-node tile ranks; PL detects
# torchelastic env vars and DDP+num_nodes works as-is.
#
# Login-node mode (default): materialize a job dir with the prepared YAML +
#                            a PBS script, qsub it.
# Compute-node mode (--train_mode): not used — videosaur is launched directly
#                                   via torchrun by the PBS script.

import argparse
import os


def _configure_threading_env():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(key, "1")


_configure_threading_env()


import datetime
import shutil
import subprocess
from pathlib import Path

import yaml
from loguru import logger


parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, required=True,
                    help="VideoSAUR YAML config file.")
parser.add_argument("--folder", type=str, default=None,
                    help="Run directory; defaults to ./runs/videosaur_<exp>_<ts>.")
parser.add_argument("--log_dir", type=str, default=None,
                    help="VideoSAUR --log-dir; defaults to <folder>/logs.")
parser.add_argument("--account", type=str, default=os.environ.get("CJEPA_ACCOUNT", "AuroraGPT"))
parser.add_argument("--partition", type=str, default="debug",
                    help="Aurora queues: debug ≤2n×1h, debug-scaling 2–256n×1h, "
                         "prod routes to small/medium/large.")
parser.add_argument("--time", type=int, default=60, help="Wall time in minutes.")
parser.add_argument("--filesystems", type=str, default="home:flare")
parser.add_argument("--nodes", type=int, default=1)
parser.add_argument("--tasks_per_node", type=int, default=12,
                    help="Tiles per node (12 on Aurora).")
parser.add_argument("--cpus_per_task", type=int, default=8)
parser.add_argument("--master_port", type=int, default=29501)
parser.add_argument("--no_copy_code", action="store_true")
parser.add_argument("--extra_env", action="append", default=[])
parser.add_argument("--venv", type=str, default=os.environ.get("PYTHON_BIN_VENV"))
parser.add_argument("--depends_on", type=str, default=None)
parser.add_argument("--dry_run", action="store_true")

# Compute-node-only — not used (torchrun in the PBS script does the dispatch).
parser.add_argument("--train_mode", action="store_true")
parser.add_argument("--params_path", type=str, default=None)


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
                     params_path, code_folder, extra_env, venv, log_dir):
    nnodes = int(nodes)
    nranks = int(tasks_per_node)  # tiles/node
    ndepth = int(cpus_per_task)

    hours, mins = divmod(int(walltime_minutes), 60)
    walltime = f"{hours:02d}:{mins:02d}:00"

    aurora_env = [
        "ulimit -c unlimited",
        "module load frameworks",
        f"source {venv}/bin/activate" if venv else "",
        "export ZE_FLAT_DEVICE_HIERARCHY=FLAT",
        "export MPICH_GPU_SUPPORT_ENABLED=1",
        "export CCL_PROCESS_LAUNCHER=pmix",
        "export CCL_ATL_TRANSPORT=mpi",
        "export CCL_KVS_MODE=mpi",
        "export CCL_KVS_USE_MPI_RANKS=1",
        "export CCL_CONFIGURATION=cpu_gpu_dpcpp",
        "export CCL_KVS_CONNECTION_TIMEOUT=600",
        "export CCL_OP_SYNC=1",
        "export CCL_WORKER_COUNT=1",
        "export CCL_ALLREDUCE=ring",
        "export CCL_CHUNK_SIZE=16777216",
        "export FI_PROVIDER=cxi",
        "export PYTHONFAULTHANDLER=1",
        "export TMPDIR=/tmp",
        f"export OMP_NUM_THREADS={ndepth}",
        'export http_proxy="http://proxy.alcf.anl.gov:3128"',
        'export https_proxy="http://proxy.alcf.anl.gov:3128"',
        'export ftp_proxy="http://proxy.alcf.anl.gov:3128"',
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
        f"export WORLD_SIZE={nnodes * nranks}",
    ]

    # One torchrun per node via -ppn 1; torchrun spawns nranks tile ranks/node.
    # Lightning's torchelastic detection wires the rest up given num_nodes.
    # We pass --node_rank "$PMI_RANK" — under -ppn 1 each mpi rank is a unique
    # node index. PALS_RANKID is the PALS-native equivalent; PMI_RANK is set
    # by the PMI export and matches.
    train_cmd = (
        f'torchrun --nnodes {nnodes} --nproc_per_node {nranks} '
        f'--rdzv_backend c10d --rdzv_endpoint "$MASTER_ADDR:$MASTER_PORT" '
        f'--node_rank "${{PMI_RANK:-${{PALS_RANKID:-0}}}}" '
        f'src/third_party/videosaur/videosaur/train.py '
        f'--log-dir {log_dir} --no-sub-logdirs --no-interactive '
        f'{params_path}'
    )

    script = f"""#!/bin/bash -l
#PBS -N {job_name}
#PBS -l select={nnodes}
#PBS -l walltime={walltime}
#PBS -l filesystems={filesystems}
#PBS -q {partition}
#PBS -A {account}

set -eo pipefail

echo "JOB START: $(date)"
echo "Nodes: {nnodes} Total ranks: {nnodes * nranks} ppn: {nranks} cpus/task: {ndepth}"

cd {code_folder}
# nerv is vendored under src/third_party/nerv; needed by extractor + extras.
export PYTHONPATH={code_folder}:{code_folder}/src/third_party/nerv

{chr(10).join(aurora_env)}

{chr(10).join(master)}

echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=$WORLD_SIZE"

mpiexec --pmi=pmix -n {nnodes} -ppn 1 \\
    --cpu-bind none \\
    bash -c '{train_cmd}'

echo "JOB END: $(date)"
"""
    return script


def submit(args):
    with open(args.fname, "r") as f:
        params = yaml.safe_load(f)

    exp = params.get("experiment_name", "videosaur")
    folder = args.folder
    if not folder:
        ts = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        folder = os.path.join(
            os.getcwd(), "runs",
            f"videosaur_{exp}_n{args.nodes}g{args.tasks_per_node}_{ts}",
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

    log_dir = args.log_dir or os.path.join(folder, "logs")
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    pbs = build_pbs_script(
        folder=folder, job_name=job_name, account=args.account,
        partition=args.partition, walltime_minutes=args.time,
        nodes=int(args.nodes), tasks_per_node=int(args.tasks_per_node),
        cpus_per_task=int(args.cpus_per_task), filesystems=args.filesystems,
        master_port=args.master_port, params_path=params_path,
        code_folder=code_folder, extra_env=args.extra_env, venv=args.venv,
        log_dir=log_dir,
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


if __name__ == "__main__":
    args = parser.parse_args()
    if args.train_mode:
        raise NotImplementedError(
            "videosaur is launched via torchrun in the PBS script, not via this "
            "module's compute-node path."
        )
    submit(args)
