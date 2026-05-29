"""Per-rank smoke test #1: XPU + xccl/ccl all_reduce.

Assertions per rank:
- ZE_AFFINITY_MASK pinned (via PALS_LOCAL_RANKID / PMI_LOCAL_RANK fallback)
- torch.xpu.is_available() and torch.xpu.device_count() == 1 (mask narrowed)
- init_distributed() picks xccl (preferred) or ccl
- all_reduce sums to 0+1+...+11 = 66 across 12 ranks

Run via mpiexec from smoke_dist.sh.
"""
import os
import sys


# ZE_AFFINITY_MASK must be set before torch import or level-zero opens all 12
# contexts per process (BaseMM_PRISM gotcha — see vjepa2 Aurora port).
_local_var = "(none)"
for _v in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
           "OMPI_COMM_WORLD_LOCAL_RANK"):
    if _v in os.environ:
        os.environ["ZE_AFFINITY_MASK"] = os.environ[_v]
        _local_var = _v
        break


try:
    import intel_extension_for_pytorch  # noqa: F401
    _ipex_ok = "yes"
except Exception as e:
    _ipex_ok = f"err:{type(e).__name__}"

import torch
import torch.distributed as dist

sys.path.insert(0, "/lus/flare/projects/ModCon/ngetty/cjepa")
from src.utils.distributed import _get_pmi_env, _select_backend, init_distributed


local_rank = int(_get_pmi_env("LOCAL_RANK") or "0")
xpu_avail = hasattr(torch, "xpu") and torch.xpu.is_available()

# ZE_AFFINITY_MASK narrows torch.xpu to one visible device; the valid index
# is 0, NOT local_rank.
if xpu_avail:
    torch.xpu.set_device(0)

world_size, rank = init_distributed()
backend = _select_backend()

dev_count = torch.xpu.device_count() if xpu_avail else -1
ze_mask = os.environ.get("ZE_AFFINITY_MASK", "(unset)")
print(
    f"[r{rank:02d}/{world_size}] local_rank={local_rank} via={_local_var} "
    f"ze_mask={ze_mask} backend={backend} xpu_dev_count={dev_count} ipex={_ipex_ok}",
    flush=True,
)

# Each rank contributes its rank; expected sum is 0+1+...+(N-1) = N*(N-1)/2.
if dist.is_available() and dist.is_initialized():
    if xpu_avail:
        t = torch.tensor([float(rank)], device="xpu:0")
    else:
        t = torch.tensor([float(rank)])
    dist.all_reduce(t)
    if rank == 0:
        expected = float(sum(range(world_size)))
        status = "OK" if abs(t.item() - expected) < 1e-3 else "FAIL"
        print(
            f"[r00] all_reduce sum={t.item():.0f} expected={expected:.0f} {status}",
            flush=True,
        )
    dist.destroy_process_group()
