"""Per-rank smoke test #2: MaskedSlotPredictor under DDP on XPU + synthetic slots.

Builds a MaskedSlotPredictor, fabricates (B=4, T=10, S=6, D=128) random slots,
wraps with DDP, runs one forward + backward + opt.step. Confirms the model,
optimizer, autograd, and DDP wrap work together on xccl/ccl.

Run via mpiexec from smoke_predictor.sh.
"""
import os
import sys


# Pin ZE_AFFINITY_MASK before torch import.
for _v in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
           "OMPI_COMM_WORLD_LOCAL_RANK"):
    if _v in os.environ:
        os.environ["ZE_AFFINITY_MASK"] = os.environ[_v]
        break
os.environ.setdefault("MP_SOCKET_DIR", "/tmp")


try:
    import intel_extension_for_pytorch  # noqa: F401
except Exception as e:
    print(f"[warn] IPEX import failed: {e}", flush=True)

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, "/lus/flare/projects/ModCon/ngetty/cjepa")
from src.cjepa_predictor import MaskedSlotPredictor
from src.utils.distributed import init_distributed


xpu_avail = hasattr(torch, "xpu") and torch.xpu.is_available()
if xpu_avail:
    torch.xpu.set_device(0)
device = torch.device("xpu:0" if xpu_avail else "cpu")

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

world_size, rank = init_distributed()

# Match the shapes used by the real predictor configs (history=3, pred=7, etc.
# is the clevrer default; here we just need something runnable).
B, T_hist, T_pred, S, D = 4, 3, 7, 6, 128
predictor = MaskedSlotPredictor(
    num_slots=S, slot_dim=D, history_frames=T_hist, pred_frames=T_pred,
    num_masked_slots=2, seed=42, depth=2, heads=4, dim_head=32, mlp_dim=256,
    dropout=0.0,
).to(device)

if world_size > 1:
    predictor = torch.nn.parallel.DistributedDataParallel(
        predictor, device_ids=[0] if xpu_avail else None,
        output_device=0 if xpu_avail else None,
    )

opt = torch.optim.AdamW(predictor.parameters(), lr=1e-4)

# Synthetic history: (B, T_hist, S, D). Forward returns (pred_embed, mask_idx).
torch.manual_seed(42 + rank)
history = torch.randn(B, T_hist, S, D, device=device)

predictor.train()
opt.zero_grad()
# Call the wrapper, not .module, so DDP gradient hooks fire.
pred_embed, mask_idx = predictor(history)

target = torch.randn_like(pred_embed)
loss = F.mse_loss(pred_embed, target)
loss.backward()
opt.step()

# Reduce loss for a sanity check.
loss_val = loss.detach().clone()
if world_size > 1:
    dist.all_reduce(loss_val)
    loss_val /= world_size

if rank == 0:
    print(
        f"[r00] world_size={world_size} backend={dist.get_backend() if dist.is_initialized() else 'n/a'} "
        f"device={device} iter=0 loss={loss.item():.4f} mean_loss={loss_val.item():.4f} OK",
        flush=True,
    )

if dist.is_initialized():
    dist.destroy_process_group()
