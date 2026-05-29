"""Aurora entrypoint for videosaur training.

Registers the XPU accelerator + xccl-backed DDPStrategy via app.pl_xpu, pins
ZE_AFFINITY_MASK from the PALS local rank *before* torch import, then forwards
to videosaur.train.main(). Run under mpiexec --pmi=pmix -n WORLD_SIZE -ppn 12.

This replaces the torchrun-based path used on Polaris because we need each
rank to bring up its own oneCCL communicator with the correct affinity, and
torchrun's per-node fork doesn't get the PALS env vars our distributed module
relies on.
"""
import os
import sys


# Pin ZE_AFFINITY_MASK before any torch import so level-zero only opens one
# tile per process. See aurora_smoke_env memory.
for _v in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
           "OMPI_COMM_WORLD_LOCAL_RANK", "LOCAL_RANK"):
    if _v in os.environ:
        os.environ["ZE_AFFINITY_MASK"] = os.environ[_v]
        break

os.environ.setdefault("MP_SOCKET_DIR", "/tmp")

# Lightning's DDPStrategy reads LOCAL_RANK / NODE_RANK / WORLD_SIZE from env to
# decide rank assignment. PALS exports PALS_LOCAL_RANKID / PALS_RANKID; Lightning
# doesn't know those names, so map them onto the names PL expects before any
# pl.Trainer is constructed.
def _seed_lightning_env():
    rank_src = os.environ.get("PMI_RANK") or os.environ.get("PALS_RANKID")
    if rank_src is not None:
        os.environ.setdefault("RANK", rank_src)
    local_src = (os.environ.get("PMI_LOCAL_RANK")
                 or os.environ.get("PALS_LOCAL_RANKID")
                 or os.environ.get("MPI_LOCALRANKID"))
    if local_src is not None:
        os.environ.setdefault("LOCAL_RANK", local_src)
    world_src = os.environ.get("PMI_SIZE") or os.environ.get("WORLD_SIZE")
    if world_src is not None:
        os.environ.setdefault("WORLD_SIZE", world_src)
    # NODE_RANK: derive from RANK // (tiles_per_node). For our 12-tile launches
    # tasks_per_node=12; if WORLD_SIZE > 12, NODE_RANK = RANK // 12.
    if "NODE_RANK" not in os.environ and rank_src is not None and world_src is not None:
        ws = int(world_src)
        # Use the master-addr-list to recover ppn rather than hardcoding 12.
        nodefile = os.environ.get("PBS_NODEFILE")
        ppn = 12
        if nodefile and os.path.exists(nodefile):
            try:
                with open(nodefile) as f:
                    nodes = sorted({line.strip() for line in f if line.strip()})
                ppn = ws // max(1, len(nodes))
            except Exception:
                pass
        os.environ["NODE_RANK"] = str(int(rank_src) // ppn)


_seed_lightning_env()

import torch  # noqa: E402

try:
    import intel_extension_for_pytorch  # noqa: F401
except Exception:
    pass

# Register XPU accelerator + xccl DDP strategy BEFORE videosaur imports pl.
import app.pl_xpu  # noqa: F401, side-effect: register_xpu()

# Pin the XPU device for this rank before any model lands.
if hasattr(torch, "xpu") and torch.xpu.is_available():
    torch.xpu.set_device(0)

# Lightning will use its own multiprocessing backend; XPU + file_system avoids
# the FD exhaustion gotcha from the smoke-env memory.
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass


def _maybe_ipex_optimize(model):
    """Optimize the frozen encoder.backbone (DINOv2) with ipex.optimize for XPU.

    IPEX is the XPU analogue of torch.compile (which isn't viable on Aurora per
    CLAUDE.md). We optimize ONLY the frozen DINOv2 subtree because:
      1. It's the per-step compute bottleneck (frozen forward).
      2. ipex.optimize requires an (model, optimizer) pair for training-mode
         modules — videosaur builds its own optimizer later via PL, so we'd
         have to defer or hook. For eval-mode (frozen) subtrees we can apply
         it standalone.
    Toggle off with CJEPA_DISABLE_IPEX_OPTIMIZE=1.
    """
    import os, torch
    if os.environ.get("CJEPA_DISABLE_IPEX_OPTIMIZE") == "1":
        print("[run_videosaur_aurora] CJEPA_DISABLE_IPEX_OPTIMIZE=1 — skipping ipex.optimize", flush=True)
        return model
    try:
        import intel_extension_for_pytorch as ipex
    except Exception as e:
        print(f"[run_videosaur_aurora] ipex not importable, skipping optimize: {e}", flush=True)
        return model
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return model

    dtype_str = os.environ.get("CJEPA_IPEX_DTYPE", "fp32").lower()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(dtype_str, torch.float32)

    # Locate the DINOv2 backbone. In the actual videosaur ObjectCentricModel
    # the path is encoder.module.backbone (Dinov2Model). The `frozen=True`
    # flag is implemented by wrapping the encoder forward in torch.no_grad(),
    # NOT by requires_grad=False on the params, so we can't filter by that —
    # just optimize the backbone subtree directly.
    target = None
    target_path = None
    for path in ("encoder.module.backbone", "encoder.backbone.model", "encoder.backbone"):
        cur = model
        try:
            for part in path.split("."):
                cur = getattr(cur, part)
        except AttributeError:
            cur = None
        if cur is not None and hasattr(cur, "parameters"):
            target = cur
            target_path = path
            break

    if target is None:
        print("[run_videosaur_aurora] no backbone located — skipping ipex.optimize", flush=True)
        return model

    try:
        # Set eval() to bypass ipex.optimize's "needs optimizer for training" check.
        # The encoder runs under torch.no_grad() in videosaur's TimmExtractor when
        # frozen=true, so eval mode is correct here regardless.
        target.eval()
        # weights_prepack=False: ipex's default prepacking calls
        # torch_ipex::convolution_forward which isn't implemented for XPU
        # (NotImplementedError). conv_bn_folding still works and is the
        # bigger win for DINOv2-small anyway (lots of layer-norm folding).
        optimized = ipex.optimize(
            target, dtype=dtype, inplace=False,
            weights_prepack=False,
        )
        # Re-attach the optimized backbone in place of the original.
        parent = model
        parts = target_path.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], optimized)
        print(f"[run_videosaur_aurora] ipex.optimize OK on {target_path} (dtype={dtype})", flush=True)
    except Exception as e:
        print(f"[run_videosaur_aurora] ipex.optimize raised — proceeding unwrapped: {e}", flush=True)
    return model


def main():
    # Defer importing videosaur.train until the env + XPU plugins are in place.
    from src.third_party.videosaur.videosaur import train as vs_train
    from src.third_party.videosaur.videosaur import models as vs_models

    # Monkey-patch models.build to wrap the constructed model with ipex.optimize.
    # videosaur calls models.build once at train.main; this is the only entry
    # to the model object we need to influence.
    _orig_build = vs_models.build

    def _build_and_optimize(*a, **kw):
        m = _orig_build(*a, **kw)
        return _maybe_ipex_optimize(m)

    vs_models.build = _build_and_optimize

    args = vs_train.parser.parse_args()
    vs_train.main(args)


if __name__ == "__main__":
    sys.exit(main())
