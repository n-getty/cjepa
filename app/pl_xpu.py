"""Register a minimal XPU accelerator + xccl DDP strategy with PyTorch
Lightning so videosaur (and any other PL-based trainer in the cjepa tree)
can run on Aurora.

PL 2.6.5 ships CPU/CUDA/MPS/TPU accelerators only; there's no published
`pytorch-lightning-xpu` plugin yet. This module fills that gap. Import it
*once* at process start (before constructing any pl.Trainer), then use
`accelerator="xpu"` and `strategy="ddp"` (or `"ddp_find_unused_parameters_true"`).

The XPU accelerator class is intentionally minimal — only the fields PL
queries during trainer construction + worker setup. Backend selection is
done by registering a DDPStrategy subclass under the names `"ddp"` and
`"ddp_find_unused_parameters_true"` that defaults `process_group_backend`
to `xccl` whenever XPU is available.

Source-of-truth references:
  /flare/ModCon/ngetty/torchtune/CLAUDE.md (oneCCL decision table)
  /flare/ModCon/ngetty/vjepa2/src/utils/distributed.py (backend pick)
"""

import torch

# Importing IPEX has the side-effect of enabling torch.xpu primitives + (on
# older torch builds) registering oneccl_bindings_for_pytorch as `ccl`.
try:
    import intel_extension_for_pytorch  # noqa: F401
except Exception:
    pass

from pytorch_lightning.accelerators import Accelerator, AcceleratorRegistry
from pytorch_lightning.plugins.precision import MixedPrecision
from pytorch_lightning.strategies import DDPStrategy, StrategyRegistry


def _pick_xpu_backend():
    """Prefer xccl (native torch.distributed on Aurora frameworks) else ccl."""
    import torch.distributed as dist
    if hasattr(dist, "is_xccl_available") and dist.is_xccl_available():
        return "xccl"
    try:
        import oneccl_bindings_for_pytorch  # noqa: F401
        return "ccl"
    except Exception:
        return "gloo"


class MixedPrecisionXPU(MixedPrecision):
    """PL's MixedPrecision pinned to device='xpu' so torch.autocast picks the
    XPU backend instead of warning 'CUDA is not available... Disabling autocast.'

    Use by constructing a Trainer with `precision="bf16-mixed"` and registering
    this via XPUAccelerator (or by patching the precision plugin in the wrapper
    before pl.Trainer is built).
    """

    def __init__(self, precision="bf16-mixed", scaler=None):
        super().__init__(precision=precision, device="xpu", scaler=scaler)

    def autocast_context_manager(self):
        dtype = torch.bfloat16 if self.precision == "bf16-mixed" else torch.float16
        return torch.autocast("xpu", dtype=dtype, cache_enabled=False)


class XPUAccelerator(Accelerator):
    """Bare-bones XPU accelerator. PL only needs parse/get/auto_count/is_available."""

    @staticmethod
    def parse_devices(devices):
        if isinstance(devices, str):
            if devices == "auto":
                return list(range(torch.xpu.device_count()))
            devices = int(devices) if devices.isdigit() else devices
        if isinstance(devices, int):
            return list(range(torch.xpu.device_count())) if devices == -1 else list(range(devices))
        return list(devices)

    @staticmethod
    def get_parallel_devices(devices):
        return [torch.device("xpu", i) for i in devices]

    @staticmethod
    def auto_device_count():
        return torch.xpu.device_count()

    @staticmethod
    def is_available():
        return hasattr(torch, "xpu") and torch.xpu.is_available()

    @staticmethod
    def name():
        return "xpu"

    def setup_device(self, device):
        # ZE_AFFINITY_MASK has already pinned visibility to one tile per rank,
        # so the only valid device index is 0. set_device is idempotent.
        torch.xpu.set_device(0)

    def teardown(self):
        if hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()

    def get_device_stats(self, device):
        return {}


class DDPStrategyXPU(DDPStrategy):
    """DDPStrategy that defaults `process_group_backend` to xccl/ccl on XPU
    and adapts a couple of PL conventions to the XPU device model.

    Aurora gotchas this overrides:
      - PL's `setup_distributed` passes `device_id=root_device` to
        `init_process_group`. With `accelerator="xpu"` PL builds root_device as
        `xpu:<local_rank>`, but ZE_AFFINITY_MASK has pinned each rank to one
        tile so `torch.xpu` only has device index 0 — passing >0 fails with
        "device_id xpu:N is out of range".
      - PL's vanilla `_get_default_process_group_backend_for_device` doesn't
        know about XPU and returns `nccl`. We pre-set `process_group_backend`
        in __init__ so the lookup never happens.
      - `determine_ddp_device_ids` returns `[root_device.index]` which is
        `local_rank` on PL's view; on Aurora the wrapped DDP must use [0].
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("process_group_backend", _pick_xpu_backend())
        # static_graph=True lets DDP cache the unused-param set after the first
        # iteration, eliminating the per-step graph scan that
        # find_unused_parameters=True imposes. Strictly faster when the unused
        # set is stable (it is — DINOv2 is frozen for the entire run).
        kwargs.setdefault("static_graph", True)
        super().__init__(*args, **kwargs)

    @property
    def root_device(self) -> torch.device:
        # ZE_AFFINITY_MASK narrows each rank to one visible tile at index 0.
        return torch.device("xpu", 0)

    def determine_ddp_device_ids(self):
        # device_ids on DDP wrap; same reasoning as root_device above.
        return [0]

    def _setup_model(self, model):
        # PL wraps DDP under torch.cuda.stream(torch.cuda.Stream()) — that
        # context constructor calls into CUDA which isn't available on Aurora.
        # Skip the stream context entirely (it's a CUDA perf hint, not
        # required for correctness).
        from torch.nn.parallel import DistributedDataParallel
        device_ids = self.determine_ddp_device_ids()
        return DistributedDataParallel(module=model, device_ids=device_ids, **self._ddp_kwargs)

    def setup_distributed(self):
        # Inline copy of PL DDPStrategy.setup_distributed but with
        # device_id=None — passing xpu:local_rank crashes when the mask
        # restricts visibility to one tile.
        from lightning_fabric.utilities.distributed import _init_dist_connection
        # reset_seed() moved between PL versions; the call is best-effort.
        try:
            from lightning_fabric.utilities.seed import reset_seed
            reset_seed()
        except ImportError:
            try:
                from pytorch_lightning.utilities.seed import reset_seed
                reset_seed()
            except ImportError:
                pass
        self.set_world_ranks()
        self._process_group_backend = self._get_process_group_backend()
        assert self.cluster_environment is not None
        kwargs = {"timeout": self._timeout}
        _init_dist_connection(self.cluster_environment, self._process_group_backend, **kwargs)


def _patch_precision_for_xpu():
    """Monkey-patch PL's accelerator_connector to use MixedPrecisionXPU when
    precision is bf16-mixed AND accelerator is xpu. PL's stock connector hard-
    codes the device to "cuda" for non-cpu/mps accelerators, which makes
    torch.autocast warn and disable on XPU.
    """
    from pytorch_lightning.trainer.connectors import accelerator_connector
    _orig = accelerator_connector._AcceleratorConnector._check_and_init_precision

    def _patched(self):
        if (self._precision_flag in ("16-mixed", "bf16-mixed")
                and self._accelerator_flag == "xpu"):
            return MixedPrecisionXPU(self._precision_flag)
        return _orig(self)

    accelerator_connector._AcceleratorConnector._check_and_init_precision = _patched


def register_xpu():
    """Register XPUAccelerator + xccl-aware DDP strategies. Safe to call multiple times."""
    if "xpu" not in AcceleratorRegistry.keys():
        AcceleratorRegistry.register(
            "xpu", XPUAccelerator,
            description="Intel XPU (Aurora) — minimal accelerator.",
        )
    _patch_precision_for_xpu()

    # Override the built-in "ddp" entries with our xccl-defaulting variant.
    # PL's registry uses dict semantics; just re-register under the same names.
    # find_unused_parameters and static_graph are mutually exclusive; the
    # *_find_unused_parameters_{true,false} entries explicitly disable
    # static_graph so we never construct a DDP with both set.
    for name, kwargs in (
        ("ddp", {}),
        ("ddp_find_unused_parameters_true", {"find_unused_parameters": True, "static_graph": False}),
        ("ddp_find_unused_parameters_false", {"find_unused_parameters": False}),
    ):
        # Drop any existing entry so register() doesn't ValueError.
        try:
            StrategyRegistry.remove(name)
        except (KeyError, ValueError):
            pass
        StrategyRegistry.register(
            name, DDPStrategyXPU, description=f"DDP (xccl/ccl backend on XPU) — {name}", **kwargs,
        )


# Register on import so a single `import app.pl_xpu` before pl.Trainer() works.
register_xpu()
