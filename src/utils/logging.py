# PhaseTimer + CSVLogger lifted from /flare/ModCon/ngetty/vjepa2/src/utils/logging.py.
# Cjepa uses loguru elsewhere, so we skip the upstream `get_logger` / `AverageMeter`
# bits and only ship the device-event-based timer + CSV writer that the predictor
# trainer needs for the Phase D throughput characterization.

import os
import subprocess

import torch


class PhaseTimer:
    """Record device-event-based elapsed-times around named phases of train_step.

    Cheaper than torch.{cuda,xpu}.synchronize() at each phase boundary because we
    enqueue events on the default stream and only sync once at the very end.
    Returns dict[name->ms].

    Works on CUDA and XPU. Silently disabled when neither accelerator is present.
    """

    def __init__(self, enabled=True):
        if torch.cuda.is_available():
            self._device = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            self._device = "xpu"
        else:
            self._device = None
        self.enabled = enabled and self._device is not None
        self.events = []
        self.names = []

    def _new_event(self):
        if self._device == "cuda":
            return torch.cuda.Event(enable_timing=True)
        return torch.xpu.Event(enable_timing=True)

    def _sync(self):
        if self._device == "cuda":
            torch.cuda.synchronize()
        else:
            torch.xpu.synchronize()

    def reset(self):
        self.events = []
        self.names = []

    def mark(self, name):
        if not self.enabled:
            return
        ev = self._new_event()
        ev.record()
        self.events.append(ev)
        self.names.append(name)

    def to_dict(self):
        if not self.enabled or len(self.events) < 2:
            return {}
        self._sync()
        out = {}
        for i in range(len(self.events) - 1):
            label = f"{self.names[i]}->{self.names[i+1]}"
            out[label] = self.events[i].elapsed_time(self.events[i + 1])
        return out


class CSVLogger:
    """Append-only CSV writer. Each constructor arg is (printf-fmt, header-string)."""

    def __init__(self, fname, *argv, mode="+a", delim=","):
        self.fname = fname
        self.types = []
        self.delim = delim
        with open(self.fname, mode) as f:
            for i, v in enumerate(argv, 1):
                self.types.append(v[0])
                end = self.delim if i < len(argv) else "\n"
                print(v[1], end=end, file=f)

    def log(self, *argv):
        with open(self.fname, "+a") as f:
            for i, tv in enumerate(zip(self.types, argv), 1):
                end = self.delim if i < len(argv) else "\n"
                print(tv[0] % tv[1], end=end, file=f)


def git_information(repo_root):
    """Return 'branch: X\\ncommit: Y\\n' for a repo, or 'unknown' on failure."""
    try:
        resp = (
            subprocess.check_output(
                ["git", "-C", repo_root, "rev-parse", "HEAD", "--abbrev-ref", "HEAD"]
            )
            .decode("ascii")
            .strip()
        )
        commit, branch = resp.split("\n")
        return f"branch: {branch}\ncommit: {commit}\n"
    except Exception:
        return "unknown"
