from pathlib import Path

import hydra
# stable_pretraining / stable_worldmodel are only used inside _run_impl for
# `swm.data.utils.get_cache_dir()` as a fallback when cfg.cache_dir is None.
# Import lazily so users with cache_dir set in the config don't need the
# stable_* stack (heavy install on Aurora, and not vendored in this fork).
try:
    import stable_pretraining as spt  # noqa: F401
except ImportError:
    spt = None
try:
    import stable_worldmodel as swm
except ImportError:
    swm = None
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from loguru import logger as logging
from omegaconf import OmegaConf
from torch.nn import functional as F
from tqdm import tqdm
import wandb
from src.cjepa_predictor import MaskedSlotPredictor
from src.utils.distributed import _get_pmi_env, destroy_distributed, init_distributed
from src.utils.logging import CSVLogger, PhaseTimer

import pickle as pkl
import numpy as np

import os


DINO_PATCH_SIZE = 14  # DINO encoder uses 14x14 patches


def setup_distributed():
    """Init dist via the shared helper (handles torchrun, PMI/PALS, SLURM, XPU/CUDA backend).

    Returns (is_ddp, rank, world_size, local_rank, device_index). device_index
    is the index for torch.{xpu,cuda}.set_device / DDP device_ids:
      - Aurora (XPU + PMI): ZE_AFFINITY_MASK pins one tile per rank, so
        torch.xpu sees one device at index 0.
      - Polaris (CUDA + PMI): CUDA_VISIBLE_DEVICES pins one GPU per rank,
        so torch.cuda sees one device at index 0.
      - torchrun (all devices visible): use local_rank.
    """
    world_size, rank = init_distributed()
    is_ddp = world_size > 1
    local_rank_env = os.environ.get("LOCAL_RANK") or _get_pmi_env("LOCAL_RANK")
    local_rank = int(local_rank_env) if local_rank_env is not None else 0
    device_index = 0
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        device_index = 0  # ZE_AFFINITY_MASK already narrowed visibility
    elif torch.cuda.is_available():
        device_index = 0 if torch.cuda.device_count() == 1 else local_rank
        torch.cuda.set_device(device_index)
    return is_ddp, rank, world_size, local_rank, device_index


def cleanup_distributed():
    destroy_distributed()


def is_main_process(rank):
    """Check if current process is the main process."""
    return rank == 0


class CrcdSlotDataset(torch.utils.data.Dataset):
    """
    Dataset for pre-extracted slot embeddings from CRCD surgery videos.

    Args:
        data: Dict mapping video names to slot tensors, e.g., {'clip_0.mp4': slots, ...}
              where each slots tensor has shape [num_frames, num_slots, slot_dim]
        split: 'train' or 'val'
    """
    def __init__(self, data, split, history_size, num_preds, frameskip=1):
        super().__init__()
        self.data = data
        self.split = split
        self.history_size = history_size
        self.num_preds = num_preds
        self.frameskip = frameskip

        self.num_steps = history_size + num_preds
        self.clip_len = self.frameskip * self.num_steps

        self.video_keys = list(self.data.keys())
        self.samples = []

        for video_key in self.video_keys:
            slots = self.data[video_key]
            num_frames = slots.shape[0]
            num_valid_starts = max(0, num_frames - self.clip_len + 1)
            for start in range(num_valid_starts):
                self.samples.append((video_key, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_key, start_frame = self.samples[idx]
        slots = self.data[video_key]
        end_frame = start_frame + self.clip_len
        clip_slots = slots[start_frame:end_frame:self.frameskip]
        if not isinstance(clip_slots, torch.Tensor):
            clip_slots = torch.tensor(clip_slots, dtype=torch.float32)
        return {"embed": clip_slots}


# ============================================================================
# Data Setup
# ============================================================================
def get_data(cfg, is_ddp, world_size, rank):

    with open(cfg.embedding_dir, "rb") as f:
        data = pkl.load(f)

    train_dataset = CrcdSlotDataset(
        data=data["train"],
        split="train",
        history_size=cfg.dinowm.history_size,
        num_preds=cfg.dinowm.num_preds,
        frameskip=cfg.frameskip
    )

    val_dataset = CrcdSlotDataset(
        data=data["val"],
        split="val",
        history_size=cfg.dinowm.history_size,
        num_preds=cfg.dinowm.num_preds,
        frameskip=cfg.frameskip
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, data, train_sampler


# ============================================================================
# Model Architecture
# ============================================================================
def get_world_model(cfg):
    """Build world model: masked slot predictor."""

    return MaskedSlotPredictor(
        num_slots=cfg.videosaur.NUM_SLOTS,
        slot_dim=cfg.videosaur.SLOT_DIM,
        history_frames=cfg.dinowm.history_size,
        pred_frames=cfg.dinowm.num_preds,
        num_masked_slots=cfg.get("num_masked_slots", 2),
        seed=cfg.seed,
        depth=cfg.predictor.get("depth", 6),
        heads=cfg.predictor.get("heads", 16),
        dim_head=cfg.predictor.get("dim_head", 64),
        mlp_dim=cfg.predictor.get("mlp_dim", 2048),
        dropout=cfg.predictor.get("dropout", 0.1),
    )


# ============================================================================
# Training Setup
# ============================================================================
def setup_wandb(cfg, rank):
    """Setup wandb logger (only on main process)."""
    if not cfg.wandb.enable or not is_main_process(rank):
        return None

    wandb_run_id = cfg.wandb.get("run_id", None)
    wandb.init(
        name=cfg.wandb.get("name", "causalwm_from_slot"),
        project=cfg.wandb.project,
        entity=cfg.wandb.get("entity", None),
        resume="allow" if wandb_run_id else None,
        id=wandb_run_id,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    return wandb


def compute_loss(predictor, batch, cfg, device, inference=False):
    """Compute loss for a batch."""
    embed = batch["embed"].to(device)  # (B, T, S, D)

    history = embed[:, :cfg.dinowm.history_size, :, :]
    target = embed[:, cfg.dinowm.history_size:cfg.dinowm.history_size + cfg.dinowm.num_preds, :, :]

    if inference:
        pred_output = predictor.inference(history)
        loss_future = F.mse_loss(pred_output, target.detach())

        losses = {}
        losses["loss_future"] = loss_future

        loss_masked_history = torch.tensor(0.0, device=device)
        losses["loss_masked_history"] = loss_masked_history

        total_loss = loss_masked_history + loss_future
        losses["loss"] = total_loss

    else:
        pred_output = predictor(history)
        pred_embedding, mask_indices = pred_output

        pred_history = pred_embedding[:, :cfg.dinowm.history_size, :, :]
        pred_future = pred_embedding[:, cfg.dinowm.history_size:cfg.dinowm.history_size + cfg.dinowm.num_preds, :, :]

        losses = {}

        if len(mask_indices) > 0:
            loss_masked_history = F.mse_loss(
                pred_history[:, :, mask_indices, :],
                history[:, :, mask_indices, :].detach()
            )
            losses["loss_masked_history"] = loss_masked_history
        else:
            loss_masked_history = torch.tensor(0.0, device=device)
            losses["loss_masked_history"] = loss_masked_history

        loss_future = F.mse_loss(pred_future, target.detach())
        losses["loss_future"] = loss_future

        total_loss = loss_masked_history + loss_future
        losses["loss"] = total_loss

    return losses


@torch.no_grad()
def validate(predictor, val_loader, cfg, device, world_size):
    """Run validation and return average loss."""
    predictor.eval()
    total_loss = 0.0
    total_loss_future = 0.0
    total_loss_masked = 0.0
    num_batches = 0

    for batch in val_loader:
        losses = compute_loss(predictor, batch, cfg, device, inference=True)
        total_loss += losses["loss"].item()
        total_loss_future += losses["loss_future"].item()
        total_loss_masked += losses["loss_masked_history"].item()
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_loss_future = total_loss_future / max(num_batches, 1)
    avg_loss_masked = total_loss_masked / max(num_batches, 1)

    if world_size > 1:
        loss_tensor = torch.tensor([avg_loss, avg_loss_future, avg_loss_masked, num_batches], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss = loss_tensor[0].item() / world_size
        avg_loss_future = loss_tensor[1].item() / world_size
        avg_loss_masked = loss_tensor[2].item() / world_size

    return {
        "val/loss": avg_loss,
        "val/loss_future": avg_loss_future,
        "val/loss_masked_history": avg_loss_masked,
    }


# ============================================================================
# Main Entry Point
# ============================================================================
def _run_impl(cfg):
    """Run training of predictor on CRCD surgery slots. Hydra-independent so
    the multinode launcher can call it directly with a preloaded OmegaConf."""

    is_ddp, rank, world_size, local_rank, device_index = setup_distributed()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device(f"xpu:{device_index}")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{device_index}")
    else:
        device = torch.device("cpu")

    if is_main_process(rank):
        logging.info(f"DDP: {is_ddp}, Rank: {rank}, World Size: {world_size}, Device: {device}")

    if cfg.cache_dir is None:
        if swm is None:
            raise RuntimeError(
                "cfg.cache_dir is None but stable_worldmodel is not installed; "
                "set cache_dir explicitly in the config or install stable_worldmodel."
            )
        cache_dir = swm.data.utils.get_cache_dir()
    else:
        cache_dir = cfg.cache_dir
    # Ensure the checkpoint dir exists (the launcher may rewrite this to a
    # topology-suffixed path that hasn't been created yet). Only rank 0
    # creates, then a barrier so other ranks find it.
    if is_main_process(rank):
        os.makedirs(cache_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    wandb_logger = setup_wandb(cfg, rank)

    train_loader, val_loader, data, train_sampler = get_data(cfg, is_ddp, world_size, rank)

    if is_main_process(rank):
        logging.info(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    predictor = get_world_model(cfg).to(device)

    if is_ddp:
        predictor = torch.nn.parallel.DistributedDataParallel(
            predictor, device_ids=[device_index], output_device=device_index
        )

    model_params = predictor.module.parameters() if is_ddp else predictor.parameters()
    optimizer = torch.optim.AdamW(model_params, lr=cfg.predictor_lr)

    log_every_n_epochs = cfg.get("log_every_n_epochs", 1)
    global_step = 0

    # Per-rank PhaseTimer CSV: rows are (epoch, global_step, fwd_ms, bwd_ms,
    # opt_ms, iter_ms). Disabled via cfg.phase_timer=false. log_r{rank}.csv lives
    # alongside the checkpoints in cache_dir so analyzers can find it.
    phase_timer_enabled = cfg.get("phase_timer", True)
    phase_csv = None
    if phase_timer_enabled:
        phase_csv_path = os.path.join(cache_dir, f"log_r{rank}.csv")
        phase_csv = CSVLogger(
            phase_csv_path,
            ("%d", "epoch"), ("%d", "global_step"),
            ("%.3f", "fwd_ms"), ("%.3f", "bwd_ms"),
            ("%.3f", "opt_ms"), ("%.3f", "iter_ms"),
            mode="w",
        )
    timer = PhaseTimer(enabled=phase_timer_enabled)

    for epoch in range(cfg.trainer.max_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        predictor.train()
        epoch_loss = 0.0
        epoch_loss_future = 0.0
        epoch_loss_masked = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not is_main_process(rank))
        for batch in pbar:
            optimizer.zero_grad()

            timer.reset()
            timer.mark("start")

            losses = compute_loss(
                predictor.module if is_ddp else predictor,
                batch, cfg, device
            )
            timer.mark("after_fwd")

            losses["loss"].backward()
            timer.mark("after_bwd")

            optimizer.step()
            timer.mark("after_opt")

            if phase_csv is not None:
                phases = timer.to_dict()
                fwd_ms = phases.get("start->after_fwd", 0.0)
                bwd_ms = phases.get("after_fwd->after_bwd", 0.0)
                opt_ms = phases.get("after_bwd->after_opt", 0.0)
                iter_ms = fwd_ms + bwd_ms + opt_ms
                phase_csv.log(epoch + 1, global_step, fwd_ms, bwd_ms, opt_ms, iter_ms)

            epoch_loss += losses["loss"].item()
            epoch_loss_future += losses["loss_future"].item()
            epoch_loss_masked += losses["loss_masked_history"].item()
            num_batches += 1
            global_step += 1

            pbar.set_postfix({
                "loss": f"{losses['loss'].item():.4f}",
                "future": f"{losses['loss_future'].item():.4f}",
            })

            if wandb_logger is not None and global_step % cfg.get("log_every_n_steps", 10) == 0:
                wandb_logger.log({
                    "train/loss": losses["loss"].item(),
                    "train/loss_future": losses["loss_future"].item(),
                    "train/loss_masked_history": losses["loss_masked_history"].item(),
                    "train/step": global_step,
                    "train/epoch": epoch,
                })

        avg_train_loss = epoch_loss / max(num_batches, 1)
        avg_train_loss_future = epoch_loss_future / max(num_batches, 1)
        avg_train_loss_masked = epoch_loss_masked / max(num_batches, 1)

        if is_main_process(rank):
            logging.info(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Future: {avg_train_loss_future:.4f}, Masked: {avg_train_loss_masked:.4f}")

        if (epoch + 1) % log_every_n_epochs == 0:
            val_metrics = validate(
                predictor.module if is_ddp else predictor,
                val_loader, cfg, device, world_size
            )

            if is_main_process(rank):
                logging.info(f"Epoch {epoch+1}: Val Loss: {val_metrics['val/loss']:.4f}")

                if wandb_logger is not None:
                    wandb_logger.log({
                        **val_metrics,
                        "train/epoch_loss": avg_train_loss,
                        "train/epoch_loss_future": avg_train_loss_future,
                        "train/epoch_loss_masked_history": avg_train_loss_masked,
                        "epoch": epoch + 1,
                    })

        if is_main_process(rank):
            checkpoint_path = os.path.join(cache_dir, f"{cfg.output_model_name}_epoch_{epoch+1}_predictor.ckpt")
            state_dict = predictor.module.state_dict() if is_ddp else predictor.state_dict()
            torch.save(state_dict, checkpoint_path)
            logging.info(f"Saved checkpoint to {checkpoint_path}")

    if is_main_process(rank):
        final_path = os.path.join(cache_dir, f"{cfg.output_model_name}_final_predictor.ckpt")
        state_dict = predictor.module.state_dict() if is_ddp else predictor.state_dict()
        torch.save(state_dict, final_path)
        logging.info(f"Saved final model to {final_path}")

    if wandb_logger is not None:
        wandb.finish()

    cleanup_distributed()


@hydra.main(version_base=None, config_path="../../configs", config_name="config_train_causal_crcd_slot")
def run(cfg):
    _run_impl(cfg)


if __name__ == "__main__":
    run()
