# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this fork is for

This is a clean snapshot of upstream `galilai-group/cjepa` — single-node only, `torchrun`-based, no scheduler integration. The active goal is to **port C-JEPA to Aurora (Intel Max Series / XPU / PBS)**, mirroring the structure of the existing Polaris port at `/flare/ModCon/ngetty/polaris_ref/cjepa`, and to bring throughput optimizations learned during the V-JEPA 2 Aurora port at `/flare/ModCon/ngetty/vjepa2` over to C-JEPA. The bar is the same as for V-JEPA 2: additive launcher (don't fork the trainer), train-parity vs Polaris, per-rank scaling efficiency measured against a clean baseline.

## Reference repos (read-only, outside this tree)

Siblings on this filesystem — cite, don't import.

- `/flare/ModCon/ngetty/polaris_ref/cjepa/` — C-JEPA with a **working Polaris multinode launcher**. This is the canonical reference for the shape of the port: `run_polaris_multinode.sh` wrapper, `scripts/prepare_runtime_config.py` for topology-aware config rewrites, `app/main_dist_polaris_{predictor,videosaur}.py` for login-node-builds-PBS / compute-node-runs-trainer split, `docs/MULTINODE_SETUP.md` for the run pattern. It also adds a `crcd` dataset trainer (`src/train/train_causalwm_from_crcd_slot.py`) and a `DATASET_TO_TRAINER` dispatch — pattern to replicate when adding new dataset trainers. **Do not copy file-by-file** — the launchers there are PBS+NCCL+CUDA; the Aurora launchers will need different env, bootstrap, and backend (see below).
- `/flare/ModCon/ngetty/vjepa2/` — V-JEPA 2 with the **freshly written Aurora port** (its own `CLAUDE.md` is authoritative for the Aurora-specific decisions and gotchas). Lift from it: XPU/`xccl` bootstrap pattern via `mpi4py` + tcp:// `init_method`, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, AWS-OFI-NCCL-equivalent decisions, PBS script generation for Aurora queues, parallel rsync staging to `/tmp/...`, Copper read-only cache option, and the measurement methodology for parity claims (drop first 50 iters, report steady-state median per-rank step/clip-rate, give per-GPU scaling vs 1n).
- `/flare/ModCon/ngetty/torchtune/` — Aurora CCL/launcher decision table in its `CLAUDE.md`. Cross-check any new env block (interactive vs multi-node differ in `CCL_PROCESS_LAUNCHER` / `CCL_ATL_TRANSPORT` / `ZE_AFFINITY_MASK` / `device_id`).
- `/flare/ModCon/ngetty/user-guides/docs/aurora/` — ALCF Aurora docs (queues `debug ≤2n×1h`, `debug-scaling 2–256n×1h`, `prod` is a routing queue), and `data-management/copper/copper.md` for the cooperative read-only cache.

## What this repo is

C-JEPA (Causal-JEPA) — object-centric world model that extends JEPA-style masked joint-embedding prediction from **image patches** to **object-level slots**. The non-causal transformer predictor `src/cjepa_predictor.py::MaskedSlotPredictor` consumes a history of slot tokens `(B, T, S, D)`, optionally masks M of the S slots per frame, and predicts both masked-history slots and future-frame slots via MSE.

## Environment

- Python 3.10, conda env `cjepa` (see `docs/ENV.md` for the full install recipe).
- Third-party libs under `src/third_party/` as editable installs at pinned commits: `stable-pretraining` @92b5841, `stable-worldmodel` @221ac82, `nerv` v0.1.0, plus `videosaur` and `slotformer`.
- Default cache dir is `~/.stable_worldmodel/` (override via `cache_dir=...` Hydra arg or `STABLEWM_HOME` env var); pre-extracted slot `.pkl` files and OC checkpoints live there.

**On Aurora**, do not create a new conda env — use `module load frameworks` to get the Intel-tuned PyTorch + IPEX + oneCCL stack, then install only missing pkgs to `--user`. This matches the V-JEPA 2 Aurora port.

**nerv compatibility shim:** before running any `slotformer` / `aloe` / SAVi code path, copy `src/custom_codes/misc.py` over `src/third_party/nerv/nerv/utils/misc.py` — vendored `nerv` pins `pytorch-lightning==0.8.*` while this repo runs `pytorch-lightning==2.6.*`. Forgetting this gives cryptic Lightning API errors.

## Run pattern (current — single-node only)

Every entry point expects `PYTHONPATH=$(pwd)` and is Hydra-configured — CLI overrides use `key=value` (escape `=` inside values with `\=`). DDP uses `torchrun --nproc_per_node=N`; slot-only trainers also work single-process. Convenience wrappers in `scripts/{clevrer,phyre,pusht}/` set `SLOTPATH` / `CKPT_PATH` / `OC_CKPT_PATH` env vars before calling the trainer — edit those before invoking.

The slot trainers' `setup_distributed()` (e.g. `src/train/train_causalwm_from_phyre_slot.py:32`) is a thin wrapper around env-var `RANK`/`WORLD_SIZE`/`LOCAL_RANK` + `dist.init_process_group(backend="nccl")` + `torch.cuda.set_device(local_rank)`. **This is the seam to extend** for Aurora — add `xccl`/`ccl` backend selection and XPU device pinning here, don't fork the trainer. (V-JEPA 2 made the same decision; the polaris_ref C-JEPA did not need to touch this because Polaris is still CUDA.)

## Two training paths (pick one)

1. **End-to-end (joint OC encoder + predictor)** — `src/train/train_causalwm.py` and `train_causalwm_savi.py`. Loads a pretrained OC checkpoint via `model.load_weights=...`, runs the full DINOv2 → SlotAttention → predictor stack on raw video. Config: `configs/config_train_causal.yaml`. Heavy; use when fine-tuning the slot extractor jointly.
2. **Predictor-only from pre-extracted slots** — `src/train/train_causalwm_from_{clevrer,phyre,pusht}_slot.py`. Loads a `.pkl` of `{split: {video_key: [T, S, D] slots}}` and trains only `MaskedSlotPredictor`. Configs: `configs/config_train_causal_{clevrer,phyre,pusht}_slot.yaml`. **This is the fast iteration path** — orders of magnitude cheaper than (1), and what `scripts/*/train_cjepa_from_slot.sh` use. Use whenever the OC backbone is fixed.

The action/proprio variants (`train_causalwm_AP_node*.py`, `dinowm_causal_AP_node.py`) add action and proprio embeddings, used for PushT control.

## Evaluation paths

- **PushT planning (control)** — `src/plan/run.py` (Hydra `src/plan/config.yaml`, solvers `cem`/`gd` in `src/plan/solver/`). Driven by `scripts/pusht/test_planning.sh`. The `POLICY` arg is the checkpoint name **with `_object.ckpt` stripped** — stable-worldmodel re-appends it.
- **CLEVRER VQA (ALOE)** — `src/aloe_train.py` (training) + `src/third_party/slotformer/clevrer_vqa/test_clevrer_vqa.py` (test). Driven by `scripts/clevrer/{train_aloe,test_aloe}.sh`. Requires the rollout slots from `scripts/clevrer/rollout_from_slot.sh` (which calls the predictor with `rollout.rollout_only=true`), **and** the nerv compatibility shim. Edit `src/third_party/slotformer/clevrer_vqa/configs/aloe_clevrer_params-rollout.py` (`gpu`, `lr`) before launching.
- **Probing** — `probing/{clevrer,phyre}/` for slot-level probes; `probing/example.sh` shows the arg shape.

## Slot rollout (CLEVRER VQA prerequisite)

CLEVRER VQA needs slots extended from 128 → 160 frames. After training the predictor, re-run `train_causalwm_from_clevrer_slot.py` with `rollout.rollout_only=true rollout.rollout_checkpoint=$CKPT`. The output filename encodes the predictor LR and `num_masked_slots`, so **those args at rollout time must match the trained checkpoint** — mismatching them silently writes the wrong filename and downstream VQA picks up the wrong slots.

## Where things live

- `src/cjepa_predictor.py` — the `MaskedSlotPredictor` (non-causal transformer, learnable mask token, time pos-embed, ID anchor projector). Core contribution; instantiated by both training paths.
- `src/world_models/dinowm_causal{,_AP_node,_savi}.py` — full encoder + slot-attention + predictor wrappers used by end-to-end trainers. `_AP_node` adds action/proprio for PushT; `_savi` swaps VideoSAUR for SAVi.
- `src/custom_codes/` — `custom_dataset.py` (CLEVRER raw-video dataset for end-to-end training), `hungarian.py` (slot-permutation matching used by planning), `misc.py` (the nerv shim).
- `dataset/` — one-time scripts to download/reformat raw video and build webdataset shards. **Paths are hard-coded near the top of each file**; edit before running rather than passing args.
- `configs/` — Hydra configs; one per dataset / training mode.

## Working on the Aurora port

Concrete guidance from the V-JEPA 2 Aurora port and the Polaris C-JEPA port. When adding Aurora support, **mirror the polaris_ref layout** (`run_aurora_multinode.sh`, `scripts/prepare_runtime_config.py` already exists there and is largely reusable, `app/main_dist_aurora_{predictor,videosaur}.py`), with the V-JEPA 2 Aurora-specific deltas baked in:

1. **Don't fork the trainers in `src/train/`.** Touch `setup_distributed()` (and add `xccl`/`ccl` backend selection + XPU device pinning); add a launcher under `app/`; leave the per-dataset slot trainers alone. The polaris_ref repo never had to touch the trainers either.
2. **XPU bootstrap differs from CUDA.** Use `mpi4py` to broadcast `MASTER_ADDR` before `init_process_group(backend="xccl" or "ccl", init_method="tcp://...")`. Pick `xccl` when `torch.distributed.is_xccl_available()`, else fall back to `ccl` (requires `import oneccl_bindings_for_pytorch`). Pin XPU device **before** `init_process_group` (per-rank `torch.xpu.set_device(local_rank)`).
3. **No `device_id` argument to `init_process_group` on XPU multi-node** (it hangs DataLoader workers). Single-node interactive is the only safe place for `device_id=xpu:LOCAL_RANK`. See the torchtune CLAUDE.md decision table.
4. **`ZE_FLAT_DEVICE_HIERARCHY=FLAT`** is required for 12 tiles/node addressing on Aurora.
5. **`torch.compile` is not currently viable on XPU.** Don't add IPEX `torch.compile(backend="ipex")` paths.
6. **`torch.multiprocessing.set_sharing_strategy('file_system')` + `MP_SOCKET_DIR=/tmp`** preambles are real fixes for Aurora multi-worker DataLoader issues — keep them at the top of the trainer entry points if the existing `num_workers=8`+ runs hang.
7. **`glob.glob()` hangs on dfuse/DAOS mounts.** Audit any new loader code; the existing slot `.pkl` path is fine.
8. **Data staging:** the V-JEPA 2 Aurora port has two patterns — parallel `rsync` to `/tmp/<repo>_data/...` per node, or Copper (`module load copper`) read-only cache. For C-JEPA, the predictor-only path reads a single ~1GB slot `.pkl` and is not worth staging (polaris_ref makes this call explicitly). End-to-end and VideoSAUR (webdataset shards) are the candidates for rsync. Copper is the production recommendation for Python imports.
9. **Aurora queues.** No `debug-scaling` like Polaris. `-q debug` ≤2 nodes × 1h, `-q debug-scaling` 2–256n × 1h, `-q prod` (routing queue → small/medium/large). Always submit `prod` to the routing queue, not the execution queues.
10. **CRCD dataset trainer is missing here.** The polaris_ref tree adds `src/train/train_causalwm_from_crcd_slot.py` + config + script + `DATASET_TO_TRAINER` entry. If a CRCD-on-Aurora run is needed, port that whole strand over from polaris_ref before launching.
11. **Throughput parity:** predictor-only training is the only fair comparison vs V-JEPA's encoder-included training; flag this distinction when reporting numbers. Use the V-JEPA 2 measurement methodology (drop first 50 iters, steady-state median per-rank iter time + clips/sec/GPU, per-GPU scaling number vs 1n). The polaris_ref repo doesn't yet have `PhaseTimer`-equivalent CSV logging — consider adding one mirrored on V-JEPA 2's `src/utils/logging.py:PhaseTimer` so analysis tooling can be shared.

## Things that have bitten before

- Forgetting the nerv `misc.py` shim before VQA / SAVi runs → cryptic pytorch-lightning API errors.
- `PYTHONPATH=$(pwd)` missing → `ModuleNotFoundError: src` or `videosaur`.
- Rollout LR / mask args not matching the trained checkpoint → silently wrong output filename, downstream VQA loads the wrong slots.
- `model.load_weights` paths with `=` in them need `\=` escaping under Hydra.
- The pre-extracted slot pkls are large; default `~/.stable_worldmodel/` may not be where you want them on `flare` — set `cache_dir` explicitly.
- VideoSAUR multinode enforces `num_workers <= floor(num_shards / num_nodes)` — reshard if scaling out (see polaris_ref's `dataset/crcd/reshard.sh` for the pattern).

## Out-of-scope without explicit ask

- Don't rename `src/train/train_causalwm_*` or the Hydra config keys — the polaris_ref `DATASET_TO_TRAINER` dispatch and the existing wrapper scripts depend on them.
- Don't merge launcher logic into the trainer files; keep it in `app/main_dist_*.py` so upstream cherry-picks stay clean.
- Don't touch `src/third_party/` vendored repos other than the `nerv/misc.py` shim — they're pinned for reproducibility.
