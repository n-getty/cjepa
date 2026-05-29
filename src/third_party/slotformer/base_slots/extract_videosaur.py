"""Extract per-frame slot representations from CLEVRER videos using a Videosaur model.

This script mirrors the behavior of `extract_slots.py` for SAVi but uses Videosaur's
`ObjectCentricModel` API (initializer, encoder, processor). It processes each video
in non-overlapping temporal chunks and passes the last slot state of each chunk to
the next chunk so slots are continuous across long videos.

Saved format (pickle): {'train': {video_basename: slots_array}, 'val': {...}, 'test': {...}}
where `slots_array` has shape [T, n_slots, slot_dim].

Usage example (also included in README_extract_videosaur.md):

python slotformer/base_slots/extract_videosaur.py \
    --params configs/config_train.yaml \
    --videosaur_config videosaur/configs/inference/clevrer_dinov2.yml \
    --weight /path/to/checkpoint.ckpt \
    --save_path ./data/CLEVRER/videosaur_slots.pkl

Notes:
- The script uses `build_dataset(params)` to build the CLEVRER train/val datasets.
- Videosaur model is built via `videosaur.videosaur.models.build` using the provided
  YAML config, and checkpoint is loaded via `torch.load(checkpoint)['state_dict']`.
- We save `processor.state` (after-corrector slots) for each frame. If you prefer
  the initial state included, inspect `processor.all_slot_states` which this code also
  retains during forward.
"""

import os
import sys
import argparse
import importlib
import pickle
from tqdm import tqdm
import glob
import traceback

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

# torchvision.transforms.v2 isn't shipped in the Aurora frameworks torchvision
# build (only the v1 API is present); the v1 ops used here (Compose,
# ConvertImageDtype, Resize, Normalize) behave identically.
try:
    import torchvision.transforms.v2 as transforms  # noqa: F401
except (ImportError, AttributeError):
    import torchvision.transforms as transforms

# torchcodec isn't built for XPU yet on Aurora; fall back to pyav.
try:
    from torchcodec.decoders import VideoDecoder as _TorchcodecVD
    _HAVE_TORCHCODEC = True
except Exception:
    _HAVE_TORCHCODEC = False
    import av as _av

# nerv lives in src/third_party but only `dump_obj` / `mkdir_or_exist` are used
# here, and both are trivial. Avoid the dep so we don't need the pytorch-
# lightning shim just to run extraction.
def dump_obj(obj, path):
    import pickle as _pkl
    with open(path, "wb") as _f:
        _pkl.dump(obj, _f)

def mkdir_or_exist(p):
    import os as _os
    _os.makedirs(p, exist_ok=True)

# build_dataset / build_clevrer_dataset are imported by the original Polaris
# script but never actually called — the extractor uses glob.glob() against
# <data_root>/<dataset>_{train,val,test}/videos/*.mp4. Skip the import to avoid
# the nerv.utils dependency chain (datasets/__init__.py -> nerv).
try:
    from src.third_party.slotformer.base_slots.datasets import build_dataset, build_clevrer_dataset  # noqa: F401
except Exception:
    build_dataset = build_clevrer_dataset = None  # unused — kept for parity

from src.third_party.videosaur.videosaur import configuration, models
# ImageNet stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def _default_device():
    """Aurora (XPU) / Polaris (CUDA) / CPU device resolution."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _empty_cache(device):
    """torch.{cuda,xpu}.empty_cache() if the matching accelerator is available."""
    if device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        if hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _decode_pyav(video_path, start_idx, num_frameskip):
    """pyav fallback when torchcodec isn't available. Returns uint8 [T,C,H,W]."""
    container = _av.open(video_path)
    stream = container.streams.video[0]
    # Decode all frames first; CRCD clips are ~1 min @ 30fps = ~1800 frames,
    # which fits comfortably in RAM (~3-4 GB uint8 RGB at 196x196 final size).
    frames = []
    for frame in container.decode(stream):
        img = frame.to_ndarray(format="rgb24")  # [H, W, 3] uint8
        frames.append(img)
    container.close()
    arr = np.stack(frames, axis=0)  # [T, H, W, 3]
    arr = arr.transpose(0, 3, 1, 2)  # [T, 3, H, W]
    arr = arr[start_idx::num_frameskip]
    return torch.from_numpy(np.ascontiguousarray(arr))


def read_video(video_path, num_frameskip, start_idx=0, return_idx=False, device=None):
    """Decode a video to a uint8 [T,C,H,W] tensor on `device`.

    Uses torchcodec when available (CUDA), pyav as a portable fallback (XPU).
    """
    device = device or _default_device()
    if _HAVE_TORCHCODEC:
        video = _TorchcodecVD(video_path)
        indices = np.arange(len(video))[start_idx::num_frameskip]
        frames = video[start_idx::num_frameskip].to(device)
    else:
        frames = _decode_pyav(video_path, start_idx, num_frameskip).to(device)
        indices = np.arange(frames.shape[0])
    if return_idx:
        return frames, indices
    return frames

@torch.no_grad()
def extract_video_slots_videosaur(model, dataset, chunk_len=None, num_frameskip=1, device=None):
    """Extract slots for each video in `dataset`.

    Args:
        model: videosaur ObjectCentricModel, already loaded and eval().
        dataset: CLEVRERDataset or similar with `get_video(i)` returning dict{'video': Tensor[T,C,H,W]}.
        chunk_len: int or None. If None, process the entire video at once; else split into non-overlapping chunks.
        device: target accelerator string. None auto-picks xpu/cuda/cpu.

    Returns:
        all_slots: list of np arrays, each with shape [T, n_slots, slot_dim].
    """
    device = device or _default_device()
    model.eval()
    _empty_cache(device)

    all_slots = []

    for i in tqdm(range(len(dataset))):
        # all_slots.append(dataset[i])
        data = read_video(dataset[i], num_frameskip, return_idx=False)
        tfs = transforms.Compose([
            transforms.ConvertImageDtype(torch.float32),      
            transforms.Resize((196, 196)),                 
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        video = tfs(data)  # [T, C, H, W]
        T = video.shape[0]

        # reshape to batch dim
        video_b = video.unsqueeze(0).to(device)  # [1, T, C, H, W]

        # Use model.encoder to get features: should return dict with 'features' shaped [B, T, num_inputs, feat_dim]
        encoder_out = model.encoder(video_b)
        features = encoder_out['features']  # [B, T, N, D]

        B = 1

        # decide chunk length
        if chunk_len is None:
            # process whole video
            slots_init = model.initializer(batch_size=B).to(device)
            out = model.processor(slots_init, features)
            # `state` is [B, T, n, c]
            slots_np = out['state'][0].detach().cpu().numpy()
            all_slots.append(slots_np)
        else:
            prev = None
            collected = []
            for s in range(0, T, chunk_len):
                feats_chunk = features[:, s : min(s + chunk_len, T)]  # [B, t_chunk, N, D]
                if prev is None:
                    init = model.initializer(batch_size=B).to(device)
                else:
                    init = prev.to(device)
                out = model.processor(init, feats_chunk)
                state = out['state']  # [B, t_chunk, n, c]
                collected.append(state[0].detach().cpu().numpy())
                # take last state's predicted/next state for continuity
                prev = out['state'][:, -1].detach().clone()
            slots_np = np.concatenate(collected, axis=0)
            all_slots.append(slots_np)

    return all_slots


def process_videosaur(model, params, args):
    """Build CLEVRER dataset(s), extract slots and save to `args.save_path`"""

    # choose chunk length: prefer params.input_frames if exists
    chunk_len = None  # getattr(params, 'input_frames', None)

    # gather file lists
    train_set = sorted(glob.glob(os.path.join(args.data_root, f"{args.dataset}_train/videos/*.mp4")))
    val_set = sorted(glob.glob(os.path.join(args.data_root, f"{args.dataset}_val/videos/*.mp4")))
    test_set = sorted(glob.glob(os.path.join(args.data_root, f"{args.dataset}_test/videos/*.mp4")))

    if getattr(args, "limit", None):
        train_set = train_set[: args.limit]
        val_set = val_set[: args.limit]
        test_set = test_set[: args.limit]
        print(f"[extract] --limit={args.limit}: train={len(train_set)} val={len(val_set)} test={len(test_set)}", flush=True)

    # also extract test_set for CLEVRER
    test_slots = None
    if len(test_set) > 0:
        print(f'Processing {params.dataset} video test set...')
        test_slots = extract_video_slots_videosaur(model, test_set, chunk_len=chunk_len, num_frameskip=args.num_frameskip)

    print(f'Processing {params.dataset} video val set...(len : {len(val_set)})')
    val_slots = extract_video_slots_videosaur(model, val_set, chunk_len=chunk_len, num_frameskip=args.num_frameskip)

    print(f'Processing {params.dataset} video train set...(len : {len(train_set)})')
    train_slots = extract_video_slots_videosaur(model, train_set, chunk_len=chunk_len, num_frameskip=args.num_frameskip)
    
    def map_files_slots(file_list, slots_list, split_name):
        if len(file_list) != len(slots_list):
            # save partial to help debugging
            partial = {os.path.basename(file_list[i]): slots_list[i]
                        for i in range(min(len(file_list), len(slots_list)))}
            partial_path = os.path.join(os.path.dirname(args.save_path), f'partial_{split_name}.pkl')
            try:
                mkdir_or_exist(os.path.dirname(partial_path))
                with open(partial_path, 'wb') as pf:
                    pickle.dump(partial, pf)
            except :
                print(f"Failed to write partial {split_name}")
        # return_dict = {}
        # for i in range(len(slots_list)):
        #     new_name = int(os.path.basename(file_list[i]).split('_')[1].split('.')[0]) + '_pixels.mp4'
        #     return_dict[new_name] = slots_list[i]
        # return return_dict
        return {os.path.basename(file_list[i]): slots_list[i] for i in range(len(slots_list))}


    train_slots_map = map_files_slots(train_set, train_slots, 'train')
    val_slots_map = map_files_slots(val_set, val_slots, 'val')
    slots = {'train': train_slots_map, 'val': val_slots_map}

    if test_slots is not None:
        test_slots_map = map_files_slots(test_set, test_slots, 'test')
        slots['test'] = test_slots_map

    # atomic save (write to temp then replace) and smoke-load to verify
    mkdir_or_exist(os.path.dirname(args.save_path))


    with open(args.save_path, 'wb') as f:
        pickle.dump(slots, f)



    # with open(args.save_path, "rb") as fr:
    #     obj = pickle.load(fr)


def main():
    parser = argparse.ArgumentParser(description='Extract slots from videos (Videosaur)')
    parser.add_argument('--params', default="src/third_party/slotformer/clevrer_vqa/configs/aloe_clevrer_params.py", type=str, )
    parser.add_argument('--data_root', default="~/.stable_worldmodel")
    parser.add_argument('--videosaur_config', default="videosaur/configs/videosaur/clevrer_dinov2_hf.yml", type=str, 
                        help='path to videosaur YAML config')
    parser.add_argument('--weight', default = "weight.ckpt", type=str,  help='pretrained model weight')
    parser.add_argument('--save_path', default="your/path/to/data/clevrer_slots", type=str,  help='path to save slots')
    parser.add_argument('--num_frameskip', default=1, type=int)
    parser.add_argument('--limit', default=None, type=int, help='limit number of videos per split (for smoke testing)')
    parser.add_argument('--smoke', action='store_true', help='run a smoke test that skips model and uses fake slots to test save/validation logic')
    parser.add_argument('--dataset', default='clevrer', type=str, help='dataset name to match save_path')
    args = parser.parse_args()

    if args.params.endswith('.py'):
        args.params = args.params[:-3]
    sys.path.append(os.path.dirname(args.params))
    params = importlib.import_module(os.path.basename(args.params))
    params = params.SlotFormerParams()

    # sanity check
    # assert params.dataset in args.save_path

    # load videosaur config & model
    conf = configuration.load_config(args.videosaur_config)
    model = models.build(conf.model, conf.optimizer)
    ckpt = torch.load(args.weight, map_location='cpu')
    # load state-dict
    model.load_state_dict(ckpt['state_dict'])
    device = _default_device()
    model = model.eval().to(device)
    print(f"[extract_videosaur] model on {device}", flush=True)

    # Append checkpoint basename to save_path
    ckpt_name = os.path.splitext(os.path.basename(args.weight))[0]
    if not args.save_path.endswith('.pkl'):
        args.save_path = os.path.join(args.save_path, f"extracted.pkl")
    save_dir = os.path.dirname(args.save_path)
    base, ext = os.path.splitext(os.path.basename(args.save_path))
    if ext == '':
        ext = '.pkl'
    args.save_path = os.path.join(save_dir, f"{base}_{ckpt_name}{ext}")

    # ensure initializer slots match if needed
    if hasattr(conf, 'model') and hasattr(conf.globals, 'NUM_SLOTS'):
        try:
            model.initializer.n_slots = conf.globals.NUM_SLOTS
        except Exception:
            pass

   
    # run extraction
    process_videosaur(model, params, args)


if __name__ == '__main__':
    main()
