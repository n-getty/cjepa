"""Minimal SlotFormerParams stub for extract_videosaur.py on CRCD.

The extractor only reads `params.dataset` (used for log messages and the
implicit assumption that <dataset>_{train,val,test}/videos/*.mp4 dirs exist
under --data_root). Avoid the nerv.training.BaseParams dep since nerv isn't
on PYTHONPATH on Aurora unless the lightning-shim hack is applied.
"""


class SlotFormerParams:
    dataset = "crcd"
    # Extractor only reads .dataset; everything else is left for future hooks.
