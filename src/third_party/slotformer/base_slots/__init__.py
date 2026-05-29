# Aurora port: the sibling datasets/models/method imports pull in nerv +
# torchcodec transitively (via clevrer.py / physion.py / etc.). The extractor
# we run here (extract_videosaur.py) doesn't actually need any of them — it
# globs <data_root>/<dataset>_{train,val}/videos/*.mp4 directly. Guard the
# imports so a missing optional dep doesn't prevent the extractor from loading.
try:
    from .datasets import build_dataset  # noqa: F401
except Exception:
    build_dataset = None

try:
    from .models import build_model  # noqa: F401
except Exception:
    build_model = None

try:
    from .method import build_method  # noqa: F401
except Exception:
    build_method = None
