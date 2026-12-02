"""Environment-aware filesystem paths for Kaggle, Colab, and local execution."""

import os
from pathlib import Path

ON_KAGGLE = os.path.exists("/kaggle")
ON_COLAB = os.path.exists("/content/drive")

REPO_ROOT = Path(__file__).resolve().parent.parent

if "KGRAG_DATA_DIR" in os.environ:
    ROOT = str(REPO_ROOT)
    DATA = os.environ["KGRAG_DATA_DIR"]
elif ON_KAGGLE:
    ROOT = "/kaggle/working"
    DATA = "/kaggle/working/kgrag_data"
elif ON_COLAB:
    ROOT = "/content"
    DATA = "/content/drive/MyDrive/kgrag_data"
else:
    ROOT = str(REPO_ROOT)
    DATA = str(REPO_ROOT / "data")

DATASETS = os.path.join(DATA, "datasets")
CACHE = os.path.join(DATA, "cache")
INDEXES = os.path.join(DATA, "indexes")
CHECKPOINTS = os.path.join(DATA, "checkpoints")
GENERATED = os.path.join(DATA, "generated")
RESULTS = os.path.join(DATA, "results")

for _path in [DATASETS, CACHE, INDEXES, CHECKPOINTS, GENERATED, RESULTS]:
    os.makedirs(_path, exist_ok=True)


def default_webqsp_db() -> str:
    """Return the WebQSP SQLite database path."""
    return os.environ.get("KGRAG_WEBQSP_DB", os.path.join(DATASETS, "webqsp.db"))
