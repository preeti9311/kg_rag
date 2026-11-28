
import os

ON_KAGGLE = os.path.exists("/kaggle")
ON_COLAB = os.path.exists("/content/drive")

if ON_KAGGLE:
    ROOT = "/kaggle/working"
    DATA = "/kaggle/working/kgrag_data"
else:
    ROOT = "/content"
    DATA = "/content/drive/MyDrive/kgrag_data"

DATASETS = os.path.join(DATA, "datasets")
CACHE = os.path.join(DATA, "cache")
INDEXES = os.path.join(DATA, "indexes")
CHECKPOINTS = os.path.join(DATA, "checkpoints")
GENERATED = os.path.join(DATA, "generated")
RESULTS = os.path.join(DATA, "results")

for path in [DATASETS, CACHE, INDEXES, CHECKPOINTS, GENERATED, RESULTS]:
    os.makedirs(path, exist_ok=True)
    
