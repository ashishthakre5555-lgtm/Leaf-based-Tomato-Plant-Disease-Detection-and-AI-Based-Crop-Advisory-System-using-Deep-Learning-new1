import json
from pathlib import Path
from torchvision import models
from torchvision.models import ResNet18_Weights
import torch.nn as nn

from torchvision import models
from torchvision.models import ResNet18_Weights
from torchvision.models import ResNet50_Weights 


# Base directory (same logic as your trains.py)
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Save paths
MODELS_DIR = PROJECT_ROOT / "models"
CLASSES_PATH = MODELS_DIR / "classes.json"
META_PATH = MODELS_DIR / "meta.json"


# ✅ Get model (ResNet-18 / ResNet-50)
def get_model(model_name):

    if model_name == "ResNet-18":
        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 10) 

    elif model_name == "ResNet-50":
        model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 10)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


# ✅ Save metadata (classes + model info)
def save_metadata(classes, model_name):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save class names
    with open(CLASSES_PATH, "w") as f:
        json.dump(classes, f)

    # Save model info
    meta = {
        "model_name": model_name,
        "num_classes": len(classes)
    }

    with open(META_PATH, "w") as f:
        json.dump(meta, f)


# ✅ Load metadata (for prediction phase later)
def load_metadata():
    with open(CLASSES_PATH) as f:
        classes = json.load(f)

    with open(META_PATH) as f:
        meta = json.load(f)

    return classes, meta