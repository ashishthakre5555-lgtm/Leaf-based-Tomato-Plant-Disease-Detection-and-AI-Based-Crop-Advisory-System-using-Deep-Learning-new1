import torch
from torchvision import models

# Hardcoded class names (replace with your actual classes)
CLASSES = ["healthy", "early_blight", "late_blight", "leaf_mold"]

def load_model():
    """
    Returns a fresh ResNet18 model for tomato leaf disease classification.
    No checkpoint is loaded; uses pretrained ImageNet weights.
    """
    num_classes = len(CLASSES)

    # Create a ResNet18 model pretrained on ImageNet
    model = models.resnet18(weights="IMAGENET1K_V1")  # PyTorch 2.0+ syntax
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    # Set to evaluation mode
    model.eval()

    return model, CLASSES