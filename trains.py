import streamlit as st
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import json, os
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

criterion = nn.CrossEntropyLoss()
from utils import get_model, save_metadata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
print("trains.py loaded")

TRAIN_DIR = PROJECT_ROOT / "data" / "plant_disease_dataset_10_classes_split" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "plant_disease_dataset_10_classes_split" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"

def train(model_name, batch_size, epochs):

    st.write("🚀 Training started")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.write(f"Using device: {device}")

    # Model
    model = get_model(model_name)
    model.to(device)

    # Loss + Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Transforms
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # Dataset
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    test_ds = datasets.ImageFolder(TEST_DIR, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    best_loss = float("inf")

    # =========================
    # TRAINING LOOP
    # =========================

    progress_bar = st.progress(0)
    status_text = st.empty()
    epoch_text = st.empty()

    total_steps = epochs * len(train_loader)
    current_step = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        epoch_text.text(f"📘 Epoch {epoch+1}/{epochs}")

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
           
            # ✅ Update progress
            current_step += 1
            progress = int((current_step / total_steps) * 100)

            progress_bar.progress(progress)
            status_text.text(
                f"Epoch {epoch+1}/{epochs} | Step {i+1}/{len(train_loader)} | Loss: {loss.item():.4f}"
            )

        avg_train_loss = running_loss / len(train_loader)
        
        # =========================
        # VALIDATION
        # =========================
        model.eval()

        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)

                out = model(xb)
                loss = criterion(out, yb)

                val_loss += loss.item()
               
                preds = torch.argmax(out, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        val_loss /= len(test_loader)

        # ✅ Accuracy
        accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
        
        if len(all_preds) != len(all_labels):
            st.error(f"Mismatch! preds={len(all_preds)}, labels={len(all_labels)}")
            return

        # ✅ Macro F1 Score
        macro_f1 = f1_score(all_labels, all_preds, average='macro')

        st.success(
            f"✅ Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | F1: {macro_f1:.4f} | Acc: {accuracy:.4f}"
       )

        # 👉 ADD HERE
        cm = confusion_matrix(all_labels, all_preds)
        
        fig, ax = plt.subplots()

        cax = ax.matshow(cm)
        fig.colorbar(cax)

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        ax.set_xticks(np.arange(len(train_ds.classes)))
        ax.set_yticks(np.arange(len(train_ds.classes)))

        ax.set_xticklabels(train_ds.classes, rotation=45, ha='left')
        ax.set_yticklabels(train_ds.classes)

        plt.tight_layout()

        st.pyplot(fig)

        # =========================
        if val_loss < best_loss:
            best_loss = val_loss

            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)

            save_metadata(train_ds.classes, model_name)
            st.success("💾 Best model saved!")

    progress_bar.progress(100)
    status_text.text("✅ Training complete!")