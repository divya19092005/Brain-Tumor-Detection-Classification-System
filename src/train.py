import torch
import cv2
import os
import json
from tqdm import tqdm
from collections import Counter

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.model import get_model

print("🚀 Starting training...")

device = "cpu"
print("Using device:", device)

train_path = "dataset/Brain_Tumor_MRI_Dataset/train"

# Load dataset
images, labels, classes = load_data(train_path)

print("Classes:", classes)
print("Class distribution:", Counter(labels))

# ✅ SAVE CLASS ORDER (IMPORTANT FIX)
os.makedirs("artifacts", exist_ok=True)
with open("artifacts/classes.json", "w") as f:
    json.dump(classes, f)

# Train/Validation split
train_x, val_x, train_y, val_y = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

class BrainDataset(Dataset):

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img = cv2.imread(self.images[idx])

        if img is None:
            img = cv2.imread(self.images[0])

        img = cv2.resize(img, (128,128))

        # ✅ SAME PREPROCESSING
        img = img / 255.0
        img = (img - 0.5) / 0.5

        img = torch.tensor(img).permute(2,0,1).float()

        return img, self.labels[idx]

train_loader = DataLoader(
    BrainDataset(train_x, train_y),
    batch_size=16,
    shuffle=True,
    num_workers=0  # ✅ Windows fix
)

val_loader = DataLoader(
    BrainDataset(val_x, val_y),
    batch_size=16,
    shuffle=False,
    num_workers=0
)

model = get_model(len(classes)).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
criterion = torch.nn.CrossEntropyLoss()

epochs = 10

print("🔥 Training started...")

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for x, y in tqdm(train_loader):

        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)

        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss:.3f}")

    # ✅ Validation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)

            out = model(x)
            pred = torch.argmax(out, 1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    print(f"Validation Accuracy: {correct/total:.4f}")

# Save model
torch.save(model.state_dict(), "artifacts/model.pth")

print("✅ Model saved successfully!")