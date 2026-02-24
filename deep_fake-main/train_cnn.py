import os
import torch
import torch.nn as nn
import torch.optim as optim
import json
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

# ------------------ Config ------------------
data_dir = 'cropped_dataset'
model_dir = "models"
model_save_path = os.path.join(model_dir, "deepfake_resnet18.pth")
metadata_path = os.path.join(model_dir, "class_mapping.json")
max_epochs = 10
patience = 3
batch_size = 32
lr = 0.0001
seed = 42

# ------------------ Reproducibility ------------------
torch.manual_seed(seed)

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------ Transforms ------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ------------------ Dataset ------------------
full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)

# 🔍 Print class mapping
print("🔎 class_to_idx mapping:", full_dataset.class_to_idx)

# ✅ Save class mapping to JSON
os.makedirs(model_dir, exist_ok=True)
with open(metadata_path, 'w') as f:
    json.dump(full_dataset.class_to_idx, f)

# ------------------ Data Split ------------------
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# ------------------ Model ------------------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# ------------------ Training Loop ------------------
best_accuracy = 0.0
epochs_no_improve = 0

print("\n🚀 Starting training...\n")

for epoch in range(max_epochs):
    model.train()
    total_loss = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # ------------------ Validation ------------------
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_accuracy = 100 * correct / total
    print(f"Epoch {epoch+1}/{max_epochs} | Train Loss: {avg_train_loss:.4f} | Val Acc: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        torch.save(model.state_dict(), model_save_path)
        print(f"✅ Improved! Model saved to {model_save_path}")
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        print("⚠️ No improvement.")

    if epochs_no_improve >= patience:
        print(f"\n⛔ Early stopping triggered at epoch {epoch+1}")
        break

print(f"\n🏁 Training complete. Best Validation Accuracy: {best_accuracy:.2f}%")
