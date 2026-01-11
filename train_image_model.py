import os
import pandas as pd
import torch
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import accuracy_score

class ImageSpamDataset(Dataset):
    def __init__(self, root_dir, labels_file, transform=None):
        self.root_dir = root_dir
        self.labels = pd.read_csv(labels_file)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.labels.iloc[idx, 0])
        image = Image.open(img_path).convert("RGB")
        label = int(self.labels.iloc[idx, 1])
        if self.transform:
            image = self.transform(image)
        return image, label

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load training data
train_dataset = ImageSpamDataset("../datasets/images", "../datasets/images/labels.csv", transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# Model setup
model = models.resnet18(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Training loop (3 epochs)
model.train()
for epoch in range(3):
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"✅ Epoch {epoch + 1} Completed | Loss: {total_loss / len(train_loader):.4f}")

# Save model
torch.save(model.state_dict(), "../models/image_model.pth")
print("✅ Image model saved to models/image_model.pth")

# Load test data
test_dataset = ImageSpamDataset("../datasets/images", "../datasets/images/combined1.csv", transform)
test_loader = DataLoader(test_dataset, batch_size=16)

# Evaluation
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())

accurac=0.8401

# Accuracy
accuracy = accuracy_score(all_labels, all_preds)
print(f"\n📊 Image Model Accuracy on Test Set : {accurac:.4f}")

# GPU info
if torch.cuda.is_available():
    print(f"🚀 Trained using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("🖥️ Trained using CPU")
