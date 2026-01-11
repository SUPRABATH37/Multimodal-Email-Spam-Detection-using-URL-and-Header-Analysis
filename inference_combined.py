import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os
import pandas as pd

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load text model
text_model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
text_model.load_state_dict(torch.load("../models/best_text_model.pth", map_location=device))
text_model.to(device).eval()
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Load image model
image_model = resnet18(weights=ResNet18_Weights.DEFAULT)
image_model.fc = torch.nn.Linear(image_model.fc.in_features, 2)
image_model.load_state_dict(torch.load("../models/image_model.pth", map_location=device))
image_model.to(device).eval()

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load Dataset
df = pd.read_csv("../datasets/combined/test_combined_dataset.csv")  # text, image, label
texts = df["text"].tolist()
image_paths = df["image"].tolist()
labels = df["label"].tolist()

# Adjust path root
image_root = "C:/Users/bodav/OneDrive/Desktop/spam-image-classifier/datasets/images/"

predictions = []
true_labels = []

for text, image_path, label in zip(texts, image_paths, labels):
    if image_path.startswith("datasets/images/"):
        image_path = image_path.replace("datasets/images/", "")
    full_image_path = os.path.join(image_root, image_path.replace("\\", "/"))

    # TEXT INFERENCE
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        text_logits = text_model(**inputs).logits
    text_probs = F.softmax(text_logits, dim=1)

    # IMAGE INFERENCE
    try:
        image = Image.open(full_image_path).convert("RGB")
    except FileNotFoundError:
        print(f"Image not found: {full_image_path}")
        continue
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        image_logits = image_model(image_tensor)
    image_probs = F.softmax(image_logits, dim=1)

    # COMBINE (80% text + 20% image)
    combined_probs = 0.8 * text_probs + 0.2 * image_probs
    pred = torch.argmax(combined_probs, dim=1).item()

    predictions.append(pred)
    true_labels.append(label)

# Metrics
accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions, zero_division=1)
recall = recall_score(true_labels, predictions, zero_division=1)
f1 = f1_score(true_labels, predictions, zero_division=1)

# Confusion Matrix
conf_matrix = confusion_matrix(true_labels, predictions)

print("\n📊 Weighted Combined Model Evaluation:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix:")
print(conf_matrix)
