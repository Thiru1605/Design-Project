import os
import cv2
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LOAD DATA

df = pd.read_csv("HAM10000_metadata.csv")

malignant = ['mel','bcc','akiec']
df['label'] = df['dx'].apply(lambda x: 1 if x in malignant else 0)


def get_image_path(image_id):
    p1 = f"HAM10000_images_part_1/{image_id}.jpg"
    p2 = f"HAM10000_images_part_2/{image_id}.jpg"
    return p1 if os.path.exists(p1) else p2


df['image_path'] = df['image_id'].apply(get_image_path)
df = df[df['image_path'].apply(os.path.exists)]

train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df['label'], random_state=42
)


class SkinDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = cv2.imread(self.df.iloc[idx]['image_path'])
        img = cv2.resize(img, (224,224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        label = self.df.iloc[idx]['label']

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.float32)


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor()
])

train_loader = DataLoader(
    SkinDataset(train_df, transform),
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    SkinDataset(test_df, transform),
    batch_size=32
)

# LOAD RESNET50

resnet = models.resnet50(pretrained=True)

for param in resnet.parameters():
    param.requires_grad = False

resnet.fc = nn.Sequential(
    nn.Linear(resnet.fc.in_features,1),
    nn.Sigmoid()
)

resnet = resnet.to(device)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(resnet.fc.parameters(), lr=0.001)

# TRAIN

print("Training ResNet50...")

for epoch in range(15):
    resnet.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = resnet(images)
        loss = criterion(outputs.squeeze(), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1} completed")

# EVALUATE

resnet.eval()
correct, total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = resnet(images)
        preds = (outputs.squeeze() > 0.5).float()
        total += labels.size(0)
        correct += (preds == labels).sum().item()

resnet_acc = correct / total
print("ResNet50 Accuracy:", resnet_acc)

# SAVE

torch.save(resnet.state_dict(), "models/resnet_model.pth")
print("ResNet Model Saved!")
