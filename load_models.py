import joblib
import torch
import torch.nn as nn
from torchvision import models


# ---------------------------------------------------
# STEP 1: LOAD RANDOM FOREST
# ---------------------------------------------------
rf_model = joblib.load("models/rf_model.pkl")
print("Random Forest Loaded Successfully")


# ---------------------------------------------------
# STEP 2: LOAD XGBOOST
# ---------------------------------------------------
xgb_model = joblib.load("models/xgb_model.pkl")
print("XGBoost Loaded Successfully")


# ---------------------------------------------------
# STEP 3: DEFINE CNN ARCHITECTURE
# (MUST match training architecture exactly)
# ---------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,16,3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32*54*54,128),
            nn.ReLU(),
            nn.Linear(128,1),
            nn.Sigmoid()
        )

    def forward(self,x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ---------------------------------------------------
# STEP 4: LOAD CNN MODEL
# ---------------------------------------------------
cnn_model = SimpleCNN()
cnn_model.load_state_dict(torch.load("models/cnn_model.pth", map_location='cpu'))
cnn_model.eval()

print("CNN Model Loaded Successfully")


# ---------------------------------------------------
# STEP 5: LOAD RESNET50
# ---------------------------------------------------
resnet_model = models.resnet50(pretrained=False)

resnet_model.fc = nn.Sequential(
    nn.Linear(resnet_model.fc.in_features,1),
    nn.Sigmoid()
)

resnet_model.load_state_dict(torch.load("models/resnet_model.pth", map_location='cpu'))
resnet_model.eval()

print("ResNet50 Model Loaded Successfully")


print("\nAll Models Loaded Successfully 🚀")
