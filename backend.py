import io
import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image

rps_router = APIRouter(prefix="/rps", tags=["Rock Paper Scissors"])

CLASSES = ["paper", "rock", "scissors"]


class RockPaperScissors(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((14, 14))
        )
        self.conv2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, image):
        image = self.conv1(image)
        image = self.conv2(image)
        return image


model = RockPaperScissors()
model.load_state_dict(torch.load("model_rockpaperscissors.pth", map_location="cpu"))
model.eval()


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


@rps_router.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Файл не является изображением")

    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)[:, :3]
        probs = torch.softmax(logits, dim=1)[0]

    idx = int(probs.argmax())
    return {
        "answer": CLASSES[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
    }