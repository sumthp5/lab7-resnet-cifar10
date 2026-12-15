import io
import json
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from fastapi import FastAPI, File, HTTPException, UploadFile

MODEL_DIR = os.environ.get("MODEL_DIR", "model")
CHECKPOINT = os.path.join(MODEL_DIR, "resnet.pt")
meta = json.load(open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8"))


def make_resnet(in_channels, n_classes):
    model = models.resnet18(weights=None)
    if in_channels == 1:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3,
                                bias=False)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
model = make_resnet(ckpt["in_channels"], ckpt["n_classes"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

MEAN, STD = meta["mean"], meta["std"]
if isinstance(MEAN, list) or isinstance(MEAN, tuple):
    norm = transforms.Normalize(MEAN, STD)
else:
    norm = transforms.Normalize((MEAN,), (STD,))
preprocess = transforms.Compose([
    transforms.Resize((meta["input_size"], meta["input_size"])),
    transforms.ToTensor(),
    norm,
])

app = FastAPI(title="ResNet Image Classifier", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok", "variant": meta["variant"]}


@app.get("/metadata")
def metadata():
    return {"class_names": meta["class_names"],
            "input_size": meta["input_size"],
            "in_channels": meta["in_channels"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
        if meta["in_channels"] == 1:
            image = image.convert("L")
    except Exception:
        raise HTTPException(422, "Не удалось прочитать изображение")
    tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        proba = torch.softmax(model(tensor), dim=1)[0]
    return {"class_id": int(proba.argmax()),
            "class_name": meta["class_names"][int(proba.argmax())],
            "proba": [round(float(p), 4) for p in proba]}
