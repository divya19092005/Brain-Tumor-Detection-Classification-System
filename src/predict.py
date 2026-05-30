import torch
import cv2
import json
from src.model import get_model

# ✅ LOAD SAME CLASS ORDER
with open("artifacts/classes.json") as f:
    classes = json.load(f)

model = get_model(len(classes))
model.load_state_dict(torch.load("artifacts/model.pth", map_location="cpu"))
model.eval()

def predict_image(path):

    img = cv2.imread(path)
    img = cv2.resize(img, (128,128))

    img = img / 255.0
    img = (img - 0.5) / 0.5

    img = torch.tensor(img).permute(2,0,1).float().unsqueeze(0)

    with torch.no_grad():
        out = model(img)
        prob = torch.softmax(out, 1)
        pred = torch.argmax(prob, 1).item()

    return classes[pred], float(prob[0][pred])