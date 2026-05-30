import torch.nn as nn
import torchvision.models as models

def get_model(num_classes):

    model = models.resnet18(weights=None)  # ✅ no download issues

    for param in model.parameters():
        param.requires_grad = True   # ✅ allow learning

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )

    return model