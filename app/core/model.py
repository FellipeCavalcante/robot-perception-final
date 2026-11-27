import torch
from threading import Lock
from torch import nn
from torchvision import models, transforms

from app.core.plant_classes import class_name


class ModelCache:
    def __init__(self):
        self.lock = Lock()
        self.key = None
        self.value = None

    def get(self, path):
        with self.lock:
            stat = path.stat()
            key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
            if key != self.key:
                value = load_model(path)
                self.value = value
                self.key = key
            return self.value


def build_model(class_count: int, pretrained: bool = False):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, class_count)
    return model


def image_transform(training=False):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)]
    steps += [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return transforms.Compose(steps)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, [class_name(name) for name in checkpoint["classes"]]
