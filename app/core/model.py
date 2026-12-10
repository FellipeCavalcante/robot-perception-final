import math
import pickle
from threading import Lock

import torch
from torch import nn
from torchvision import models, transforms

from app.core.plant_classes import class_name


class ModelUnavailableError(RuntimeError):
    """Checkpoint ausente, incompatível ou numericamente inválido."""


class ModelCache:
    def __init__(self):
        self.lock = Lock()
        self.key = None
        self.value = None

    def get(self, path):
        with self.lock:
            try:
                stat = path.stat()
            except OSError as exc:
                raise ModelUnavailableError("O arquivo do modelo não está disponível. Restaure o checkpoint ou execute um novo treinamento.") from exc
            key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
            if key != self.key:
                value = load_model(path)
                self.value = value
                self.key = key
            return self.value


MODEL_NAMES = {"mobilenet_v3_small": "MobileNetV3 Small", "mobilenet_v3_large": "MobileNetV3 Large"}
INPUT_SIZES = (224, 256, 288, 320)


def build_model(class_count: int, pretrained: bool = False, architecture="mobilenet_v3_small"):
    if architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
    elif architecture == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
    else:
        raise ValueError(f"Arquitetura de modelo não suportada: {architecture!r}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, class_count)
    return model


def image_transform(training=False, *, size=224):
    steps = [transforms.Resize((size, size))]
    if training:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)]
    steps += [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return transforms.Compose(steps)


def load_model(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        names = checkpoint["classes"]
        if not isinstance(names, list) or len(names) < 2 or any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Classes inválidas no checkpoint.")
        names = [class_name(name) for name in names]
        if len(set(names)) != len(names):
            raise ValueError("Classes repetidas no checkpoint.")
        architecture = checkpoint.get("architecture", "mobilenet_v3_small")
        input_size = checkpoint.get("input_size", 224)
        if type(input_size) is not int or input_size not in INPUT_SIZES:
            raise ValueError("Resolução de entrada inválida no checkpoint.")
        model = build_model(len(names), architecture=architecture)
        model.load_state_dict(checkpoint["state_dict"])
        temperature = float(checkpoint.get("temperature", 1.0))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperatura inválida no checkpoint.")
        model.leafvision_temperature = temperature
        model.leafvision_input_size = input_size
        model.leafvision_architecture = architecture
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("Pesos inválidos no checkpoint.")
        model.to(memory_format=torch.channels_last).eval()
        return model, names
    except (OSError, EOFError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, pickle.UnpicklingError) as exc:
        raise ModelUnavailableError("Não foi possível carregar o modelo. Restaure um checkpoint válido ou execute um novo treinamento.") from exc
