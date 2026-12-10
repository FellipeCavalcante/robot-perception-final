import base64
import io
import logging

import numpy as np
import torch
from PIL import Image

from app.core.model import ModelUnavailableError, image_transform
from app.core.plant_classes import is_healthy_class

logger = logging.getLogger(__name__)


def image_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def predict(image, training, mode="auto"):
    active = training.active_model()
    if active is None:
        logger.warning("Análise rejeitada: nenhum modelo treinado disponível")
        raise FileNotFoundError("Nenhum modelo treinado. Execute um treinamento antes de analisar imagens.")
    model, classes = training.model_cache.get(training.settings.runs_dir / active["id"] / "model.pt")
    logger.info("Executando classificação e Grad-CAM modelo_id=%s classes=%s", active["id"], len(classes))
    size = model.leafvision_input_size
    tensor = image_transform(size=size)(image).unsqueeze(0).contiguous(memory_format=torch.channels_last).requires_grad_(True)
    features = model.features(tensor)
    pooled = model.avgpool(features).flatten(1)
    logits = model.classifier(pooled)
    temperature = getattr(model, "leafvision_temperature", 1.0)
    probabilities = (logits / temperature).softmax(dim=1)[0].detach()
    if not torch.isfinite(probabilities).all():
        raise ModelUnavailableError("O modelo produziu valores inválidos. Restaure o checkpoint ou execute um novo treinamento.")
    index = int(probabilities.argmax())
    gradients = torch.autograd.grad(logits[0, index], features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = (features * weights).sum(dim=1)[0].relu().detach().numpy()
    maximum = float(heatmap.max())
    heatmap = heatmap / maximum if maximum > 0 else heatmap
    heatmap = np.array(Image.fromarray((heatmap * 255).astype("uint8")).resize((size, size), Image.Resampling.BILINEAR)) / 255
    original = image.resize((size, size), Image.Resampling.BILINEAR)
    tint = np.zeros((size, size, 3), dtype=np.float32)
    tint[:, :, 0] = 255
    tint[:, :, 1] = 190 * (1 - heatmap)
    alpha = heatmap[:, :, None] * 0.55
    overlay = Image.fromarray((np.asarray(original) * (1 - alpha) + tint * alpha).astype("uint8"))
    confidence = float(probabilities[index])
    inconclusive = confidence < training.settings.confidence_threshold
    preview = image.copy()
    preview.thumbnail((720, 720))
    logger.info("Análise concluída modelo_id=%s classe=%r confianca=%.4f baixa_confianca=%s",
                active["id"], classes[index], confidence, confidence < training.settings.confidence_threshold)
    return {
        "class_name": None if inconclusive else classes[index], "confidence": confidence,
        "candidate_class": classes[index],
        "image_kind": "leaf",
        "input_size": size,
        "status": "inconclusive" if inconclusive else "classified",
        "is_healthy": None if inconclusive else is_healthy_class(classes[index]),
        "low_confidence": inconclusive,
        "model_id": active["id"],
        "probabilities": sorted([{"class_name": name, "probability": float(probabilities[i])} for i, name in enumerate(classes)], key=lambda p: p["probability"], reverse=True),
        "original_image": image_data_url(preview), "activation_image": image_data_url(overlay),
        "activation_available": maximum > 0,
        "notice": "A confiança é uma estimativa do modelo. O mapa indica regiões relevantes para a previsão, sem segmentar ou confirmar lesões.",
    }
