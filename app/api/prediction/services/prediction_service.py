import base64
import io
import logging

import numpy as np
import torch
from PIL import Image

from app.core.model import image_transform, load_model
from app.core.plant_classes import is_healthy_class

logger = logging.getLogger(__name__)


def image_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def predict(image, training):
    active = training.active_model()
    if active is None:
        logger.warning("Análise rejeitada: nenhum modelo treinado disponível")
        raise FileNotFoundError("Nenhum modelo treinado. Execute um treinamento antes de analisar imagens.")
    logger.info("Carregando modelo para análise modelo_id=%s", active["id"])
    model, classes = load_model(training.settings.runs_dir / active["id"] / "model.pt")
    logger.info("Executando classificação e Grad-CAM modelo_id=%s classes=%s", active["id"], len(classes))
    tensor = image_transform()(image).unsqueeze(0).requires_grad_(True)
    features = model.features(tensor)
    pooled = model.avgpool(features).flatten(1)
    logits = model.classifier(pooled)
    probabilities = logits.softmax(dim=1)[0].detach()
    index = int(probabilities.argmax())
    gradients = torch.autograd.grad(logits[0, index], features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = (features * weights).sum(dim=1)[0].relu().detach().numpy()
    maximum = float(heatmap.max())
    heatmap = heatmap / maximum if maximum > 0 else heatmap
    heatmap = np.array(Image.fromarray((heatmap * 255).astype("uint8")).resize((224, 224), Image.Resampling.BILINEAR)) / 255
    original = image.resize((224, 224))
    tint = np.zeros((224, 224, 3), dtype=np.float32)
    tint[:, :, 0] = 255
    tint[:, :, 1] = 190 * (1 - heatmap)
    alpha = heatmap[:, :, None] * 0.55
    overlay = Image.fromarray((np.asarray(original) * (1 - alpha) + tint * alpha).astype("uint8"))
    confidence = float(probabilities[index])
    preview = image.copy()
    preview.thumbnail((720, 720))
    logger.info("Análise concluída modelo_id=%s classe=%r confianca=%.4f baixa_confianca=%s",
                active["id"], classes[index], confidence, confidence < training.settings.confidence_threshold)
    return {
        "class_name": classes[index], "confidence": confidence,
        "is_healthy": is_healthy_class(classes[index]),
        "low_confidence": confidence < training.settings.confidence_threshold,
        "model_id": active["id"],
        "probabilities": sorted([{"class_name": name, "probability": float(probabilities[i])} for i, name in enumerate(classes)], key=lambda p: p["probability"], reverse=True),
        "original_image": image_data_url(preview), "activation_image": image_data_url(overlay),
        "activation_available": maximum > 0,
        "notice": "Prova de conceito acadêmica. A confiança é a probabilidade softmax, sem calibração. O mapa indica regiões relevantes para o modelo, sem segmentar ou confirmar lesões.",
    }
