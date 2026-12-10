import argparse
import base64
import hashlib
import io
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from app.api.prediction.services.prediction_service import predict
from app.api.training.services.dataset_service import LeafDataset
from app.core.images import decode_image
from app.core.model import ModelCache, image_transform
from app.core.plant_classes import class_name, is_healthy_class
from app.core.storage import read_json, write_json
from app.settings import Settings


def evaluate(run, settings):
    job = read_json(run / "status.json")
    splits = read_json(run / "split.json")
    cache = ModelCache()
    model, classes = cache.get(run / "model.pt")
    if classes != [class_name(name) for name in job["classes"]]:
        raise ValueError("Classes do checkpoint e do treinamento divergem.")
    labels = {name: index for index, name in enumerate(classes)}
    seen_paths, seen_pixels, seen_groups = {}, {}, {}
    ungrouped = 0
    for partition in ("train", "validation", "test"):
        if not splits[partition]:
            raise ValueError(f"Divisão vazia: {partition}")
        for sample in splits[partition]:
            relative = Path(sample["file"])
            path = settings.dataset_dir / relative
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Caminho inválido em split.json.")
            image = decode_image(path.read_bytes())
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if sample["file"] in seen_paths:
                raise ValueError("Arquivo repetido nas divisões.")
            seen_paths[sample["file"]] = partition
            if digest in seen_pixels and seen_pixels[digest] != partition:
                raise ValueError("Pixels idênticos em divisões diferentes.")
            seen_pixels[digest] = partition
            groups = sample.get("leaf_groups") or ([sample["leaf_group"]] if sample.get("leaf_group") else [])
            if not groups:
                ungrouped += 1
            for group in groups:
                if group in seen_groups and seen_groups[group] != partition:
                    raise ValueError("Folha de origem em divisões diferentes.")
                seen_groups[group] = partition
            if class_name(sample["label"]) not in labels:
                raise ValueError("Rótulo desconhecido em split.json.")
    print(f"{run.name}: imagens válidas e divisões sem sobreposição; avaliando teste", flush=True)
    samples = [(str(settings.dataset_dir / entry["file"]), labels[class_name(entry["label"])])
               for entry in splits["test"]]
    actual, predicted, confidence = [], [], []
    loader = DataLoader(LeafDataset(samples, image_transform(size=model.leafvision_input_size)), batch_size=32, shuffle=False)
    with torch.no_grad():
        for images, targets in loader:
            probabilities = (model(images.contiguous(memory_format=torch.channels_last)) / model.leafvision_temperature).softmax(dim=1)
            if not torch.isfinite(probabilities).all() or not torch.allclose(
                probabilities.sum(dim=1), torch.ones(len(images)), atol=1e-5
            ):
                raise ValueError("Probabilidades inválidas.")
            scores, indices = probabilities.max(dim=1)
            actual.extend(targets.tolist())
            predicted.extend(indices.tolist())
            confidence.extend(scores.tolist())
    actual, predicted = np.array(actual), np.array(predicted)
    accepted = np.array(confidence) >= settings.confidence_threshold
    healthy = np.array([is_healthy_class(name) for name in classes])
    true_healthy, predicted_healthy = healthy[actual], healthy[predicted]
    # Exercise the complete prediction path, including Grad-CAM, for every class.
    training = SimpleNamespace(settings=settings, model_cache=cache, active_model=lambda: job)
    gradcam = []
    for name in classes:
        sample = next(item for item in splits["test"] if class_name(item["label"]) == name)
        result = predict(decode_image((settings.dataset_dir / sample["file"]).read_bytes()), training)
        verify_prediction(result)
        gradcam.append({"actual": name, "candidate": result["candidate_class"],
                        "status": result["status"], "activation_available": result["activation_available"]})
    # These probes expose limitations; a confidence threshold is not a leaf detector.
    rng = np.random.default_rng(42)
    probes = {"solid_white": Image.new("RGB", (224, 224), "white"),
              "solid_black": Image.new("RGB", (224, 224), "black"),
              "random_noise": Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))}
    probe_results = {}
    for name, image in probes.items():
        result = predict(image, training)
        verify_prediction(result)
        probe_results[name] = {key: result[key] for key in ("status", "candidate_class", "confidence", "is_healthy")}
    accuracy = float(accuracy_score(actual, predicted))
    return {
        "model_id": run.name, "classes": len(classes), "test_samples": len(samples),
        "architecture": model.leafvision_architecture, "input_size": model.leafvision_input_size,
        "checkpoint_sha256": hashlib.sha256((run / "model.pt").read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256((run / "split.json").read_bytes()).hexdigest(),
        "split_checks": {"valid_images": len(seen_paths), "no_file_overlap": True,
                         "no_identical_pixels_across_splits": True, "leaf_groups_checked": len(seen_groups),
                         "images_without_leaf_groups": ungrouped,
                         "origin_limitation": "Amostras sem grupo não foram verificadas por folha de origem." if ungrouped else None},
        "test_accuracy": accuracy, "recorded_accuracy": job["metrics"]["test_accuracy"],
        "matches_recorded_accuracy": abs(accuracy - job["metrics"]["test_accuracy"]) < 1e-8,
        "confidence_threshold": settings.confidence_threshold,
        "classified_samples": int(accepted.sum()), "inconclusive_samples": int((~accepted).sum()),
        "coverage": float(accepted.mean()),
        "classified_accuracy": float((actual[accepted] == predicted[accepted]).mean()) if accepted.any() else None,
        "healthy_test_samples": int(true_healthy.sum()),
        "diseased_test_samples": int((~true_healthy).sum()),
        "diseased_classified_healthy": int((accepted & ~true_healthy & predicted_healthy).sum()),
        "healthy_classified_diseased": int((accepted & true_healthy & ~predicted_healthy).sum()),
        "classification_report": classification_report(actual, predicted, labels=list(range(len(classes))),
                                                       target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix_classes": classes,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=list(range(len(classes)))).tolist(),
        "gradcam_checks": gradcam, "non_leaf_probes": probe_results,
    }


def verify_prediction(result):
    scores = [item["probability"] for item in result["probabilities"]]
    if not all(np.isfinite(scores)) or abs(sum(scores) - 1) > 1e-5:
        raise ValueError("Probabilidades inválidas na análise completa.")
    if result["status"] == "inconclusive":
        if result["class_name"] is not None or result["is_healthy"] is not None:
            raise ValueError("Resultado inconclusivo apresentou conclusão.")
    elif result["is_healthy"] != is_healthy_class(result["class_name"]):
        raise ValueError("Estado saudável inconsistente.")
    for key in ("original_image", "activation_image"):
        content = base64.b64decode(result[key].split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(content)) as image:
            image.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    args = parser.parse_args()
    settings = Settings(data_dir=args.data_dir.resolve())
    torch.set_num_threads(2)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "models": [], "errors": []}
    runs = sorted(settings.runs_dir.glob("*/status.json"))
    for path in runs:
        if read_json(path).get("status") != "completed":
            continue
        try:
            result = evaluate(path.parent, settings)
            report["models"].append(result)
            print(f"{path.parent.name}: acurácia={result['test_accuracy']:.2%}; cobertura={result['coverage']:.2%}", flush=True)
        except Exception as exc:
            report["errors"].append({"model_id": path.parent.name, "error": str(exc)})
    output = settings.data_dir / "model_evaluation.json"
    write_json(output, report)
    print(f"Relatório: {output}", flush=True)
    if report["errors"] or not report["models"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
