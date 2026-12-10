"""Fine-tune a LeafVision candidate using PlantVillage plus PlantDoc."""
import argparse
import copy
import hashlib
import logging
import random
import zipfile
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np
import httpx
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from app.api.training.services.dataset_service import LeafDataset
from app.api.training.services.training_service import now
from app.core.images import decode_image
from app.core.model import INPUT_SIZES, MODEL_NAMES, build_model, image_transform, load_model
from app.core.plant_classes import PLANT_CLASSES, class_name
from app.core.storage import read_json, write_json
from app.settings import Settings

# PlantDoc folders do not use the same naming scheme as PlantVillage.
FIELD_LABELS = {
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust", "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy", "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight", "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}
PARTITIONS = ("test", "validation", "train")
PLANTDOC_REVISION = "5467f6012d78d1c446145d5f582da6096f852ae8"
PLANTVILLAGE_REVISION = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"


def download_sources(settings):
    sources = settings.data_dir / "model_sources"
    sources.mkdir(parents=True, exist_ok=True)
    urls = {
        "leaf-map.json": f"https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/{PLANTVILLAGE_REVISION}/leaf-map.json",
        "plantdoc.zip": f"https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/{PLANTDOC_REVISION}",
    }
    for name, url in urls.items():
        destination = sources / name
        if destination.is_file():
            continue
        print("Baixando", name, flush=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_bytes(1024 * 1024):
                    output.write(chunk)
        temporary.replace(destination)


def fingerprints(image):
    pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).digest()
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    perceptual = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes())
    return pixels, perceptual


def prepare(settings, baseline_id, seed):
    dataset = settings.dataset_dir
    sources = settings.data_dir / "model_sources"
    original = read_json(settings.runs_dir / baseline_id / "split.json")
    leaf_map = read_json(sources / "leaf-map.json")
    source_names = {item.name: item.source_name for item in PLANT_CLASSES}
    groups = {}
    parts = {key: [] for key in PARTITIONS}
    seen = set()
    removed = Counter()
    mapped = 0
    for partition in PARTITIONS:
        for row in original[partition]:
            file = row["file"]
            label = class_name(row["label"])
            source = source_names.get(label)
            stem = Path(file).stem.split("___")[-1].split("_final_masked")[0].lower()
            identities = {group for group in leaf_map.get(stem, []) if group.split(":::")[0] == source}
            mapped += bool(identities)
            if any(groups.get(group, partition) != partition for group in identities):
                removed[partition] += 1
                continue
            groups.update({group: partition for group in identities})
            seen.add(fingerprints(decode_image((dataset / file).read_bytes()))[0])
            parts[partition].append({"file": file, "label": label, "source": "plantvillage",
                                     "leaf_groups": sorted(identities)})

    field = {"test": [], "train": []}
    field_seen = []
    with zipfile.ZipFile(sources / "plantdoc.zip") as archive:
        # Process the official test first so duplicates are excluded from fitting.
        entries = sorted(archive.namelist(), key=lambda p: ("/test/" not in p, p))
        for name in entries:
            path = Path(name)
            if len(path.parts) != 4 or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            _, part, folder, filename = path.parts
            if part not in field or folder not in FIELD_LABELS:
                continue
            try:
                image = decode_image(archive.read(name))
            except ValueError:
                removed["invalid_plantdoc"] += 1
                continue
            exact, perceptual = fingerprints(image)
            if exact in seen or any((perceptual ^ other).bit_count() <= 4 for other in field_seen):
                removed["duplicate_plantdoc"] += 1
                continue
            seen.add(exact)
            field_seen.append(perceptual)
            label = class_name(FIELD_LABELS[folder])
            relative = Path(".plantdoc") / part / folder / (Path(filename).stem + ".jpg")
            dest = dataset / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            image.save(dest, quality=92)
            field[part].append({"file": relative.as_posix(), "label": label, "source": "plantdoc", "leaf_group": None})

    rng = random.Random(seed)
    by_label = {}
    for row in field["train"]:
        by_label.setdefault(row["label"], []).append(row)
    for rows in by_label.values():
        rng.shuffle(rows)
        validation = max(1, int(len(rows) * .15)) if len(rows) >= 10 else 0
        parts["validation"].extend(rows[:validation])
        parts["train"].extend(rows[validation:])
    parts["test"].extend(field["test"])
    if not field["test"] or not any(row["source"] == "plantdoc" for row in parts["train"]):
        raise ValueError("O PlantDoc não forneceu imagens de treino e teste.")
    print("Partições:", {key: dict(Counter(row["source"] for row in rows)) for key, rows in parts.items()},
          "Exclusões:", dict(removed), flush=True)
    return parts, {"plantvillage_groups_mapped": mapped, "excluded": dict(removed),
                   "plantdoc_revision": PLANTDOC_REVISION, "plantvillage_leaf_map_revision": PLANTVILLAGE_REVISION}


def collect_logits(model, loader):
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            logits.append(model(images.contiguous(memory_format=torch.channels_last)).cpu())
            labels.append(targets)
    return torch.cat(logits), torch.cat(labels)


def metrics(logits, targets, rows, classes, temperature=1.0):
    probs = (logits / temperature).softmax(1)
    confidence, predicted = probs.max(1)
    output = {}
    for source in ("plantvillage", "plantdoc", "plantdoc_apple"):
        indices = [i for i, row in enumerate(rows) if row["source"] == source or (
            source == "plantdoc_apple" and row["source"] == "plantdoc" and row["label"].startswith("Maçã - "))]
        if not indices:
            continue
        truth, guess = targets[indices], predicted[indices]
        accepted = confidence[indices] >= .7
        output[source] = {
            "samples": len(indices),
            "accuracy": accuracy_score(truth, guess),
            "macro_f1": f1_score(truth, guess, labels=truth.unique().tolist(), average="macro", zero_division=0),
            "coverage": float(accepted.float().mean()),
            "accepted_accuracy": accuracy_score(truth[accepted], guess[accepted]) if accepted.any() else None,
            "by_class": classification_report(truth, guess, labels=truth.unique().tolist(),
                                               target_names=[classes[i] for i in truth.unique()], output_dict=True, zero_division=0),
        }
    return output


def calibrate(logits, targets, rows):
    # Give the field validation set equal influence despite its smaller size.
    counts = Counter(row["source"] for row in rows)
    weights = torch.tensor([1 / counts[row["source"]] for row in rows])
    temperatures = torch.linspace(.55, 3, 100)
    losses = [float((nn.functional.cross_entropy(logits / t, targets, reduction="none") * weights).sum())
              for t in temperatures]
    return float(temperatures[int(np.argmin(losses))])


def train(settings, baseline_id, epochs, threads, architecture, input_size, warmup_epochs):
    torch.set_num_threads(threads)
    torch.hub.set_dir(str(settings.data_dir / "torch" / "hub"))
    torch.manual_seed(42)
    baseline_run = settings.runs_dir / baseline_id
    baseline_job = read_json(baseline_run / "status.json")
    if baseline_job.get("split_strategy") == "mixed_domains":
        parts = read_json(baseline_run / "split.json")
        provenance = baseline_job["provenance"]
    else:
        parts, provenance = prepare(settings, baseline_id, 42)
    baseline, classes = load_model(baseline_run / "model.pt")
    index = {name: i for i, name in enumerate(classes)}
    if set(row["label"] for rows in parts.values() for row in rows) - set(index):
        raise ValueError("O modelo de referência deve incluir todas as classes do PlantVillage.")
    settings.prepare()
    run = settings.data_dir / "model_sources" / uuid4().hex
    run.mkdir()
    write_json(run / "split.json", parts)

    def loader(key, size, *, augment=False):
        transform = image_transform(size=size)
        if augment:
            transform = transforms.Compose([
                transforms.RandomResizedCrop(size, scale=(.68, 1), ratio=(.78, 1.28), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(18, interpolation=transforms.InterpolationMode.BILINEAR, fill=(110, 116, 102)),
                transforms.RandomApply([transforms.ColorJitter(.25, .28, .25, .04)], p=.8),
                *transform.transforms[1:],
            ])
        samples = [(str(settings.dataset_dir / row["file"]), index[row["label"]]) for row in parts[key]]
        return DataLoader(LeafDataset(samples, transform), batch_size=32, sampler=sampler if augment else None)
    counts = Counter((r["source"], r["label"]) for r in parts["train"])
    weights = [(2.6 if r["source"] == "plantdoc" else 1.0) / counts[r["source"], r["label"]]
               for r in parts["train"]]
    sampler = WeightedRandomSampler(weights, num_samples=len(parts["train"]), replacement=True,
                                    generator=torch.Generator().manual_seed(42))
    validation_loader = loader("validation", input_size)
    model = build_model(len(classes), pretrained=True, architecture=architecture).to(memory_format=torch.channels_last)
    # Fine-tune the final convolutional blocks and classifier while freezing BatchNorm statistics.
    for parameter in model.features[-5:].parameters():
        parameter.requires_grad_(True)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": model.features[-5:].parameters(), "lr": .0003},
        {"params": model.classifier.parameters(), "lr": .001},
    ], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00004)
    loss = nn.CrossEntropyLoss(label_smoothing=.035)
    job = {
        "id": run.name, "status": "running", "created_at": now(), "finished_at": None,
        "config": {"epochs": epochs, "batch_size": 32, "learning_rate": .001, "seed": 42},
        "classes": classes, "split_counts": {key: dict(Counter(r["label"] for r in rows)) for key, rows in parts.items()},
        "split_strategy": "mixed_domains", "duplicates_removed": provenance["excluded"].get("duplicate_plantdoc", 0),
        "baseline_model": baseline_id, "provenance": provenance,
        "architecture": architecture, "model_name": MODEL_NAMES[architecture], "input_size": input_size,
        "warmup_epochs": warmup_epochs,
        "history": [], "error": None, "metrics": None,
    }
    write_json(run / "status.json", job)
    best_score = -1
    best_state = None
    for epoch in range(epochs):
        training_size = 224 if epoch < warmup_epochs else input_size
        model.eval()
        model.classifier.train()
        total = 0
        for images, targets in loader("train", training_size, augment=True):
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(images.contiguous(memory_format=torch.channels_last)), targets)
            if not torch.isfinite(value):
                raise ValueError("Perda de treino não finita.")
            value.backward()
            optimizer.step()
            total += value.item() * len(targets)
        scheduler.step()
        logits, targets = collect_logits(model, validation_loader)
        validation = metrics(logits, targets, parts["validation"], classes)
        score = .65 * validation["plantdoc"]["macro_f1"] + .35 * validation["plantvillage"]["macro_f1"]
        accuracy = accuracy_score(targets, logits.argmax(1))
        entry = {"epoch": epoch + 1, "train_loss": total / len(sampler), "validation_accuracy": accuracy,
                 "field_validation_accuracy": validation["plantdoc"]["accuracy"], "selection_score": score,
                 "input_size": training_size}
        job["history"].append(entry)
        if epoch >= warmup_epochs and score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            job["best_epoch"] = epoch + 1
            job["best_validation_accuracy"] = accuracy
        write_json(run / "status.json", job)
        print(run.name, entry, flush=True)

    model.load_state_dict(best_state)
    logits, targets = collect_logits(model, validation_loader)
    temperature = calibrate(logits, targets, parts["validation"])
    logits, truth = collect_logits(model, loader("test", input_size))
    baseline_logits, _ = collect_logits(baseline, loader("test", baseline.leafvision_input_size))
    candidate = metrics(logits, truth, parts["test"], classes, temperature)
    previous = metrics(baseline_logits, truth, parts["test"], classes, baseline.leafvision_temperature)
    predicted = logits.argmax(1)
    labels = list(range(len(classes)))
    job["metrics"] = {
        "test_accuracy": accuracy_score(truth, predicted), "validation_accuracy": job["best_validation_accuracy"],
        "test_samples": len(truth), "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "classification_report": classification_report(truth, predicted, labels=labels, target_names=classes,
                                                       output_dict=True, zero_division=0),
        "test_domains": {domain: {key: value for key, value in values.items() if key != "by_class"}
                         for domain, values in candidate.items()},
    }
    torch.save({"state_dict": best_state, "classes": classes, "temperature": temperature,
                "architecture": architecture, "input_size": input_size}, run / "model.pt")
    job.update(status="completed", finished_at=now(), temperature=temperature)
    write_json(run / "status.json", job)
    report = {"candidate_id": run.name, "baseline_id": baseline_id, "temperature": temperature,
              "candidate_input_size": input_size, "baseline_input_size": baseline.leafvision_input_size,
              "candidate_architecture": architecture, "baseline_architecture": baseline.leafvision_architecture,
              "candidate": candidate, "baseline": previous, "provenance": provenance}
    write_json(run / "comparison.json", report)
    run.rename(settings.runs_dir / run.name)
    print({key: {domain: {metric: value for metric, value in values.items() if metric != "by_class"}
                 for domain, values in val.items()} for key, val in (("candidate", candidate), ("baseline", previous))},
          flush=True)
    print("Candidato salvo sem ativação:", run.name, flush=True)


def activate(settings, run_id):
    run = settings.runs_dir / run_id
    job = read_json(run / "status.json")
    if job["id"] != run_id or job["status"] != "completed":
        raise ValueError("A execução selecionada não está concluída.")
    _, classes = load_model(run / "model.pt")
    if classes != [class_name(name) for name in job["classes"]]:
        raise ValueError("As classes do checkpoint divergem do treinamento.")
    write_json(settings.active_model_file, {"id": run_id})
    print("Modelo de folhas ativo:", run_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--baseline", help="Treina um candidato mantendo o conjunto de teste da execução original.")
    action.add_argument("--activate", help="Ativa um checkpoint concluído por identificador.")
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--download-sources", action="store_true")
    parser.add_argument("--architecture", choices=MODEL_NAMES, default="mobilenet_v3_small")
    parser.add_argument("--input-size", type=int, choices=INPUT_SIZES, default=224)
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Épocas iniciais em 224 pixels antes da resolução final.")
    args = parser.parse_args()
    run_id = args.baseline or args.activate
    if args.epochs < 1 or args.threads < 1 or len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        parser.error("Use um identificador de treinamento de 32 caracteres, épocas e threads positivos.")
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("O número de épocas de aquecimento deve ser menor que o total de épocas.")
    logging.basicConfig(level=logging.INFO)
    settings = Settings()
    if args.activate:
        activate(settings, args.activate)
    else:
        if args.download_sources:
            download_sources(settings)
        train(settings, args.baseline, args.epochs, args.threads, args.architecture, args.input_size, args.warmup_epochs)
