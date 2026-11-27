import hashlib
import random
import json
from collections import Counter
from pathlib import Path

from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold

from app.core.images import decode_image
from app.core.plant_classes import class_name

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_leaf_groups(root):
    path = root / "leaf_groups.json"
    if not path.exists():
        return None
    try:
        groups = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError("Não foi possível ler leaf_groups.json.") from exc
    if not isinstance(groups, dict) or not groups or any(
        not isinstance(key, str) or not isinstance(value, str) or not value.strip()
        for key, value in groups.items()
    ):
        raise ValueError("leaf_groups.json deve mapear caminhos relativos para identificadores de folhas não vazios.")
    files = {p.relative_to(root).as_posix() for paths in class_files(root).values() for p in paths}
    if files != set(groups):
        raise ValueError("leaf_groups.json precisa conter exatamente todas as imagens da base, sem caminhos ausentes ou extras.")
    return groups


def class_files(root):
    groups = {}
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and not folder.is_symlink() and not folder.name.startswith("."):
            groups.setdefault(class_name(folder.name), []).extend(
                p for p in sorted(folder.iterdir()) if p.suffix.lower() in EXTENSIONS and p.is_file() and not p.is_symlink()
            )
    return dict(sorted(groups.items()))


def inspect_dataset(root):
    classes = [{"name": name, "images": len(files)} for name, files in class_files(root).items()]
    return {"classes": classes, "total": sum(c["images"] for c in classes),
            "split_strategy": "leaf_groups" if (root / "leaf_groups.json").exists() else "images"}


def split_dataset(root, seed):
    groups = class_files(root)
    leaf_groups = load_leaf_groups(root)
    classes = list(groups)
    if len(classes) < 2:
        raise ValueError("Prepare pelo menos duas pastas de classes em data/dataset.")
    splits = {"train": [], "validation": [], "test": []}
    seen = {}
    duplicates = 0
    rng = random.Random(seed)
    all_samples = []
    sample_groups = []
    digest_groups = {}
    for label, name in enumerate(classes):
        samples = []
        for path in groups[name]:
            try:
                image = decode_image(path.read_bytes())
            except ValueError as exc:
                raise ValueError(f"Imagem inválida em {name}/{path.name}: {exc}") from exc
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            group = leaf_groups[path.relative_to(root).as_posix()] if leaf_groups is not None else None
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Imagem repetida com rótulos diferentes: {name}/{path.name}.")
                if leaf_groups is not None and digest_groups[digest] != group:
                    raise ValueError("Imagens idênticas possuem identificadores de folhas diferentes em leaf_groups.json.")
                duplicates += 1
                continue
            seen[digest] = label
            digest_groups[digest] = group
            samples.append((str(path), label))
            if leaf_groups is not None:
                all_samples.append((str(path), label))
                sample_groups.append(group)
        if len(samples) < 5:
            raise ValueError(f"A classe {name} precisa de pelo menos 5 imagens distintas e válidas.")
        if leaf_groups is not None:
            if len({leaf_groups[Path(path).relative_to(root).as_posix()] for path, _ in samples}) < 5:
                raise ValueError(f"A classe {name} precisa de pelo menos 5 folhas de origem distintas para separar por grupos.")
            continue
        rng.shuffle(samples)
        holdout = max(1, int(len(samples) * 0.2))
        splits["test"] += samples[:holdout]
        splits["validation"] += samples[holdout:holdout * 2]
        splits["train"] += samples[holdout * 2:]
    if leaf_groups is not None:
        labels = [label for _, label in all_samples]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [indices for _, indices in splitter.split(all_samples, labels, sample_groups)]
        for fold, indices in enumerate(folds):
            partition = "test" if fold == 0 else "validation" if fold == 1 else "train"
            splits[partition].extend(all_samples[int(index)] for index in indices)
        if any({label for _, label in samples} != set(range(len(classes))) for samples in splits.values()):
            raise ValueError("Não foi possível representar todas as classes nas três divisões mantendo as folhas juntas. Adicione mais folhas de origem.")
    counts = {key: dict(Counter(classes[label] for _, label in values)) for key, values in splits.items()}
    return classes, splits, counts, duplicates


class LeafDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(decode_image(Path(path).read_bytes())), label
