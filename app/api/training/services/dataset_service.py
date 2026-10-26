import hashlib
import random
from collections import Counter
from pathlib import Path

from torch.utils.data import Dataset

from app.core.images import decode_image
from app.core.plant_classes import class_name

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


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
    return {"classes": classes, "total": sum(c["images"] for c in classes)}


def split_dataset(root, seed):
    groups = class_files(root)
    classes = list(groups)
    if len(classes) < 2:
        raise ValueError("Prepare pelo menos duas pastas de classes em data/dataset.")
    splits = {"train": [], "validation": [], "test": []}
    seen = {}
    duplicates = 0
    rng = random.Random(seed)
    for label, name in enumerate(classes):
        samples = []
        for path in groups[name]:
            try:
                image = decode_image(path.read_bytes())
            except ValueError as exc:
                raise ValueError(f"Imagem inválida em {name}/{path.name}: {exc}") from exc
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Imagem repetida com rótulos diferentes: {name}/{path.name}.")
                duplicates += 1
                continue
            seen[digest] = label
            samples.append((str(path), label))
        if len(samples) < 5:
            raise ValueError(f"A classe {name} precisa de pelo menos 5 imagens distintas e válidas.")
        rng.shuffle(samples)
        holdout = max(1, int(len(samples) * 0.2))
        splits["test"] += samples[:holdout]
        splits["validation"] += samples[holdout:holdout * 2]
        splits["train"] += samples[holdout * 2:]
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
