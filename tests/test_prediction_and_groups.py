from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from app.api.training.services.dataset_service import split_dataset
from app.api.prediction.services.prediction_service import predict
from app.core.model import ModelCache, build_model
from app.core.storage import write_json
from app.settings import Settings
from test_application import image_bytes, populate_dataset


@pytest.mark.parametrize("bias,status,healthy", [([0, 0], "inconclusive", None), ([8, 0], "classified", True), ([0, 8], "classified", False)])
def test_prediction_decision(tmp_path, bias, status, healthy):
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings)
    job_id = "d" * 32
    job = {"id": job_id, "classes": ["Tomate - Saudável", "Tomate - Requeima"], "split_counts": {},
           "metrics": None, "status": "completed"}
    folder = settings.runs_dir / job_id
    folder.mkdir()
    write_json(folder / "status.json", job)
    write_json(settings.active_model_file, {"id": job_id})
    model = build_model(2)
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor(bias, dtype=torch.float))
    torch.save({"state_dict": model.state_dict(), "classes": job["classes"]}, folder / "model.pt")
    with TestClient(app) as client:
        result = client.post("/api/predictions", files={"file": ("leaf.png", image_bytes(), "image/png")}).json()
        assert result["status"] == status
        assert result["is_healthy"] is healthy
        assert (result["class_name"] is None) == (status == "inconclusive")
        with ThreadPoolExecutor(max_workers=2) as executor:
            simultaneous = list(executor.map(
                lambda _: predict(Image.new("RGB", (48, 48), "green"), app.state.training), range(2)
            ))
        assert all(item["status"] == status and item["confidence"] == pytest.approx(result["confidence"])
                   for item in simultaneous)
        page = client.post("/analisar", files={"file": ("leaf.png", image_bytes(), "image/png")}).text
        if status == "inconclusive":
            assert "Não foi possível concluir" in page
            assert "classificou a folha como saudável" not in page


def test_cache_loads_once_and_changes_model(tmp_path, monkeypatch):
    from app.core import model as module
    calls = []

    def load(path):
        calls.append(path)
        return object(), [path.name]

    monkeypatch.setattr(module, "load_model", load)
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    cache = ModelCache()
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(cache.get, [first] * 4))
    assert all(item is results[0] for item in results)
    assert calls == [first]
    assert cache.get(second) is not results[0]
    second.write_bytes(b"replacement")
    cache.get(second)
    assert calls == [first, second, second]


def test_leaf_groups_are_disjoint_and_saved_metadata_is_required(tmp_path):
    settings = Settings(data_dir=tmp_path)
    settings.prepare()
    populate_dataset(settings)
    mapping = {}
    rng = np.random.default_rng(71)
    for folder in sorted(settings.dataset_dir.iterdir()):
        for index in range(5):
            # One origin also spans labels, so grouping must be global.
            group = f"leaf-{index}"
            original = folder / f"{index}.png"
            mapping[original.relative_to(settings.dataset_dir).as_posix()] = group
            other = folder / f"{index}-other.png"
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(other)
            mapping[other.relative_to(settings.dataset_dir).as_posix()] = group
    write_json(settings.dataset_dir / "leaf_groups.json", mapping)
    classes, splits, counts, _ = split_dataset(settings.dataset_dir, 42)
    assert splits == split_dataset(settings.dataset_dir, 42)[1]
    origins = [{mapping[Path(path).relative_to(settings.dataset_dir).as_posix()] for path, _ in samples} for samples in splits.values()]
    assert all(not origins[i] & origins[j] for i in range(3) for j in range(i))
    assert sum(map(len, splits.values())) == 20
    assert all(set(partition) == set(classes) for partition in counts.values())
    write_json(settings.dataset_dir / "leaf_groups.json", {name: "same-leaf" for name in mapping})
    with pytest.raises(ValueError, match="5 folhas"):
        split_dataset(settings.dataset_dir, 42)
    mapping.pop(next(iter(mapping)))
    write_json(settings.dataset_dir / "leaf_groups.json", mapping)
    with pytest.raises(ValueError, match="todas as imagens"):
        split_dataset(settings.dataset_dir, 42)
