import pytest
import torch
from fastapi.testclient import TestClient

from app import create_app
from app.core.model import build_model
from app.core.plant_classes import PLANT_CLASSES
from app.core.storage import read_json, write_json
from app.settings import Settings
from test_application import image_bytes


@pytest.mark.parametrize("pointer", ['{"id":"' + 'a' * 32 + '"}', '{"id":"invalid"}', '{', '{}'])
def test_broken_active_pointer_keeps_application_usable(tmp_path, pointer):
    app = create_app(Settings(data_dir=tmp_path))
    app.state.settings.active_model_file.write_text(pointer)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/model").status_code == 404
        assert client.post("/api/predictions", files={"file": ("leaf.png", image_bytes())}).status_code == 409


def test_corrupt_history_does_not_prevent_startup(tmp_path):
    settings = Settings(data_dir=tmp_path)
    folder = settings.runs_dir / ("e" * 32)
    folder.mkdir(parents=True)
    (folder / "status.json").write_text('{"incomplete":')
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/treinamentos").status_code == 200
        assert client.get("/api/trainings").json() == []
        assert client.get("/api/trainings/" + "e" * 32).status_code == 404


@pytest.mark.parametrize("checkpoint", ["missing", "corrupt", "nan", "overflow"])
def test_unusable_checkpoint_returns_actionable_error(tmp_path, checkpoint):
    app = create_app(Settings(data_dir=tmp_path))
    settings = app.state.settings
    job_id = "d" * 32
    folder = settings.runs_dir / job_id
    folder.mkdir()
    job = {"id": job_id, "status": "completed", "created_at": "2026-01-01T00:00:00+00:00",
           "classes": ["Tomate - Saudável", "Tomate - Requeima"], "split_counts": {},
           "metrics": {"test_accuracy": .9, "classification_report": {}}}
    write_json(folder / "status.json", job)
    write_json(settings.active_model_file, {"id": job_id})
    if checkpoint == "corrupt":
        (folder / "model.pt").write_bytes(b"not a checkpoint")
    elif checkpoint in {"nan", "overflow"}:
        model = build_model(2)
        with torch.no_grad():
            if checkpoint == "nan":
                model.classifier[-1].bias.fill_(float("nan"))
            else:
                model.classifier[0].weight.zero_()
                model.classifier[0].bias.fill_(10)
                model.classifier[-1].weight.fill_(torch.finfo(torch.float32).max)
        torch.save({"state_dict": model.state_dict(), "classes": job["classes"]}, folder / "model.pt")
    with TestClient(app) as client:
        for route in ("/api/predictions", "/analisar"):
            response = client.post(route, files={"file": ("leaf.png", image_bytes())})
            assert response.status_code == 503
            assert "modelo" in response.text.lower()
            assert "nan" not in response.text.lower()


def test_collection_metadata_is_independent_for_sibling_outputs(tmp_path, monkeypatch):
    from app.core import plantvillage_dataset as downloader
    classes = [item for item in PLANT_CLASSES if item.plant == "pimentao"]
    inventory = {"revision": "test", "classes": {
        item.source_name: [{"name": f"{i}.jpg"} for i in range(5)] for item in classes}}
    monkeypatch.setattr(downloader, "load_inventory", lambda *args: inventory)
    monkeypatch.setattr(downloader, "fetch_bytes", lambda *args: image_bytes())
    first = tmp_path / "dataset"
    second = tmp_path / "experiment"
    downloader.download_dataset(5, first, 42, plants=["pimentao"])
    original = (tmp_path / "dataset_source.json").read_bytes()
    downloader.download_dataset(5, second, 42, plants=["pimentao"])
    assert (tmp_path / "dataset_source.json").read_bytes() == original
    assert read_json(tmp_path / "experiment_source.json")["status"] == "completed"


def test_resume_failure_removes_stale_success_record(tmp_path, monkeypatch):
    from app.core import plantvillage_dataset as downloader
    classes = [item for item in PLANT_CLASSES if item.plant == "pimentao"]
    inventory = {"revision": "test", "classes": {
        item.source_name: [{"name": f"{i}.jpg"} for i in range(5)] for item in classes}}
    monkeypatch.setattr(downloader, "load_inventory", lambda *args: inventory)
    monkeypatch.setattr(downloader, "fetch_bytes", lambda *args: image_bytes())
    output = tmp_path / "dataset"
    downloader.download_dataset(5, output, 42, plants=["pimentao"])
    corrupt = output / classes[0].name / "0.jpg"
    corrupt.write_bytes(b"corrupt")
    # No checksum in an old inventory: the decoder must still detect and repair it.
    downloader.download_dataset(5, output, 42, plants=["pimentao"])
    assert corrupt.read_bytes() == image_bytes()
    original = downloader.collect_image

    def fail(entry, folder, *args):
        if folder.name == classes[0].name and entry["name"] == "0.jpg":
            raise OSError("download failed")
        return original(entry, folder, *args)

    monkeypatch.setattr(downloader, "collect_image", fail)
    with pytest.raises(RuntimeError):
        downloader.download_dataset(5, output, 42, plants=["pimentao"])
    manifest = read_json(tmp_path / "dataset_source.json")
    assert len(manifest["files"]) == 9
    assert len(manifest["errors"]) == 1
