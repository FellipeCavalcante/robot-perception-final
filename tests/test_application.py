import io
import logging
import time
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from app.api.training.schemas import TrainingRequest
from app.api.training.services.dataset_service import split_dataset
from app.core.model import build_model
from app.core.storage import write_json
from app.settings import Settings
from app.core.plant_classes import PLANT_CLASSES, class_name, is_healthy_class
from app.api.training.services.dataset_service import inspect_dataset


@pytest.fixture
def application(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    app.state.terminal_output = io.StringIO()
    logging.getLogger("app").handlers[0].setStream(app.state.terminal_output)
    return app


def image_bytes(color="green"):
    buffer = io.BytesIO()
    Image.new("RGB", (48, 48), color).save(buffer, format="PNG")
    return buffer.getvalue()


def populate_dataset(settings, names=("saudavel", "doente")):
    rng = np.random.default_rng(17)
    for name in names:
        folder = settings.dataset_dir / name
        folder.mkdir()
        for index in range(5):
            pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{index}.png")


def test_pages_and_untrained_model(application):
    with TestClient(application) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert "Prepare o primeiro modelo" in client.get("/").text
        assert client.get("/treinamentos").status_code == 200
        assert client.get("/api/model").status_code == 404
        assert client.get("/api/trainings/missing").status_code == 404
        response = client.post("/api/trainings", json={"epochs": 1})
        assert response.status_code == 422
        assert client.post("/api/trainings", json={"epochs": 0}).status_code == 422
        response = client.post("/api/predictions", files={"file": ("leaf.png", image_bytes(), "image/png")})
        assert response.status_code == 409


def test_upload_validation(application):
    application.state.settings.max_upload_bytes = 1024
    with TestClient(application) as client:
        assert client.post("/api/predictions", files={"file": ("fake.jpg", b"not an image", "image/jpeg")}).status_code == 422
        assert client.post("/api/predictions", files={"file": ("large.jpg", b"x" * 1025, "image/jpeg")}).status_code == 413
        response = client.post("/analisar", files={"file": ("fake.jpg", b"invalid", "image/jpeg")})
        assert response.status_code == 422
        assert "imagem válida" in response.text


def test_splits_are_disjoint_and_reproducible(application):
    settings = application.state.settings
    populate_dataset(settings)
    classes, splits, counts, duplicates = split_dataset(settings.dataset_dir, 42)
    assert len(classes) == 2
    assert duplicates == 0
    assert splits == split_dataset(settings.dataset_dir, 42)[1]
    groups = [{path for path, _ in values} for values in splits.values()]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert all(count == 1 for count in counts["test"].values())
    source = settings.dataset_dir / "saudavel" / "0.png"
    (settings.dataset_dir / "doente" / "duplicate.png").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="rótulos diferentes"):
        split_dataset(settings.dataset_dir, 42)


def test_training_prediction_and_persistence(application, monkeypatch):
    monkeypatch.setattr("app.api.training.services.training_service.build_model", lambda count, pretrained: build_model(count, pretrained=False))
    populate_dataset(application.state.settings, ("Tomato___healthy", "Pepper,_bell___Bacterial_spot"))
    with TestClient(application) as client:
        response = client.post("/api/trainings", json={"epochs": 1, "batch_size": 2})
        assert response.status_code == 202
        job_id = response.json()["id"]
        training_request_id = response.headers["x-request-id"]
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            job = client.get(f"/api/trainings/{job_id}").json()
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)
        assert job["status"] == "completed", job
        assert job["classes"] == ["Pimentão - Mancha bacteriana", "Tomate - Saudável"]
        assert job["metrics"]["test_samples"] == 2
        assert sum(map(sum, job["metrics"]["confusion_matrix"])) == 2
        assert client.get(f"/treinamentos/{job_id}").status_code == 200
        assert "Modelo disponível" in client.get("/").text
        response = client.post("/api/predictions", files={"file": ("leaf.png", image_bytes(), "image/png")})
        assert response.status_code == 200
        result = response.json()
        assert result["candidate_class"] in job["classes"]
        if result["status"] == "inconclusive":
            assert result["class_name"] is None
            assert result["is_healthy"] is None
        else:
            assert result["is_healthy"] == is_healthy_class(result["class_name"])
        assert sum(item["probability"] for item in result["probabilities"]) == pytest.approx(1)
        assert result["activation_image"].startswith("data:image/jpeg;base64,")
        assert client.post("/analisar", files={"file": ("leaf.png", image_bytes(), "image/png")}).status_code == 200
        logs = application.state.terminal_output.getvalue()
        training_lines = [line for line in logs.splitlines() if "[app.api.training.services.training_service]" in line and f"treinamento_id={job_id}" in line]
        assert any("Época concluída" in line for line in training_lines)
        assert any("modelo ativado" in line for line in training_lines)
        assert all(f"request_id={training_request_id}" in line for line in training_lines)
        assert "Análise concluída" in logs
    restored = create_app(application.state.settings)
    with TestClient(restored) as client:
        assert client.get("/api/model").json()["id"] == job_id


def test_conflict_and_failed_training_preserves_active_model(application, monkeypatch):
    populate_dataset(application.state.settings)
    service = application.state.training
    service.running = True
    with TestClient(application) as client:
        assert client.post("/api/trainings", json={"epochs": 1}).status_code == 409
        service.running = False
        write_json(service.settings.active_model_file, {"id": "a" * 32})

        def fail(*args, **kwargs):
            raise RuntimeError("Falha simulada no download dos pesos")

        monkeypatch.setattr("app.api.training.services.training_service.build_model", fail)
        job = service.start(TrainingRequest(epochs=1))
        service.shutdown()
        assert service.get_job(job["id"])["status"] == "failed"
        assert "Falha simulada" in service.get_job(job["id"])["error"]
        assert service.settings.active_model_file.read_text().find("a" * 32) >= 0


def test_request_logs_and_error_details(application):
    logging.getLogger("app").setLevel(logging.DEBUG)
    @application.get("/test-error")
    def fail():
        raise RuntimeError("Falha de teste da rota")

    with TestClient(application, raise_server_exceptions=False) as client:
        first = client.get("/health")
        second = client.post("/api/predictions", files={"file": ("fake.jpg", b"invalid", "image/jpeg")})
        assert first.headers["x-request-id"] != second.headers["x-request-id"]
        assert client.get("/test-error").status_code == 500
        logs = application.state.terminal_output.getvalue()
        for response in (first, second):
            lines = [line for line in logs.splitlines() if f"request_id={response.headers['x-request-id']}" in line]
            assert any("Requisição iniciada" in line for line in lines)
            assert any(f"status={response.status_code}" in line and "duracao_ms=" in line for line in lines)
        assert "Upload rejeitado" in logs
        assert "Traceback" in logs
        assert "Falha de teste da rota" in logs
        assert "status=500" in logs
        assert not (application.state.settings.data_dir / "logs").exists()


def test_default_logging_skips_routine_requests_but_keeps_failures(application):
    logging.getLogger("app").setLevel(logging.INFO)
    with TestClient(application) as client:
        for path in ("/", "/health", "/static/app.js", "/api/trainings"):
            response = client.get(path)
            assert response.status_code == 200
            assert response.headers["x-request-id"]
        assert client.get("/static/app.js", headers={"If-None-Match": client.get("/static/app.js").headers["etag"]}).status_code == 304
        output = application.state.terminal_output.getvalue()
        assert "Requisição iniciada" not in output
        assert "Requisição finalizada" not in output
        assert "Renderizando tela" not in output
        assert "Listando treinamentos" not in output
        response = client.post("/api/predictions", files={"file": ("fake.jpg", b"invalid", "image/jpeg")})
        assert response.status_code == 422
        output = application.state.terminal_output.getvalue()
        assert "Upload rejeitado" in output
        assert "status=422" in output
        assert response.headers["x-request-id"] in output


def test_portuguese_names_and_legacy_jobs(application):
    settings = application.state.settings
    populate_dataset(settings, ("Tomato___Early_blight", "Potato___Late_blight"))
    duplicate_folder = settings.dataset_dir / "Tomate - Pinta-preta"
    duplicate_folder.mkdir()
    original = next((settings.dataset_dir / "Tomato___Early_blight").glob("*.png"))
    shutil.copyfile(original, duplicate_folder / "duplicate.png")
    dataset = inspect_dataset(settings.dataset_dir)
    assert {item["name"] for item in dataset["classes"]} == {"Tomate - Pinta-preta", "Batata - Requeima"}
    classes, splits, counts, duplicates = split_dataset(settings.dataset_dir, 42)
    assert len(classes) == 2
    assert duplicates == 1
    assert sum(len(samples) for samples in splits.values()) == 10
    assert class_name("Morango - Saudável") == "Morango - Saudável"
    assert is_healthy_class("Tomato___healthy")
    assert is_healthy_class("Morango - Saudável")
    assert not is_healthy_class("Potato___Late_blight")
    assert class_name("minha_classe") == "minha_classe"
    job_id = "c" * 32
    job_folder = settings.runs_dir / job_id
    job_folder.mkdir()
    job = {
        "id": job_id, "created_at": "2026-01-01T00:00:00+00:00", "status": "completed",
        "classes": ["Tomato___Early_blight", "Potato___Late_blight"],
        "split_counts": {"test": {"Tomato___Early_blight": 1, "Potato___Late_blight": 1}},
        "metrics": {"classification_report": {"Tomato___Early_blight": {"precision": 0.5}, "accuracy": 0.5}, "confusion_matrix": [[1, 0], [1, 0]]},
    }
    write_json(job_folder / "status.json", job)
    write_json(settings.active_model_file, {"id": job_id})
    with TestClient(application) as client:
        for route in (f"/api/trainings/{job_id}", "/api/model"):
            result = client.get(route).json()
            assert result["classes"] == ["Tomate - Pinta-preta", "Batata - Requeima"]
            assert "Tomate - Pinta-preta" in result["metrics"]["classification_report"]
            assert result["metrics"]["confusion_matrix"] == [[1, 0], [1, 0]]
        assert client.get("/api/trainings").json()[0]["classes"] == ["Tomate - Pinta-preta", "Batata - Requeima"]
        assert "Tomato___Early_blight" not in client.get("/api/dataset").text
    assert "Tomato___Early_blight" in (job_folder / "status.json").read_text()


def test_downloader_selects_plants_and_uses_real_names(tmp_path, monkeypatch):
    from app.core import plantvillage_dataset as downloader

    requested = []

    def fake_inventory(output, classes):
        requested.extend(item.source_name for item in classes)
        return {"revision": "example-revision", "classes": {
            item.source_name: [{"name": f"{index}.jpg"} for index in range(5)] for item in classes
        }}

    output = tmp_path / "dataset"
    for item in PLANT_CLASSES:
        if item.plant != "pimentao":
            continue
        folder = output / item.name
        folder.mkdir(parents=True)
        for index in range(5):
            (folder / f"{index}.jpg").write_bytes(image_bytes())
    monkeypatch.setattr(downloader, "load_inventory", fake_inventory)
    downloader.download_dataset(500, output, 42, plants=["pimentao"])
    assert len(requested) == 2
    assert all("Pepper" in name for name in requested)
    from app.core.storage import read_json

    manifest = read_json(tmp_path / "dataset_source.json")
    assert len(manifest["files"]) == 10
    assert {item["name"] for item in manifest["classes"]} == {"Pimentão - Saudável", "Pimentão - Mancha bacteriana"}
    assert all("Pimentão - " in item["file"] for item in manifest["files"])
    assert manifest["status"] == "completed"
    assert all(item["selected"] == 5 for item in manifest["classes"])
    assert all(item["sha256"] for item in manifest["files"])


def test_collection_resumes_failures_and_repairs_corrupt_files(tmp_path, monkeypatch):
    import hashlib
    from app.core import plantvillage_dataset as downloader
    from app.core.storage import read_json

    content = image_bytes()
    git_sha = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    classes = [item for item in PLANT_CLASSES if item.plant == "pimentao"]
    inventory = {"revision": "example-revision", "classes": {
        item.source_name: [{"name": f"{index}.jpg", "git_sha": git_sha} for index in range(5)] for item in classes
    }}
    monkeypatch.setattr(downloader, "load_inventory", lambda *args: inventory)
    downloads = []

    def fetch(url):
        downloads.append(url)
        return content

    monkeypatch.setattr(downloader, "fetch_bytes", fetch)
    original = downloader.collect_image

    def fail_one(entry, folder, *args):
        if entry["name"] == "0.jpg" and folder.name == classes[0].name:
            raise OSError("Conexão interrompida")
        return original(entry, folder, *args)

    output = tmp_path / "dataset"
    monkeypatch.setattr(downloader, "collect_image", fail_one)
    with pytest.raises(RuntimeError, match="retomar"):
        downloader.download_dataset(5, output, 42, plants=["pimentao"], workers=2)
    manifest = read_json(tmp_path / "dataset_source.json")
    assert manifest["status"] == "failed"
    assert len(manifest["files"]) == 9
    assert len(manifest["errors"]) == 1
    (output / classes[0].name / "1.jpg").write_bytes(b"arquivo corrompido")
    monkeypatch.setattr(downloader, "collect_image", original)
    manifest = downloader.download_dataset(5, output, 42, plants=["pimentao"], workers=2)
    assert manifest["status"] == "completed"
    assert not manifest["errors"]
    assert len(manifest["files"]) == 10
    assert len(downloads) == 11
    assert (output / classes[0].name / "1.jpg").read_bytes() == content
