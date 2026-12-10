import base64
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from app.core.model import build_model
from app.core.storage import write_json
from app.settings import Settings
from test_application import image_bytes


@pytest.mark.parametrize("architecture, size", [("mobilenet_v3_small", 224), ("mobilenet_v3_large", 320)])
def test_inference_and_gradcam_follow_checkpoint_resolution(tmp_path, architecture, size):
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings)
    run_id = "a" * 32
    run = settings.runs_dir / run_id
    run.mkdir()
    classes = ["Uva - Saudável", "Uva - Podridão negra"]
    model = build_model(len(classes), architecture=architecture)
    checkpoint = {"state_dict": model.state_dict(), "classes": classes}
    if architecture != "mobilenet_v3_small":
        checkpoint.update(architecture=architecture, input_size=size)
    torch.save(checkpoint, run / "model.pt")
    write_json(run / "status.json", {"id": run_id, "status": "completed", "classes": classes, "split_counts": {}, "metrics": None})
    write_json(settings.active_model_file, {"id": run_id})
    files = {"file": ("leaf.png", image_bytes(), "image/png")}
    with TestClient(app) as client:
        response = client.post("/api/predictions", files=files, data={"mode": "leaf"})
        assert response.status_code == 200
        result = response.json()
        assert result["input_size"] == size
        encoded = result["activation_image"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as overlay:
            assert overlay.size == (size, size)
        page = client.post("/analisar", files=files, data={"mode": "leaf"})
        assert page.status_code == 200
        assert f"{size} × {size} pixels" in page.text
