import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    project_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("LEAFVISION_DATA_DIR", "data")).resolve())
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    confidence_threshold: float = 0.70
    log_level: str = field(default_factory=lambda: os.getenv("LEAFVISION_LOG_LEVEL", "INFO").upper())

    @property
    def views_dir(self):
        return self.project_dir / "app" / "views"

    @property
    def dataset_dir(self):
        return self.data_dir / "dataset"

    @property
    def runs_dir(self):
        return self.data_dir / "runs"

    @property
    def active_model_file(self):
        return self.data_dir / "active_model.json"

    def prepare(self):
        for path in (self.dataset_dir, self.runs_dir):
            path.mkdir(parents=True, exist_ok=True)
