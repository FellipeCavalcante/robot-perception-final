import copy
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from app.api.training.services.dataset_service import LeafDataset, load_leaf_groups, split_dataset
from app.core.model import ModelCache, build_model, image_transform
from app.core.plant_classes import training_names
from app.core.storage import read_json, write_json

logger = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).isoformat()


class TrainingService:
    def __init__(self, settings):
        self.settings = settings
        self.model_cache = ModelCache()
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leafvision")
        self.running = False
        torch.set_num_threads(2)
        torch.hub.set_dir(str(Path(os.getenv("TORCH_HOME", str(settings.data_dir / "torch"))) / "hub"))
        for job in self.list_jobs():
            if job["status"] in {"queued", "running"}:
                job.update(status="interrupted", error="O servidor foi encerrado antes de concluir o treinamento.", finished_at=now())
                self.save(job)
                logger.warning("Treinamento marcado como interrompido treinamento_id=%s", job["id"])

    def shutdown(self):
        self.executor.shutdown(wait=True)

    def job_path(self, job_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise FileNotFoundError("Treinamento não encontrado.")
        return self.settings.runs_dir / job_id / "status.json"

    def get_job(self, job_id):
        path = self.job_path(job_id)
        try:
            job = read_json(path)
            if job["id"] != job_id or job["status"] not in {"queued", "running", "completed", "failed", "interrupted"}:
                raise ValueError("Identificador ou situação inválidos.")
            return training_names(job)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.warning("Registro de treinamento indisponível arquivo=%s erro=%s", path, exc)
            raise FileNotFoundError("Treinamento não encontrado ou com registro inválido.") from exc

    def save(self, job):
        write_json(self.job_path(job["id"]), job)

    def list_jobs(self):
        jobs = []
        for path in self.settings.runs_dir.glob("*/status.json"):
            try:
                job = self.get_job(path.parent.name)
                if not isinstance(job.get("created_at"), str):
                    raise ValueError("Data de criação ausente.")
                jobs.append(job)
            except (FileNotFoundError, ValueError) as exc:
                logger.warning("Registro ignorado no histórico arquivo=%s erro=%s", path, exc)
        return sorted(jobs, key=lambda job: job["created_at"], reverse=True)

    def active_model(self):
        if not self.settings.active_model_file.exists():
            return None
        try:
            job = self.get_job(read_json(self.settings.active_model_file)["id"])
            if job["status"] != "completed":
                raise ValueError("O treinamento ativo não foi concluído.")
            return job
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Referência ao modelo ativo indisponível erro=%s", exc)
            return None

    def start(self, config):
        with self.lock:
            if self.running:
                logger.warning("Treinamento rejeitado: já existe uma execução em andamento")
                raise RuntimeError("Já existe um treinamento em andamento.")
            logger.info("Preparando base para treinamento epocas=%s lote=%s taxa_aprendizado=%s semente=%s",
                        config.epochs, config.batch_size, config.learning_rate, config.seed)
            try:
                classes, splits, counts, duplicates = split_dataset(self.settings.dataset_dir, config.seed)
            except ValueError as exc:
                logger.warning("Base rejeitada para treinamento: %s", exc)
                raise
            logger.info("Base preparada classes=%s treino=%s validacao=%s teste=%s duplicatas_removidas=%s",
                        len(classes), len(splits["train"]), len(splits["validation"]), len(splits["test"]), duplicates)
            job_id = uuid4().hex
            leaf_groups = load_leaf_groups(self.settings.dataset_dir)
            (self.settings.runs_dir / job_id).mkdir()
            job = {
                "id": job_id, "status": "queued", "created_at": now(), "finished_at": None,
                "config": config.model_dump(), "classes": classes, "split_counts": counts,
                "duplicates_removed": duplicates, "history": [], "metrics": None, "error": None,
                "split_strategy": "leaf_groups" if leaf_groups is not None else "images",
            }
            self.save(job)
            write_json(self.settings.runs_dir / job_id / "split.json", {
                key: [{"file": str(Path(path).relative_to(self.settings.dataset_dir)), "label": classes[label],
                       "leaf_group": leaf_groups[Path(path).relative_to(self.settings.dataset_dir).as_posix()] if leaf_groups is not None else None}
                      for path, label in samples]
                for key, samples in splits.items()
            })
            self.running = True
            logger.info("Treinamento agendado treinamento_id=%s", job_id)
            self.executor.submit(copy_context().run, self.train, job, splits)
            return job

    def train(self, job, splits):
        try:
            job["status"] = "running"
            self.save(job)
            logger.info("Treinamento iniciado treinamento_id=%s; carregando pesos MobileNetV3", job["id"])
            torch.manual_seed(job["config"]["seed"])
            model = build_model(len(job["classes"]), pretrained=True)
            loaders = {
                name: DataLoader(LeafDataset(samples, image_transform(name == "train")),
                                 batch_size=job["config"]["batch_size"], shuffle=name == "train", num_workers=0)
                for name, samples in splits.items()
            }
            optimizer = torch.optim.Adam(model.classifier[-1].parameters(), lr=job["config"]["learning_rate"])
            loss_fn = nn.CrossEntropyLoss()
            best_accuracy = -1
            best_state = None
            for epoch in range(job["config"]["epochs"]):
                model.eval()
                model.classifier.train()
                total_loss = 0
                for images, labels in loaders["train"]:
                    optimizer.zero_grad()
                    logits = model(images)
                    loss = loss_fn(logits, labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(labels)
                actual, predicted = self.evaluate(model, loaders["validation"])
                accuracy = float(accuracy_score(actual, predicted))
                job["history"].append({"epoch": epoch + 1, "train_loss": total_loss / len(splits["train"]), "validation_accuracy": accuracy})
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_state = copy.deepcopy(model.state_dict())
                    job["best_epoch"] = epoch + 1
                self.save(job)
                logger.info("Época concluída treinamento_id=%s epoca=%s/%s loss=%.4f acuracia_validacao=%.4f",
                            job["id"], epoch + 1, job["config"]["epochs"], job["history"][-1]["train_loss"], accuracy)
            model.load_state_dict(best_state)
            logger.info("Avaliando melhor época no conjunto de teste treinamento_id=%s melhor_epoca=%s", job["id"], job["best_epoch"])
            actual, predicted = self.evaluate(model, loaders["test"])
            labels = list(range(len(job["classes"])))
            job["metrics"] = {
                "test_accuracy": float(accuracy_score(actual, predicted)),
                "validation_accuracy": best_accuracy,
                "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
                "classification_report": classification_report(actual, predicted, labels=labels, target_names=job["classes"], output_dict=True, zero_division=0),
                "test_samples": len(actual),
            }
            model_path = self.settings.runs_dir / job["id"] / "model.pt"
            torch.save({"state_dict": best_state, "classes": job["classes"]}, model_path)
            active = self.active_model()
            keep_field_model = bool(active and active.get("split_strategy") == "mixed_domains")
            job.update(status="completed", finished_at=now(), auto_activated=not keep_field_model)
            self.save(job)
            if keep_field_model:
                logger.info("Treinamento concluído treinamento_id=%s; modelo avaliado com PlantDoc mantido ativo=%s",
                            job["id"], active["id"])
            else:
                write_json(self.settings.active_model_file, {"id": job["id"]})
                logger.info("Treinamento concluído e modelo ativado treinamento_id=%s acuracia_teste=%.4f arquivo=%s",
                            job["id"], job["metrics"]["test_accuracy"], model_path)
        except Exception as exc:
            logger.exception("Falha no treinamento %s", job["id"])
            job.update(status="failed", error=str(exc), finished_at=now())
            self.save(job)
        finally:
            with self.lock:
                self.running = False

    @staticmethod
    def evaluate(model, loader):
        model.eval()
        actual, predicted = [], []
        with torch.no_grad():
            for images, labels in loader:
                actual.extend(labels.tolist())
                predicted.extend(model(images).argmax(dim=1).tolist())
        return actual, predicted
