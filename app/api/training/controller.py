import logging

from fastapi import APIRouter, HTTPException, Request

from app.api.training.schemas import TrainingRequest
from app.api.training.services.dataset_service import inspect_dataset

router = APIRouter(prefix="/api", tags=["Treinamento"])
logger = logging.getLogger(__name__)


@router.get("/dataset")
def dataset(request: Request):
    result = inspect_dataset(request.app.state.settings.dataset_dir)
    logger.debug("Consultando base classes=%s imagens=%s", len(result["classes"]), result["total"])
    return result


@router.post("/trainings", status_code=202)
def start_training(config: TrainingRequest, request: Request):
    try:
        return request.app.state.training.start(config)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/trainings")
def list_trainings(request: Request):
    jobs = request.app.state.training.list_jobs()
    logger.debug("Listando treinamentos total=%s", len(jobs))
    return jobs


@router.get("/trainings/{job_id}")
def get_training(job_id: str, request: Request):
    try:
        job = request.app.state.training.get_job(job_id)
        logger.debug("Consultando treinamento treinamento_id=%s situacao=%s", job["id"], job["status"])
        return job
    except FileNotFoundError as exc:
        raise HTTPException(404, "Treinamento não encontrado.") from exc


@router.get("/model")
def active_model(request: Request):
    model = request.app.state.training.active_model()
    if model is None:
        logger.warning("Consulta ao modelo ativo: nenhum modelo disponível")
        raise HTTPException(404, "Nenhum modelo treinado.")
    logger.debug("Consultando modelo ativo modelo_id=%s", model["id"])
    return model
