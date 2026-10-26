import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.api.prediction.services.prediction_service import predict
from app.api.training.schemas import TrainingRequest
from app.api.training.services.dataset_service import inspect_dataset
from app.core.images import read_upload

router = APIRouter(include_in_schema=False)
logger = logging.getLogger(__name__)


def render(request, template, status_code=200, **context):
    logger.info("Renderizando tela template=%s status=%s", template, status_code)
    return request.app.state.templates.TemplateResponse(request=request, name=template, context=context, status_code=status_code)


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    return render(request, "index.html", model=request.app.state.training.active_model())


@router.post("/analisar", response_class=HTMLResponse)
async def analyze(request: Request, file: UploadFile = File(...)):
    try:
        image = await read_upload(file, request.app.state.settings)
        result = await run_in_threadpool(predict, image, request.app.state.training)
        return render(request, "result.html", result=result)
    except (HTTPException, FileNotFoundError) as exc:
        return render(request, "index.html", status_code=exc.status_code if isinstance(exc, HTTPException) else 409,
                      model=request.app.state.training.active_model(), error=exc.detail if isinstance(exc, HTTPException) else str(exc))


@router.get("/treinamentos", response_class=HTMLResponse)
def training_page(request: Request):
    return render(request, "training.html", dataset=inspect_dataset(request.app.state.settings.dataset_dir), jobs=request.app.state.training.list_jobs())


@router.post("/treinamentos", response_class=HTMLResponse)
def train(request: Request, epochs: int = Form(10), batch_size: int = Form(16), learning_rate: float = Form(0.001), seed: int = Form(42)):
    try:
        job = request.app.state.training.start(TrainingRequest(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed))
        return RedirectResponse(f"/treinamentos/{job['id']}", status_code=303)
    except (ValueError, RuntimeError, ValidationError) as exc:
        logger.warning("Formulário de treinamento rejeitado: %s", exc)
        return render(request, "training.html", status_code=409 if isinstance(exc, RuntimeError) else 422,
                      dataset=inspect_dataset(request.app.state.settings.dataset_dir), jobs=request.app.state.training.list_jobs(), error=str(exc))


@router.get("/treinamentos/{job_id}", response_class=HTMLResponse)
def training_detail(job_id: str, request: Request):
    try:
        job = request.app.state.training.get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Treinamento não encontrado.") from exc
    return render(request, "training_detail.html", job=job)
