from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.prediction.services.prediction_service import predict
from app.core.images import read_upload
from app.core.model import ModelUnavailableError

router = APIRouter(prefix="/api", tags=["Análise"])


@router.post("/predictions")
async def create_prediction(request: Request, file: UploadFile = File(...), mode: Literal["auto", "leaf"] = Form("auto")):
    image = await read_upload(file, request.app.state.settings)
    try:
        return await run_in_threadpool(predict, image, request.app.state.training, mode)
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
