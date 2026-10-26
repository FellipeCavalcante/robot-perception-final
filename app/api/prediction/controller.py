from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.prediction.services.prediction_service import predict
from app.core.images import read_upload

router = APIRouter(prefix="/api", tags=["Análise"])


@router.post("/predictions")
async def create_prediction(request: Request, file: UploadFile = File(...)):
    image = await read_upload(file, request.app.state.settings)
    try:
        return await run_in_threadpool(predict, image, request.app.state.training)
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc
