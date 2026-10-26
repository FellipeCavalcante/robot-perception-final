from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.settings import Settings
from app.core.logging import RequestLoggingMiddleware, setup_logging

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    from app.api.routes import register_api_routes
    from app.api.training.services.training_service import TrainingService

    settings = settings or Settings()
    settings.prepare()
    setup_logging(settings)
    training = TrainingService(settings)

    @asynccontextmanager
    async def lifespan(app):
        logger.info("Aplicação iniciada diretorio_dados=%s", settings.data_dir)
        try:
            yield
        finally:
            logger.info("Encerrando aplicação e aguardando treinamentos pendentes")
            training.shutdown()
            logger.info("Aplicação encerrada")

    app = FastAPI(title="LeafVision", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.training = training
    app.add_middleware(RequestLoggingMiddleware)
    app.state.templates = Jinja2Templates(directory=str(settings.views_dir / "templates"))
    app.mount("/static", StaticFiles(directory=settings.views_dir / "static"), name="static")
    register_api_routes(app)
    return app
