from app.api.prediction.controller import router as prediction_router
from app.api.system.controller import router as system_router
from app.api.training.controller import router as training_router
from app.views.controller import router as views_router


def register_api_routes(app):
    for router in (system_router, training_router, prediction_router, views_router):
        app.include_router(router)
