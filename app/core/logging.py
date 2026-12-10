import logging
import sys
from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

request_id = ContextVar("request_id", default="-")
logger = logging.getLogger(__name__)


class RequestContextFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id.get()
        return True


def setup_logging(settings):
    application_logger = logging.getLogger("app")
    application_logger.setLevel(logging.getLevelNamesMapping().get(settings.log_level, logging.INFO))
    application_logger.propagate = False
    for handler in application_logger.handlers[:]:
        application_logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] [request_id=%(request_id)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S%z",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(RequestContextFilter())
    application_logger.addHandler(handler)


class RequestLoggingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        identifier = uuid4().hex
        token = request_id.set(identifier)
        started = perf_counter()
        status = 500
        logger.debug("Requisição iniciada metodo=%s rota=%r", scope["method"], scope["path"])

        async def send_response(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", identifier.encode()))
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        except Exception:
            logger.exception("Erro ao processar requisição metodo=%s rota=%r", scope["method"], scope["path"])
            raise
        finally:
            level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.DEBUG
            logger.log(level, "Requisição finalizada metodo=%s rota=%r status=%s duracao_ms=%.2f",
                       scope["method"], scope["path"], status, (perf_counter() - started) * 1000)
            request_id.reset(token)
