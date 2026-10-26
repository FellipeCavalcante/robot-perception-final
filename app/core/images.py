import io
import logging
import warnings

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)


def decode_image(content: bytes, max_pixels: int = 20_000_000) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Use uma imagem JPEG, PNG ou WebP.")
                if image.width * image.height > max_pixels:
                    raise ValueError("A imagem excede o limite de 20 milhões de pixels.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("O arquivo não contém uma imagem válida ou é grande demais.") from exc


async def read_upload(file: UploadFile, settings):
    logger.info("Recebendo imagem arquivo=%r tipo=%r", file.filename, file.content_type)
    try:
        content = await file.read(settings.max_upload_bytes + 1)
    finally:
        await file.close()
    if len(content) > settings.max_upload_bytes:
        logger.warning("Upload rejeitado: arquivo acima do limite bytes_limite=%s", settings.max_upload_bytes)
        raise HTTPException(413, "O arquivo deve ter no máximo 10 MB.")
    try:
        image = decode_image(content, settings.max_image_pixels)
        logger.info("Imagem validada bytes=%s largura=%s altura=%s", len(content), image.width, image.height)
        return image
    except ValueError as exc:
        logger.warning("Upload rejeitado: %s", exc)
        raise HTTPException(422, str(exc)) from exc
