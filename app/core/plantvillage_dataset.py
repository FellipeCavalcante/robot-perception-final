import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import httpx

from app.core.images import decode_image
from app.core.plant_classes import PLANT_CLASSES, PLANTS
from app.core.storage import read_json, write_json
from app.settings import Settings

REPOSITORY = "spMohanty/PlantVillage-Dataset"
MAX_BYTES = 10 * 1024 * 1024
HTTP_CLIENT = httpx.Client(
    follow_redirects=True,
    timeout=httpx.Timeout(60, connect=20),
    limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
    headers={"User-Agent": "LeafVision-academic-project"},
)


def fetch_bytes(url, limit=MAX_BYTES):
    for attempt in range(3):
        try:
            content = bytearray()
            with HTTP_CLIENT.stream("GET", url) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    content.extend(chunk)
                    if len(content) > limit:
                        raise ValueError("Arquivo remoto excedeu o tamanho permitido.")
            return bytes(content)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except httpx.RequestError:
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def fetch_json(url):
    return json.loads(fetch_bytes(url, limit=25 * 1024 * 1024))


def load_inventory(output, selected_classes):
    path = output.parent / f"{output.name}_inventory.json"
    if path.exists():
        inventory = read_json(path)
        if inventory.get("repository") != REPOSITORY:
            raise ValueError("O inventário existente pertence a outra fonte.")
    else:
        revision = fetch_json(f"https://api.github.com/repos/{REPOSITORY}/commits/master")["sha"]
        raw = fetch_json(f"https://api.github.com/repos/{REPOSITORY}/contents/raw?ref={revision}")
        color = next(entry for entry in raw if entry["name"] == "color")
        tree = fetch_json(color["git_url"])
        if tree.get("truncated"):
            raise ValueError("A listagem de classes foi truncada pela fonte.")
        inventory = {"repository": REPOSITORY, "revision": revision,
                     "folders": {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "tree"}, "classes": {}}
        write_json(path, inventory)
    for item in selected_classes:
        if item.source_name in inventory["classes"]:
            continue
        sha = inventory["folders"].get(item.source_name)
        if not sha:
            raise ValueError(f"Classe não encontrada na fonte: {item.name}.")
        tree = fetch_json(f"https://api.github.com/repos/{REPOSITORY}/git/trees/{sha}")
        if tree.get("truncated"):
            raise ValueError(f"Listagem incompleta para {item.name}.")
        inventory["classes"][item.source_name] = [
            {"name": entry["path"], "git_sha": entry["sha"]}
            for entry in tree["tree"] if entry["type"] == "blob" and entry["path"].lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        write_json(path, inventory)
        print(f"Inventário: {item.name}: {len(inventory['classes'][item.source_name])} imagens disponíveis", flush=True)
    return inventory


def collect_image(entry, folder, source_name, revision, output):
    name = entry["name"]
    if Path(name).name != name:
        raise ValueError("Nome de arquivo inválido na fonte.")
    destination = folder / name
    source = f"https://raw.githubusercontent.com/{REPOSITORY}/{revision}/raw/color/{quote(source_name, safe='')}/{quote(name, safe='')}"
    content = destination.read_bytes() if destination.is_file() else None
    expected = entry.get("git_sha")

    def valid_checksum(value):
        return not expected or hashlib.sha1(f"blob {len(value)}\0".encode() + value).hexdigest() == expected

    reusable = False
    if content is not None and valid_checksum(content):
        try:
            decode_image(content)
            reusable = True
        except ValueError:
            pass
    if not reusable:
        content = fetch_bytes(source)
        if not valid_checksum(content):
            raise ValueError("O conteúdo baixado não corresponde ao arquivo da fonte.")
        decode_image(content)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(destination)
    return {"file": str(destination.relative_to(output)), "source": source, "git_sha": expected,
            "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def download_dataset(limit: int | None, output: Path, seed: int, plants=None, workers=8):
    selected_plants = set(plants if plants is not None else PLANTS)
    if selected_plants.difference(PLANTS) or not selected_plants:
        raise ValueError(f"Escolha plantas disponíveis: {', '.join(PLANTS)}.")
    if (limit is not None and limit < 5) or not 1 <= workers <= 16:
        raise ValueError("Use pelo menos 5 imagens por classe e entre 1 e 16 downloads simultâneos.")
    output.mkdir(parents=True, exist_ok=True)
    selected_classes = [item for item in PLANT_CLASSES if item.plant in selected_plants]
    inventory = load_inventory(output, selected_classes)
    revision = inventory["revision"]
    path = output.parent / f"{output.name}_source.json"
    previous = read_json(path) if path.exists() else {}
    records = {item["file"]: item for item in previous.get("files", [])}
    class_records = {item["source_name"]: item for item in previous.get("classes", [])}
    manifest = {"repository": REPOSITORY, "revision": revision, "seed": seed, "limit": limit,
                "plants": sorted(selected_plants), "status": "running", "errors": []}

    def checkpoint():
        manifest.update(files=list(records.values()), classes=list(class_records.values()),
                        updated_at=datetime.now(timezone.utc).isoformat())
        write_json(path, manifest)

    checkpoint()
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for item in selected_classes:
                folder = output / item.name
                legacy = output / item.source_name
                if legacy.is_dir():
                    folder = legacy
                folder.mkdir(parents=True, exist_ok=True)
                images = sorted(inventory["classes"][item.source_name], key=lambda image: image["name"])
                random.Random(f"{seed}:{item.source_name}").shuffle(images)
                existing = [image for image in images if (folder / image["name"]).is_file()]
                missing = [image for image in images if not (folder / image["name"]).is_file()]
                target = min(limit, len(images)) if limit is not None else len(images)
                selected = (existing + missing)[:target]
                if target < 5:
                    raise ValueError(f"A classe {item.name} tem menos de cinco imagens na fonte.")
                class_records[item.source_name] = {"name": item.name, "plant": item.plant_name,
                    "condition": item.condition, "source_name": item.source_name, "available": len(images), "selected": target}
                print(f"Coletando {item.name}: alvo={target}, disponíveis={len(images)}", flush=True)
                futures = {executor.submit(collect_image, entry, folder, item.source_name, revision, output): entry for entry in selected}
                for count, future in enumerate(as_completed(futures), 1):
                    try:
                        record = future.result()
                        records[record["file"]] = record
                    except Exception as exc:
                        failed_file = str((folder / futures[future]["name"]).relative_to(output))
                        records.pop(failed_file, None)
                        manifest["errors"].append({"class": item.name, "file": futures[future]["name"], "error": str(exc)})
                        print(f"Falha em {item.name}/{futures[future]['name']}: {exc}", flush=True)
                    if count % 100 == 0 or count == target:
                        print(f"{item.name}: {count}/{target}; falhas acumuladas={len(manifest['errors'])}", flush=True)
                        checkpoint()
        manifest["status"] = "failed" if manifest["errors"] else "completed"
        checkpoint()
    except BaseException:
        manifest["status"] = "interrupted"
        checkpoint()
        raise
    print(f"Coleta {manifest['status']}: {len(records)} arquivos registrados em {path}", flush=True)
    if manifest["errors"]:
        raise RuntimeError("Alguns arquivos falharam. Execute o mesmo comando para retomar a coleta.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Coleta folhas de 14 espécies do PlantVillage com nomes em português.")
    amount = parser.add_mutually_exclusive_group()
    amount.add_argument("--limit", type=int, default=500, help="Alvo por classe; usa todas quando houver menos imagens.")
    amount.add_argument("--all", action="store_true", help="Baixa todas as imagens das plantas selecionadas.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Settings().dataset_dir)
    parser.add_argument("--plants", nargs="+", choices=PLANTS, default=list(PLANTS))
    parser.add_argument("--workers", type=int, default=8, help="Downloads simultâneos, entre 1 e 16.")
    args = parser.parse_args()
    if args.limit < 5 or not 1 <= args.workers <= 16:
        parser.error("Use --limit >= 5 e --workers entre 1 e 16.")
    try:
        download_dataset(None if args.all else args.limit, args.output, args.seed, args.plants, args.workers)
    except Exception as exc:
        parser.exit(1, f"Falha na coleta: {exc}\nExecute o mesmo comando para retomar.\n")


if __name__ == "__main__":
    main()
