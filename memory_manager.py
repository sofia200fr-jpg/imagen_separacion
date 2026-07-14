"""
memory_manager.py

Regla de oro del PRD (seccion 3): nunca hay dos modelos de IA cargados en RAM
al mismo tiempo. `model_context` es un context manager generico: recibe una
funcion "loader" (que carga el modelo y devuelve el objeto listo para usar),
lo entrega al bloque `with`, y al salir del bloque (incluso si hubo excepcion)
libera la referencia y fuerza garbage collection + liberacion de cache de
torch si esta disponible.

Uso:
    with model_context("yolo11n-seg", load_yolo) as model:
        resultados = model.predict(...)
    # aca abajo el modelo ya esta liberado de RAM
"""
from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from typing import Callable

from utils.logging_utils import get_logger

log = get_logger()


def _release_torch_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@contextmanager
def model_context(name: str, loader: Callable[[], object]):
    """
    Carga un modelo con `loader()`, lo entrega, y lo libera al salir del bloque.
    Loggea tiempo de carga y de vida del modelo para trazabilidad de rendimiento.
    """
    t0 = time.time()
    log.info(f"[memory_manager] Cargando modelo: {name} ...")
    model = loader()
    load_time = time.time() - t0
    log.info(f"[memory_manager] {name} cargado en {load_time:.2f}s")

    t_use_start = time.time()
    try:
        yield model
    finally:
        use_time = time.time() - t_use_start
        log.info(f"[memory_manager] Liberando modelo: {name} (uso: {use_time:.2f}s)")
        try:
            del model
        except UnboundLocalError:
            pass
        gc.collect()
        _release_torch_cache()


class OptionalDependencyError(Exception):
    """Se lanza cuando una dependencia opcional (torch, transformers, sam2, etc.)
    no esta instalada o no se pudo descargar el checkpoint (sin internet)."""
    pass
