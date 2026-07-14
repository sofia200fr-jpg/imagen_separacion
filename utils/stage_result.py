"""
Tipo de resultado compartido por todas las etapas del pipeline.

Cada etapa (parser de prompt, YOLO, detector guiado, SAM2, LaMa, ordering,
export) devuelve un StageResult en vez de lanzar excepciones sueltas. El
pipeline decide, según el status, si continúa, degrada a un modo más simple,
o aborta esa imagen puntual (nunca aborta el batch completo por un error
en una sola imagen).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class Status(str, Enum):
    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class StageResult:
    status: Status
    stage: str
    message: str = ""
    data: Any = None
    elapsed_seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in (Status.SUCCESS, Status.WARNING)

    @property
    def failed(self) -> bool:
        return self.status == Status.ERROR

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "status": self.status.value,
            "message": self.message,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            **self.extra,
        }

    @staticmethod
    def ok_result(stage: str, data: Any = None, message: str = "",
                  elapsed_seconds: float = 0.0, **extra) -> "StageResult":
        return StageResult(Status.SUCCESS, stage, message, data, elapsed_seconds, extra)

    @staticmethod
    def warn_result(stage: str, data: Any = None, message: str = "",
                     elapsed_seconds: float = 0.0, **extra) -> "StageResult":
        return StageResult(Status.WARNING, stage, message, data, elapsed_seconds, extra)

    @staticmethod
    def error_result(stage: str, message: str = "",
                      elapsed_seconds: float = 0.0, **extra) -> "StageResult":
        return StageResult(Status.ERROR, stage, message, None, elapsed_seconds, extra)
