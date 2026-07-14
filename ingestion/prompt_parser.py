# -*- coding: utf-8 -*-
"""
ingestion/prompt_parser.py

Modo Guiado por Prompt (PRD seccion 10). Esto NO es un modelo de vision
mirando la imagen: es un parser de texto sobre el prompt que el usuario ya
escribio para generar la imagen con Nano Banana (manifest.json -> "prompt").
Reglas deterministicas, sin IA pesada. Costo: milisegundos.

Requisito de formato (PRD 10.3): el prompt debe venir minimamente
estructurado en secciones (encabezados tipo "Elemento Principal",
"Instrumentos y Objetos Musicales (Capa Media)", "Elementos Graficos y Arte
de Fondo", "Fondo Estructural") con items tipo "Nombre: descripcion.".
Si el prompt no trae ese formato, se degrada a un modo mas simple
(split por oraciones) documentado abajo, no se rompe.
"""
from __future__ import annotations

import re
import unicodedata

from utils.stage_result import StageResult

# -----------------------------------------------------------------------
# 1. Encabezados de capa reconocidos -> (layer_key, z_index)
#    Se buscan por regex, sin distinguir mayusculas/acentos.
#    NOTA: "iconografia" NO es un encabezado propio: colisiona con items
#    reales como "Iconografia Rockera"; ese contenido ya cae bajo
#    "elementos graficos" / "capas posteriores".
# -----------------------------------------------------------------------
_LAYER_HEADERS: list[tuple[str, str, int]] = [
    (r"elemento\s+principal", "sujeto_central", 2),
    (r"sujeto\s+central", "sujeto_central", 2),
    (r"instrumentos\s+y\s+objetos\s+musicales", "capa_media", 1),
    (r"capa\s+media", "capa_media", 1),
    (r"elementos\s+graficos\s+y\s+arte\s+de\s+fondo", "grafico_fondo", 0),
    (r"elementos\s+graficos", "grafico_fondo", 0),
    (r"capas\s+posteriores", "grafico_fondo", 0),
    (r"fondo\s+estructural", "fondo_base", -1),   # -1 = no es objeto, es el fondo
    (r"pared\s+textur", "fondo_base", -1),
]

# -----------------------------------------------------------------------
# 2. Ubicacion: patrones largos primero (mas especificos), luego combinables
# -----------------------------------------------------------------------
_LOCATION_PHRASES: list[tuple[str, str]] = [
    (r"esquina\s+superior\s+derecha", "arriba derecha"),
    (r"esquina\s+superior\s+izquierda", "arriba izquierda"),
    (r"esquina\s+inferior\s+derecha", "abajo derecha"),
    (r"esquina\s+inferior\s+izquierda", "abajo izquierda"),
    (r"arriba\s+a\s+la\s+derecha", "arriba derecha"),
    (r"arriba\s+a\s+la\s+izquierda", "arriba izquierda"),
    (r"abajo\s+a\s+la\s+derecha", "abajo derecha"),
    (r"abajo\s+a\s+la\s+izquierda", "abajo izquierda"),
    (r"costado\s+derecho", "derecha"),
    (r"costado\s+izquierdo", "izquierda"),
    (r"centro\s+exacto", "centro"),
    (r"parte\s+superior\s+derecha", "arriba derecha"),
    (r"parte\s+superior\s+izquierda", "arriba izquierda"),
    (r"parte\s+inferior\s+derecha", "abajo derecha"),
    (r"parte\s+inferior\s+izquierda", "abajo izquierda"),
]
_DISPERSED_WORDS = re.compile(r"dispersa|dispersos|esparcid|distribuid", re.IGNORECASE)
_VERTICAL_WORDS = [("arriba", "arriba"), ("superior", "arriba"), ("abajo", "abajo"), ("inferior", "abajo")]
_HORIZONTAL_WORDS = [("izquierda", "izquierda"), ("derecha", "derecha")]
_CENTER_WORDS = [("centro", "centro"), ("central", "centro")]

# -----------------------------------------------------------------------
# 3. Vocabulario cerrado de YOLO (COCO-80) + sinonimos ES minimos, para
#    estimar (heuristica, no perfecta) que elementos SI reconoceria YOLO
#    de forma nativa y cuales quedan en unmatched_by_yolo.
# -----------------------------------------------------------------------
_COCO_ES_SYNONYMS: dict[str, str] = {
    "persona": "person", "hombre": "person", "mujer": "person", "nino": "person",
    "nina": "person", "sujeto": "person", "gente": "person",
    "perro": "dog", "gato": "cat", "caballo": "horse", "vaca": "cow",
    "oveja": "sheep", "pajaro": "bird", "ave": "bird",
    "bicicleta": "bicycle", "moto": "motorcycle", "motocicleta": "motorcycle",
    "auto": "car", "coche": "car", "camion": "truck", "autobus": "bus", "bus": "bus",
    "silla": "chair", "sofa": "couch", "sillon": "couch", "mesa": "dining table",
    "cama": "bed", "inodoro": "toilet", "televisor": "tv", "tv": "tv",
    "laptop": "laptop", "notebook": "laptop", "telefono": "cell phone",
    "celular": "cell phone", "microondas": "microwave", "horno": "oven",
    "refrigerador": "refrigerator", "heladera": "refrigerator", "libro": "book",
    "reloj": "clock", "florero": "vase", "tijera": "scissors",
    "osito": "teddy bear", "botella": "bottle", "copa": "wine glass",
    "taza": "cup", "mochila": "backpack", "paraguas": "umbrella",
    "cartera": "handbag", "bolso": "handbag", "corbata": "tie",
    "maleta": "suitcase", "banana": "banana", "manzana": "apple",
    "pizza": "pizza", "torta": "cake", "planta": "potted plant",
    "sandwich": "sandwich",
}


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _norm(s: str) -> str:
    return _strip_accents(s).lower().strip()


def _guess_coco_match(name: str) -> str | None:
    n = _norm(name)
    for es_word, coco_label in _COCO_ES_SYNONYMS.items():
        if es_word in n:
            return coco_label
    return None


def _extract_location_hint(text: str) -> str:
    n = _norm(text)
    for pattern, label in _LOCATION_PHRASES:
        if re.search(pattern, n):
            return label
    if _DISPERSED_WORDS.search(n):
        return "dispersa"
    vert = next((label for kw, label in _VERTICAL_WORDS if kw in n), None)
    horiz = next((label for kw, label in _HORIZONTAL_WORDS if kw in n), None)
    if vert and horiz:
        return f"{vert} {horiz}"
    if vert:
        return vert
    if horiz:
        return horiz
    if any(kw in n for kw, _ in _CENTER_WORDS):
        return "centro"
    return "sin_ubicacion"


_ITEM_HEADER_RE = re.compile(
    r"([A-ZÁÉÍÓÚÑ][^:.\n]{2,70}):"  # "Nombre corto:" al inicio de un item
)


def _is_layer_header_text(name: str) -> bool:
    """True si `name` es (o contiene) el propio encabezado de una capa,
    en cualquier variante de redaccion — para no colarlo como item real."""
    n = _norm(name)
    return any(re.search(pattern, n) for pattern, _, _ in _LAYER_HEADERS)


def _split_layer_sections(prompt: str) -> list[tuple[str, int, str]]:
    """
    Encuentra las posiciones de los encabezados de capa conocidos en el texto
    y devuelve una lista de (layer_key, z_index, texto_de_la_seccion).
    Si no se encuentra NINGUN encabezado, devuelve una unica seccion
    "sin_clasificar" con z_index por defecto (1) y todo el texto.
    """
    matches = []
    for pattern, layer_key, z in _LAYER_HEADERS:
        for m in re.finditer(pattern, prompt, flags=re.IGNORECASE):
            matches.append((m.start(), layer_key, z))

    if not matches:
        return [("sin_clasificar", 1, prompt)]

    matches.sort(key=lambda t: t[0])
    # Fusionar encabezados consecutivos que resuelven a la misma capa (p.ej.
    # "Elemento Principal (Sujeto Central)" matchea dos patrones distintos
    # pero es UN solo titulo): si el ultimo encabezado guardado tiene la
    # misma layer_key que el actual, se descarta el actual.
    dedup = []
    for pos, layer_key, z in matches:
        if dedup and dedup[-1][1] == layer_key:
            continue
        dedup.append((pos, layer_key, z))

    sections = []
    for i, (pos, layer_key, z) in enumerate(dedup):
        end = dedup[i + 1][0] if i + 1 < len(dedup) else len(prompt)
        sections.append((layer_key, z, prompt[pos:end]))
    return sections


def _extract_items_from_section(section_text: str) -> list[tuple[str, str]]:
    """
    Devuelve lista de (nombre_item, texto_descripcion) dentro de una seccion,
    usando el patron "Nombre corto: descripcion." (formato de vineta/bullet).
    Si no encuentra ningun item con ese patron, cae a split por oraciones.
    """
    header_matches = list(_ITEM_HEADER_RE.finditer(section_text))
    items = []
    if header_matches:
        for i, m in enumerate(header_matches):
            name = m.group(1).strip(" -*\u2022")
            # Evita capturar el propio encabezado de capa (en cualquier
            # variante de redaccion) como si fuera un item real.
            if _is_layer_header_text(name):
                continue
            start = m.end()
            end = header_matches[i + 1].start() if i + 1 < len(header_matches) else len(section_text)
            desc = section_text[start:end].strip()
            if len(name.split()) <= 12:  # nombres de item son cortos; frases largas no son "nombre"
                items.append((name, desc))
        if items:
            return items

    # Fallback: sin bullets detectables -> partir por oraciones
    sentences = re.split(r"(?<=[.;])\s+", section_text)
    for sent in sentences:
        sent = sent.strip(" -*\u2022:")
        if len(sent) < 4:
            continue
        words = sent.split()
        name = " ".join(words[:6])
        items.append((name, sent))
    return items


def parse_prompt_to_hints(prompt: str, image_id: str) -> dict:
    """
    Punto de entrada principal. Devuelve el dict con el esquema exacto de
    scene_hints.json (PRD seccion 6).
    """
    sections = _split_layer_sections(prompt)

    expected_elements = []
    background_hint_parts = []

    for layer_key, z_index, section_text in sections:
        items = _extract_items_from_section(section_text)
        if layer_key == "fondo_base":
            # No es un objeto recortable: es el fondo mismo. Se guarda como
            # contexto textual para el inpainting/reporte, no como elemento.
            background_hint_parts.append(section_text.strip())
            continue
        for name, desc in items:
            clean_name = name.strip(" .:")
            if not clean_name or _is_layer_header_text(clean_name):
                continue
            location_hint = _extract_location_hint(desc)
            expected_elements.append({
                "name": clean_name,
                "layer": layer_key,
                "suggested_z_index": z_index,
                "location_hint": location_hint,
                "matched_coco_class": _guess_coco_match(clean_name),
            })

    unmatched_by_yolo = [
        el["name"] for el in expected_elements if el["matched_coco_class"] is None
    ]

    return {
        "id": image_id,
        "expected_elements": expected_elements,
        "unmatched_by_yolo": unmatched_by_yolo,
        "background_hint": " ".join(background_hint_parts).strip() or None,
    }


def parse_prompt_stage(prompt: str | None, image_id: str) -> StageResult:
    """Wrapper para el pipeline: devuelve StageResult en vez del dict crudo."""
    import time
    t0 = time.time()

    if not prompt or not prompt.strip():
        return StageResult.warn_result(
            stage="prompt_parser",
            data=None,
            message="Sin 'prompt' en el manifest para esta imagen; "
                    "se continua en modo deteccion ciega (sin scene_hints).",
            elapsed_seconds=time.time() - t0,
        )

    try:
        hints = parse_prompt_to_hints(prompt, image_id)
        n = len(hints["expected_elements"])
        n_unmatched = len(hints["unmatched_by_yolo"])
        return StageResult.ok_result(
            stage="prompt_parser",
            data=hints,
            message=f"{n} elementos esperados extraidos del prompt "
                    f"({n_unmatched} probablemente fuera del vocabulario de YOLO).",
            elapsed_seconds=time.time() - t0,
        )
    except Exception as e:  # el parser de texto nunca deberia tumbar el batch
        return StageResult.warn_result(
            stage="prompt_parser",
            data=None,
            message=f"No se pudo parsear el prompt ({e}); se continua sin scene_hints.",
            elapsed_seconds=time.time() - t0,
        )
