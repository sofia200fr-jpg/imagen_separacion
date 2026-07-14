# PRD — Descomponedor de Escenas para Animación (Hyperframe-ready)

## 0. Por qué este PRD es distinto al anterior

El hilo original terminaba proponiendo una "plataforma" con 5-6 detectores corriendo en paralelo, cadena de fallback LaMa→SDXL→FLUX, fusión de 3 modelos de profundidad, un grafo de escena con relaciones padre/hijo, y un "motor de aprendizaje" que ajusta reglas solo. Es una lista de deseos, no una arquitectura para 8GB de RAM en CPU. Los problemas concretos:

- **SDXL y FLUX en CPU con 8GB de RAM no son usables como "fallback automático".** Cada inferencia tarda entre 1 y 5+ minutos por imagen (a veces no cargan directamente por falta de RAM). Si el requisito es "rápido", esto queda descartado de v1, punto.
- **Correr 5 detectores (YOLO + Grounding DINO + Florence2 + OWLv2 + DETR) secuencialmente** multiplica el tiempo total por 5, y cada uno tiene que cargar y liberar de memoria. Eso no es "robusto", es lento. Para el 90% de los casos (fotos con personas, animales, objetos, productos) un solo detector con segmentación bien elegido cubre casi todo.
- **SAM2 sobre toda la imagen es la parte más pesada del pipeline anterior.** Si usas un modelo de detección+segmentación que ya te da máscara (YOLO11-seg), no necesitas SAM2 en el camino rápido. Se puede dejar SAM2 como *modo opcional de refinamiento*, no como paso obligatorio.
- **Depth Anything + MiDaS + GeoWizard "fusionados"** es tiempo extra por una mejora marginal. El ordenamiento de capas (z-index) se puede resolver con un solo modelo de profundidad (opcional) o con una heurística simple (tamaño + posición vertical), que además es instantánea.
- **El grafo de escena, el sistema de aprendizaje local, los 6 exportadores (Three.js, Godot, Unity, Unreal)** no aportan nada al objetivo real, que es Hyperframe. Son trabajo que no se va a usar.

Este documento define **lo que sí se construye**: un pipeline secuencial, con un modelo por etapa, pensado para 8GB RAM/CPU, rápido, y que entrega exactamente lo necesario para animar.

---

## 1. Objetivo

Dada una imagen cualquiera, obtener:

1. **N imágenes PNG con fondo transparente**, una por cada elemento detectado (persona, animal, objeto, etc.).
2. **Una imagen de fondo limpio** (la escena original sin los elementos recortados, reconstruida donde estaban).
3. **Un `scene.json`** con la posición y tamaño relativo (en % respecto al lienzo original) de cada elemento, para reconstruir la composición exacta y poder animarla (zoom, paneo, parallax, transiciones) en Hyperframe.

No es un "Photoshop automático" ni un motor de escenas 3D. Es un separador de capas rápido y confiable para el 90% de los casos reales, con límites conocidos y documentados (sección 9).

### 1.1 Asunción de formato de imagen — fija en v1

Todas las imágenes de entrada se generan con Nano Banana en relación de aspecto **16:9**. Esto es una asunción de diseño, no un detalle menor:

- El sistema **no necesita lógica para detectar ni adaptarse a otras relaciones de aspecto** en v1. Se asume 16:9 en todo el pipeline (cálculo de porcentajes, canvas de `scene.json`, exportación).
- Las resoluciones de trabajo recomendadas (múltiplos exactos de 16:9): `1920×1080`, `2560×1440`, `1280×720`.
- Si en el futuro se necesita soportar otra relación de aspecto, el cambio es acotado (el canvas y los porcentajes ya son relativos), pero **no está contemplado ni se testea en v1**.

---

## 2. Entrada del sistema

### 2.1 Por qué esto se agrega

La imagen se genera con Nano Banana a partir de una descripción de texto escrita por el usuario, estructurada por capas (sujeto central, instrumentos, gráficos de fondo, fondo estructural). Eso es información semántica de altísima calidad que existe *antes* de correr cualquier modelo de visión — sería un desperdicio no guardarla y no usarla. Por eso el sistema de adquisición no es "una imagen suelta en una carpeta": es una imagen **junto con el prompt que la generó**, identificada por un id.

### 2.2 Estructura de carpetas por imagen

Cada imagen que entra al sistema vive en su propia carpeta, nombrada con su `id`, dentro de una ruta base de entrada configurable (`input_root` en `config.yaml`):

```
input_root/
├── manifest.json                      # array con TODAS las imágenes registradas
│
├── img_0001/
│   └── original.jpg                   # la imagen generada por Nano Banana
│
├── img_0002/
│   └── original.png
│
└── img_0003/
    └── original.jpg
```

### 2.3 `manifest.json` — esquema exacto

Un único array JSON en la raíz de `input_root`, con un objeto por imagen:

```json
[
  {
    "id": "img_0001",
    "prompt": "Elemento Principal (Sujeto Central): Hombre sentado... Instrumentos y Objetos Musicales (Capa Media): Batería acústica ubicada en el costado derecho... Guitarra eléctrica negra (estilo Les Paul)... Elementos Gráficos y Arte de Fondo: Número '1' gigante en azul... Fondo Estructural: pared texturizada blanca/gris con textura de hormigón...",
    "path": "img_0001/original.jpg"
  }
]
```

- `id`: identificador único de la imagen (también nombre de su carpeta).
- `prompt`: el texto completo usado para generarla en Nano Banana. Este campo alimenta el "Modo Guiado por Prompt" (sección 4.3 / 10).
- `path`: ruta **relativa** a `input_root` donde está el archivo de imagen.

El pipeline lee `manifest.json`, itera por cada objeto, resuelve `path` contra `input_root`, y usa `prompt` como contexto adicional para esa imagen puntual. Si `prompt` viene vacío o no existe, el sistema corre en modo detección ciega normal (sin degradar ni fallar).

### 2.4 Salida por imagen

```
output_root/
└── img_0001/
    ├── original.jpg
    ├── background_clean.png
    ├── assets/
    │   ├── obj_001_persona.png
    │   └── ...
    ├── scene.json
    ├── scene_hints.json
    └── report.json
```

---

## 3. Arquitectura (v1)

Todo secuencial, un modelo cargado a la vez, liberado apenas termina su etapa.

```
manifest.json → { id, prompt, path }
      │
0. Parser de prompt (si "prompt" existe)
   → genera scene_hints.json (elementos esperados, capa sugerida, ubicación aprox.)
   → sin IA pesada: reglas de texto (parsing determinístico de la estructura del prompt)
      │
1. Preprocesamiento (normalizar EXIF; se asume 16:9, no hay detección de aspecto)
      │
2. Detección + Segmentación en un solo paso
   → YOLO11-seg (n o s)  [carga → infiere → guarda máscaras → libera]
      │
3. (Solo si "prompt" trajo hints de elementos que YOLO no reconoce)
   → Detector guiado por texto (Grounding DINO / OWL-v2), con una lista CORTA
     y dirigida de 5-10 prompts (no en modo exhaustivo genérico)
   [carga → detecta solo esas clases → libera]
      │
4. (Opcional, solo si confianza baja o se pidió refinar bordes)
   → SAM2 Hiera Tiny, aplicado SOLO sobre las cajas ya detectadas
   [carga → refina → guarda → libera]
      │
5. Recorte de cada objeto a PNG con canal alfa (a partir de la máscara)
      │
6. Reconstrucción del fondo
   → LaMa (único modelo, sin SDXL/FLUX)  [carga → inpaint → guarda → libera]
      │
7. Orden de capas (z-index)
   → si hay scene_hints.json: se usa el z-index sugerido por el prompt
   → si no hay prompt: heurística por defecto (posición Y + área) — instantánea
   → o Depth Anything V2 Small, SOLO si se activa modo "profundidad"
      │
8. Generación de scene.json + copia de assets
      │
Carpeta de salida lista para Hyperframe
```

**Regla de memoria:** nunca hay dos modelos de IA cargados en RAM al mismo tiempo.

---

## 4. Modelos elegidos y por qué

| Etapa | Modelo | Por qué este y no otro |
|---|---|---|
| Parser de prompt | Reglas de texto | Milisegundos, sin IA pesada. |
| Detección + máscara | **YOLO11n-seg** | Bbox + máscara en una sola pasada, evita SAM2 sobre toda la imagen. 0.5-2s en CPU. |
| Detección guiada por texto (condicional) | **Grounding DINO / OWL-v2**, lista corta | Solo para lo que YOLO no reconoce; 5-10 términos puntuales, no búsqueda abierta. |
| Refinamiento de bordes (opcional) | **SAM2 Hiera Tiny**, por objeto | Mejora bordes finos (pelo). Desactivable para máxima velocidad. |
| Fondo | **LaMa** (o OpenCV rápido) | Único modelo de inpainting viable en CPU/8GB con tiempos razonables. |
| Profundidad / orden de capas | Hints del prompt → heurística → Depth Anything (opcional) | El prompt ya agrupa por capa; es gratis y confiable. |

**Lo que NO entra en v1:** Grounding DINO/Florence2/OWLv2/DETR corriendo siempre a ciegas; SDXL/FLUX fallback; grafo de escena, aprendizaje local, multi-exportador 3D; captioning de imagen final (el prompt de generación ya es más preciso).

---

## 5. Flujo detallado con tiempos estimados (CPU, 8GB RAM, imagen 16:9 tipo 1920×1080)

| Paso | Tiempo aprox. |
|---|---|
| Parseo del prompt → scene_hints.json | <0.1s |
| Carga y normalización de imagen | <0.5s |
| YOLO11n-seg (detección + máscaras) | 1–3s |
| Detector guiado por texto (condicional) | +1–3s |
| SAM2 tiny (opcional, por objeto) | +0.5–1.5s por objeto |
| Recorte a PNG con alfa | <0.5s por objeto |
| LaMa (inpainting del fondo) | 2–6s |
| Orden de capas (hints/heurística) | instantáneo |
| Orden de capas (Depth Anything, opcional) | +2–4s |
| Generación de JSON + guardado | <0.5s |

**Total realista sin extras:** 5-12s por imagen con 4-8 objetos. Con detector guiado: +1-3s. Con SAM2+Depth: 15-30s.

**Medido en la corrida de prueba real (sección 4 del README):** 5.5s total, 1 CPU / 4GB RAM, sin detector guiado por texto operativo (bloqueado por red del entorno de prueba, no por el pipeline).

---

## 6. Salida del sistema — esquemas exactos

### `scene.json`

```json
{
  "id": "img_0001",
  "source_image": "original.jpg",
  "aspect_ratio": "16:9",
  "canvas": {"width": 1920, "height": 1080},
  "background": "background_clean.png",
  "objects": [
    {
      "id": "obj_001",
      "label": "persona",
      "confidence": 0.97,
      "source": "yolo",
      "file": "assets/obj_001_persona.png",
      "bbox_px": [220, 150, 670, 1040],
      "position_percent": {"x": 11.4, "y": 13.8, "width": 23.4, "height": 82.4},
      "center_percent": {"x": 23.1, "y": 55.0},
      "z_index": 2,
      "z_index_source": "prompt_hint",
      "occlusion_estimated": false
    }
  ]
}
```

### `scene_hints.json`

```json
{
  "id": "img_0001",
  "expected_elements": [
    {"name": "hombre sentado", "layer": "sujeto_central", "suggested_z_index": 2, "location_hint": "centro"}
  ],
  "unmatched_by_yolo": ["número 1 gigante en esténcil azul", "micrófono con soporte"]
}
```

---

## 7. Requisitos no funcionales

1. **Memoria:** un solo modelo cargado a la vez. Pico esperado 3.5–6GB según resolución.
2. **Reanudable:** por `id` de imagen; se retoma sin reprocesar imágenes ya terminadas.
3. **Configuración por archivo** (`config.yaml`), sin tocar código.
4. **Manejo de errores sin excepciones sueltas:** SUCCESS/WARNING/ERROR por etapa.
5. **Log y reporte:** `report.json` con tiempos, cantidad de objetos, warnings.

---

## 8. Estructura de proyecto

```
scene_decomposer/
├── main.py
├── config.yaml
├── pipeline.py
├── memory_manager.py
├── ingestion/ (manifest_reader.py, prompt_parser.py)
├── detection/ (yolo_seg.py, text_guided.py)
├── segmentation/ (sam2_refine.py)
├── inpainting/ (lama.py)
├── depth/ (depth_anything.py)
├── ordering/ (heuristic_zindex.py, prompt_zindex.py)
├── export/ (scene_json.py, assets_writer.py)
├── cache/, models/, output/
```

---

## 9. Limitaciones conocidas

- Objetos totalmente tapados no se pueden reconstruir.
- Objetos que cubren gran parte del encuadre: el fondo se reconstruye de forma plausible, no exacta.
- Objetos transparentes/finos (vidrio, humo, pelo, redes): máscaras imperfectas, marcado en report.json.
- El detector guiado por texto funciona mejor con sustantivos concretos que con texturas difusas.
- El z-index del prompt puede tener empates (misma capa); se desempata con heurística.
- Aspect ratio fijo en 16:9; otras relaciones se procesan igual pero los porcentajes pueden no ser exactos.
- Clases no vistas por YOLO y no mencionadas en el prompt siguen dependiendo de detección ciega.

---

## 10. Modo Guiado por Prompt

No es un analizador de imagen (captioning): es un parser de texto sobre el prompt de generación, ya escrito por el usuario. Resuelve: vocabulario cerrado de YOLO, agrupamiento por capa gratis, y checklist de validación (`unmatched_by_yolo`). Requiere que el prompt venga estructurado en secciones + viñetas.

---

## 11. Roadmap opcional (fuera de v1)

- Modo "exhaustivo": Grounding DINO general sin prompt.
- Modo "profundidad real": Depth Anything V2 siempre.
- Modo "alta fidelidad de bordes": SAM2 en todos los objetos.
- Normalización de prompt con modelo de texto liviano.
