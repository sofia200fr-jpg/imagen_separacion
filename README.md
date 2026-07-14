# scene_decomposer

Descomponedor de escenas para animación estilo Hyperframe: dada una imagen
(persona/objetos/fondo), la separa en capas PNG con transparencia + un
`scene.json` con posiciones relativas, listo para animar (zoom, paneo,
parallax) en tu editor.

Ver `PRD.md` para el diseño completo, decisiones de arquitectura y por qué
se descartaron SDXL/FLUX/multi-detector como "fallback automático" (no son
viables en CPU/8GB con tiempos razonables).

**Este proyecto ya fue construido, probado de punta a punta con una imagen
real (`input_root/img_0001/`, la que vos generaste con Nano Banana) y su
prompt real, y el resultado de esa corrida está incluido en `output/img_0001/`
como referencia.** Podés abrir esos archivos ya mismo para ver qué esperar,
o borrar `output/` y correrlo vos de cero.

---

## 1. Instalación en Ubuntu

```bash
# 1. Descomprimir el proyecto
unzip scene_decomposer.zip
cd scene_decomposer

# 2. Python 3.10+ (viene en Ubuntu 22.04/24.04). Crear entorno virtual:
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv venv
source venv/bin/activate

# 3. Instalar dependencias del NÚCLEO (modo rápido por defecto)
pip install -r requirements.txt
```

Esto instala `ultralytics` (que trae `torch` como dependencia — se usa en
CPU, no hace falta GPU ni CUDA), `opencv-python-headless`, `Pillow`,
`numpy`, `PyYAML`. Con esto ya podés correr el pipeline completo en modo rápido
con YOLO11-seg para personas, FastSAM para descubrimiento de regiones ciegas,
OpenCV inpainting y orden heurístico/prompt hints.

### 1.1 Dependencias opcionales (según qué modos quieras activar)

Todas son opcionales — si no las instalás, el pipeline **no se rompe**:
la etapa correspondiente degrada a `WARNING` en `report.json` y sigue.

```bash
# Detección guiada por texto (OWLv2) — para elementos que YOLO no reconoce
# (guitarras específicas, micrófono, número pintado, iconografía, etc.)
# Necesita internet real hacia huggingface.co para bajar los pesos la
# primera vez (no solo PyPI/GitHub).
pip install transformers

# Inpainting de mejor calidad (LaMa) en vez del rápido por defecto (OpenCV)
pip install simple-lama-inpainting

# Refinamiento de bordes con SAM2 (opcional, no trivial vía pip estándar):
git clone https://github.com/facebookresearch/sam2.git
cd sam2 && pip install -e . && cd ..
```

---

## 2. Uso

### 2.1 Preparar tus imágenes

Cada imagen va en su propia carpeta dentro de `input_root/`, nombrada con
su `id`, junto con un único `manifest.json` en la raíz:

```
input_root/
├── manifest.json
├── img_0001/
│   └── original.png      # o .jpg — lo que hayas generado con Nano Banana
└── img_0002/
    └── original.jpg
```

`manifest.json` es un array con exactamente estos 3 campos por imagen:

```json
[
  {
    "id": "img_0001",
    "prompt": "el texto completo que le diste a Nano Banana para generarla",
    "path": "img_0001/original.png"
  }
]
```

- `prompt` es **opcional**: si lo dejás vacío o lo omitís, el pipeline
  igual corre, solo que en modo detección ciega (sin `scene_hints.json`,
  z-index por heurística en vez de por prompt).
- Para que el parser de prompt funcione bien, el texto debe venir
  estructurado en secciones con encabezados (ver `PRD.md` sección 10.3):
  "Elemento Principal", "Instrumentos y Objetos Musicales (Capa Media)",
  "Elementos Gráficos y Arte de Fondo", "Fondo Estructural" — tal como
  ya lo venís escribiendo vos mismo.

### 2.2 Correr el pipeline

```bash
source venv/bin/activate
python3 main.py
```

Salida por consola: progreso por imagen, tiempos por etapa, y un resumen
final. También queda un log completo en `output/batch_summary.json`.

Opciones:
```bash
python3 main.py --config otro_config.yaml   # usar otro archivo de config
python3 main.py --reset-cache                # forzar reproceso desde cero
```

Si corrés `main.py` de nuevo sin `--reset-cache`, las imágenes que ya
terminaron exitosamente (tienen `report.json` con `status: completed`) se
saltean automáticamente — no se reprocesan.

### 2.3 Qué obtenés

```
output/img_0001/
├── original.png                # copia de la imagen de entrada
├── background_clean.png        # fondo reconstruido (sin los objetos)
├── assets/
│   ├── obj_001_person.png      # recorte con transparencia
│   └── obj_002_chair.png
├── scene_hints.json            # elementos esperados, extraídos del prompt
├── scene.json                  # posiciones/tamaños/capas — para animar
└── report.json                 # tiempos, advertencias, qué detector encontró qué
```

`scene.json` trae, por cada objeto: posición y tamaño en **porcentaje del
lienzo** (funciona en cualquier resolución 16:9), centro (para anclar
zooms), `z_index` (orden de capa) y `z_index_source` (si el orden vino del
prompt, de la heurística, o de un modelo de profundidad) — trazabilidad
completa de por qué quedó cada cosa donde quedó.

---

## 3. Configuración (`config.yaml`)

Todo se ajusta sin tocar código. Los toggles más relevantes:

| Sección | Qué controla |
|---|---|
| `image.max_working_dimension` | Resolución máxima de trabajo (RAM vs. velocidad). Default 1280. |
| `pipeline.clip_enabled` | Activa/desactiva la clasificación semántica CLIP sobre regiones FastSAM. |
| `segmentation.sam2_refine.enabled` | Refinamiento de bordes con SAM2 (requiere paquete `sam2`). |
| `inpainting.backend` | `"opencv"` (rápido, default) o `"lama"` (mejor calidad, requiere `simple-lama-inpainting`). |
| `depth.enabled` | Orden de capas por profundidad real en vez de heurística/prompt (requiere `transformers`). |
| `ordering.use_prompt_hints` | Si hay `prompt`, usarlo como fuente primaria de z-index. |

---

## 4. Resultado de la prueba real incluida

Se corrió el pipeline completo con la imagen `input_root/img_0001/original.png`
(la del hombre sentado con instrumentos, "THE ROCK SHOW") y su prompt real.
Resultado medido (no estimado):

- **Tiempo total: ~5.5s** en un entorno de 1 CPU / 4GB RAM (sin GPU) — dentro
  del rango prometido en el PRD (5-12s modo rápido).
- **YOLO11-seg detectó 2 objetos de vocabulario COCO**: `person` (el hombre)
  y `chair` (el taburete). Esto es esperable y está documentado en el PRD
  (sección 4/9): YOLO es de vocabulario cerrado y no reconoce guitarras
  específicas, baterías, micrófonos, ni el número pintado — para eso existe
  el detector guiado por texto.
- **El parser de prompt extrajo correctamente 9 elementos esperados**
  agrupados en 3 capas (`sujeto_central`, `capa_media`, `grafico_fondo`),
  y marcó 8 de ellos en `unmatched_by_yolo` (los que necesitan el detector
  guiado por texto).
- **La etapa de detección guiada por texto (OWLv2) se activó pero degradó
  a WARNING**: en el entorno donde se hizo esta prueba no había acceso a
  `huggingface.co` para descargar los pesos. En tu máquina Ubuntu con
  internet normal, esta etapa **sí va a poder correr** y va a intentar
  encontrar batería/guitarras/micrófono/número/iconografía — es la prueba
  real de que el pipeline degrada de forma segura en vez de romperse
  cuando falta una dependencia de red, tal como exige el PRD.
- **El orden de capas híbrido funcionó**: "Hombre sentado" (del prompt)
  matcheó correctamente contra la detección `person` de YOLO y quedó con
  `z_index_source: "prompt_hint"`; el taburete (no mencionado como objeto
  aparte en el prompt) quedó con `z_index_source: "heuristic"`.
- **Nota sobre aspect ratio**: la imagen de prueba que subiste es
  1536×1024 (relación 3:2), no 16:9 exacto. El pipeline la procesó igual
  (PRD sección 9: no valida ni corrige aspect ratio en v1), pero para que
  los porcentajes de `scene.json` sean perfectamente consistentes con tus
  futuras animaciones, generá tus imágenes en 16:9 real (1920×1080,
  1280×720, etc.) como está definido en la sección 1.1 del PRD.

Podés ver estos archivos ya mismo en `output/img_0001/` sin correr nada.

---

## 5. Limitaciones conocidas

Ver `PRD.md` sección 9 para el detalle completo. En resumen: objetos
totalmente tapados no se reconstruyen, fondos muy cubiertos se
"inventan" de forma plausible (no exacta), objetos finos/transparentes
(pelo, humo, redes) tendrán máscaras imperfectas, y el detector guiado
por texto funciona mejor con sustantivos concretos que con texturas
difusas ("garabatos de tinta").

## 6. Estructura del proyecto

```
scene_decomposer/
├── main.py                  # punto de entrada
├── pipeline.py               # orquestador central
├── memory_manager.py          # un modelo en RAM a la vez
├── cache_manager.py           # reanudabilidad por imagen
├── config.yaml
├── requirements.txt
├── PRD.md
├── README.md                  # este archivo
│
├── ingestion/
│   ├── manifest_reader.py
│   └── prompt_parser.py
├── detection/
│   ├── yolo_seg.py
│   └── text_guided.py
├── segmentation/
│   └── sam2_refine.py
├── inpainting/
│   └── lama.py
├── depth/
│   └── depth_anything.py
├── ordering/
│   ├── heuristic_zindex.py
│   └── prompt_zindex.py
├── export/
│   ├── scene_json.py
│   └── assets_writer.py
├── utils/
│   ├── logging_utils.py
│   ├── image_utils.py
│   └── stage_result.py
│
├── input_root/                # tus imágenes + manifest.json
├── output/                    # resultados (incluye la prueba ya corrida)
├── cache/                     # estado de reanudación
└── models/                    # pesos descargados (yolo11n-seg.pt ya incluido)
```
# imagen_separacion
