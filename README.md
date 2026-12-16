# SENTINEL v1.0 · Sistema de Detección de Personas No Autorizadas

Aplicación de visión por computadora para vigilancia industrial. Integra en un solo sistema:

| Módulo | Técnica | Para qué sirve |
|---|---|---|
| Detección de objetos | YOLOv8n (COCO) | Personas, mochilas, bolsos, maletas y celulares |
| Seguimiento multiobjeto | ByteTrack | ID por persona, tiempo en escena y trazado del recorrido |
| Reconocimiento facial | YuNet + SFace (OpenCV) | Distingue personal autorizado de desconocidos |
| Odometría visual | ORB + matriz esencial | Posición de la cámara de patrullaje y mapa del recorrido |
| Zonas | Marcadores ArUco | Detecta si la zona es restringida |
| Privacidad | Pixelado del rostro | Oculta al personal verificado y deja visibles a los intrusos |
| Calibración (opcional) | Tablero de ajedrez | Parámetros intrínsecos de la cámara |

## Instalación (Windows)

Usa una carpeta sin tildes ni caracteres especiales, por ejemplo `C:\proyectos\proyecto_vigilancia`.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python download_models.py
```

## Ejecución

```bash
streamlit run app.py
```

O doble clic en `iniciar_app.bat`. Se abre en el navegador (http://localhost:8501).

## Funciones del producto

| Pestaña | Qué ofrece |
|---|---|
| Monitoreo | Video en vivo con alertas emergentes y **alarma sonora** ante intrusiones |
| Personal autorizado | Registro biométrico con fotos y permisos por zona |
| Incidentes | Grabación anotada, bitácora, evidencias e **informe PDF** de cada sesión |
| Estadísticas | Alertas por día, hora, tipo y zona; personal más identificado |
| Métricas | FPS, tiempo por etapa y **precisión del reconocimiento facial** (FAR / FRR) |
| Configuración | Zonas, marcadores ArUco, reglas de alerta y umbral biométrico, sin editar archivos |
| Ayuda | Arquitectura del sistema y procedimiento de operación |

`iniciar_app.bat` abre SENTINEL como aplicación (ventana sin barra de direcciones) en Brave, Chrome o Edge.

## Uso

1. **Personal autorizado**: registra a cada persona con 3 a 5 fotos del rostro y marca las zonas a las que puede entrar.
2. **Monitoreo**: elige *Archivo de video* o *Cámara web* y pulsa *Iniciar*.
3. **Incidentes**: revisa el video anotado, la bitácora, el mapa, las capturas de evidencia y descarga el CSV o el ZIP.

## Tipos de alerta

| Alerta | Cuándo |
|---|---|
| PERSONA_NO_AUTORIZADA | El rostro no coincide con nadie registrado |
| ACCESO_INDEBIDO | Persona registrada en una zona restringida sin permiso |
| SIN_IDENTIFICAR | Persona en zona restringida que no pudo ser identificada a tiempo |
| MERODEO | Persona no verificada que permanece demasiado tiempo |

Los parámetros (umbrales, zonas, tiempos) están en `config.yaml`.

## Estructura

```
app.py              Interfaz gráfica (Streamlit)
main.py             Versión por consola: python main.py --fuente video.mp4
enroll.py           Registro de rostros por consola (opcional)
calibrate.py        Calibración de cámara (opcional)
generar_marcadores.py  Genera los marcadores ArUco de zonas
download_models.py  Descarga YOLO y los modelos faciales
config.yaml         Configuración
workers.yaml        Personal autorizado (lo llena la app)
src/                Módulos del sistema
data/workers/       Fotos del personal
outputs/            Resultados de cada sesión
```

## Gemelo digital 3D (three.js)

`simulacion_3d/planta_3d.html` es una simulación 3D de la planta (Almacén, Soldadura y Tableros eléctricos) con personal autorizado, un intruso, 4 cámaras CCTV, una cámara de patrullaje y los 3 marcadores ArUco. Se abre con doble clic, no necesita internet.

- Teclas `0`–`5` cambian de cámara; `espacio` pausa.
- **Grabar vista** descarga un video de la cámara elegida (sin cajas ni textos). Súbelo en `app.py → Monitoreo → Archivo de video`: YOLO detecta a las personas 3D, ByteTrack las sigue, se leen los ArUco y la grabación de patrullaje sirve para la odometría visual.
- El reconocimiento facial no es fiable con rostros 3D sintéticos: para la biometría usa video real o la cámara web.
- El código fuente está en `simulacion_3d/fuente/` (para regenerar el HTML: `npm install three esbuild` y `node build.js`).
