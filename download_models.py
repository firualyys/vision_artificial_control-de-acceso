"""Descarga los modelos preentrenados necesarios.

    python download_models.py
"""
import urllib.request

from src.utils import ruta

MODELOS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "yolov8n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "yolov8n-pose.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt",
}

carpeta = ruta("models")
carpeta.mkdir(exist_ok=True)
for nombre, url in MODELOS.items():
    destino = carpeta / nombre
    if destino.exists() and destino.stat().st_size > 10_000:
        print(f"[ok] {nombre} ya existe")
        continue
    print(f"Descargando {nombre} ...")
    urllib.request.urlretrieve(url, destino)
    tam = destino.stat().st_size
    if tam < 10_000:
        raise SystemExit(f"La descarga de {nombre} parece incorrecta ({tam} bytes). Descárgalo manualmente de:\n{url}")
    print(f"[ok] {nombre} ({tam / 1e6:.1f} MB)")
