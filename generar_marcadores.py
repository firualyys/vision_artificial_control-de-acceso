"""Genera los marcadores ArUco que identifican cada zona de la planta (para imprimir).

    python generar_marcadores.py
"""
import cv2
import numpy as np

from src.utils import cargar_yaml, ruta

cfg = cargar_yaml("config.yaml")["zonas"]
dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["diccionario_aruco"]))
carpeta = ruta("data/marcadores")
carpeta.mkdir(parents=True, exist_ok=True)
for mid, zona in cfg["marcadores"].items():
    m = cv2.aruco.generateImageMarker(dic, int(mid), 600)
    hoja = np.full((800, 700), 255, np.uint8)
    hoja[50:650, 50:650] = m
    cv2.putText(hoja, f"ZONA: {zona} (id {mid})", (50, 730), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    destino = carpeta / f"marcador_{mid}_{zona}.png"
    cv2.imwrite(str(destino), hoja)
    print(f"Generado {destino}")
