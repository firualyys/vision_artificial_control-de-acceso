"""Anonimización de rostros según la política de privacidad."""
import cv2

from .rostros import DESCONOCIDO
from .utils import recortar_caja, region_cabeza


def anonimizar(img, caja, metodo="pixelado"):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = recortar_caja(caja, w, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = img[y1:y2, x1:x2]
    if metodo == "gaussiano":
        k = max(15, ((x2 - x1) // 3) | 1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    else:
        peq = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
        img[y1:y2, x1:x2] = cv2.resize(peq, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def debe_anonimizar(politica, identidad):
    """identidad: None (pendiente), DESCONOCIDO o el nombre de un trabajador."""
    verificado = identidad not in (None, DESCONOCIDO)
    return {
        "desconocidos": not verificado,   # privacidad por defecto
        "verificados": verificado,
        "todos": True,
        "ninguno": False,
    }.get(politica, False)


def aplicar_privacidad(img, tracks, estados, cfg):
    h, w = img.shape[:2]
    for t in tracks:
        est = estados[t.id]
        if debe_anonimizar(cfg["politica"], est.identidad):
            # Gracias al tracking se anonimiza en TODOS los frames,
            # aunque el detector de rostros no se ejecute en cada uno.
            caja = est.caja_rostro if est.caja_rostro_fresca else region_cabeza(t.box, w, h, alto=0.25, margen=0.12)
            anonimizar(img, caja, cfg["metodo"])
