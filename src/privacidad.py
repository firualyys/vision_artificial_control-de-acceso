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


def ampliar_caja(caja, w, h, lado=0.15, arriba=0.15, abajo=0.30):
    """Agranda la caja del rostro para cubrir también frente, orejas, boca y mentón."""
    x1, y1, x2, y2 = caja
    bw, bh = x2 - x1, y2 - y1
    return recortar_caja((x1 - lado * bw, y1 - arriba * bh, x2 + lado * bw, y2 + abajo * bh), w, h)


def _a_relativa(caja, box):
    """Posición del rostro como fracción de la caja de la persona (para seguirlo con el tracking)."""
    bx1, by1, bx2, by2 = box
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    x1, y1, x2, y2 = caja
    return ((x1 - bx1) / bw, (y1 - by1) / bh, (x2 - bx1) / bw, (y2 - by1) / bh)


def _a_absoluta(rel, box):
    bx1, by1, bx2, by2 = box
    bw, bh = bx2 - bx1, by2 - by1
    return (bx1 + rel[0] * bw, by1 + rel[1] * bh, bx1 + rel[2] * bw, by1 + rel[3] * bh)


def _union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def aplicar_privacidad(img, tracks, estados, cfg):
    h, w = img.shape[:2]
    alto = cfg.get("alto_cabeza", 0.35)       # fracción superior de la caja de la persona
    margen = cfg.get("margen_cabeza", 0.10)   # recorte lateral de esa región
    for t in tracks:
        est = estados[t.id]
        if not debe_anonimizar(cfg["politica"], est.identidad):
            continue
        # Gracias al tracking se anonimiza en TODOS los frames,
        # aunque el detector de rostros no se ejecute en cada uno.
        if est.caja_rostro_fresca:
            caja = ampliar_caja(est.caja_rostro, w, h)
            # Se recuerda dónde estaba el rostro dentro de la caja de la persona
            est.rostro_relativo = _a_relativa(caja, t.box)
        else:
            # Ya confirmada la identidad, YuNet deja de ejecutarse. Se cubre la cabeza estimada
            # (35 % superior de la caja) unida a la última posición conocida del rostro, que se
            # mueve junto con la caja de la persona gracias al tracking.
            # Si la caja toca el borde superior de la imagen, la persona está cortada y su rostro
            # queda más abajo dentro de la caja: entonces se cubre el 60 % superior.
            alto_k = cfg.get("alto_cabeza_cortada", 0.60) if t.box[1] <= 0.02 * h else alto
            caja = region_cabeza(t.box, w, h, alto=alto_k, margen=margen)
            rel = getattr(est, "rostro_relativo", None)
            if rel is not None:
                caja = recortar_caja(_union(caja, _a_absoluta(rel, t.box)), w, h)
        anonimizar(img, caja, cfg["metodo"])
