"""Utilidades comunes: carga de configuración, rutas y geometría de cajas."""
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parent.parent


def ruta(p):
    """Convierte una ruta relativa del config en absoluta respecto al proyecto."""
    p = Path(p)
    return p if p.is_absolute() else RAIZ / p


def cargar_yaml(path):
    with open(ruta(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def recortar_caja(box, w, h):
    x1, y1, x2, y2 = [int(v) for v in box]
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def region_cabeza(box, w, h, alto=0.22, margen=0.18):
    """Parte superior de la caja de una persona (aprox. la cabeza)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return recortar_caja((x1 + margen * bw, y1, x2 - margen * bw, y1 + alto * bh), w, h)


def region_torso(box, w, h):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return recortar_caja((x1 + 0.2 * bw, y1 + 0.22 * bh, x2 - 0.2 * bw, y1 + 0.60 * bh), w, h)


def matriz_k_aproximada(w, h):
    """K razonable cuando no hay calibración (FOV horizontal ~ 60-65°)."""
    f = 0.9 * w
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
