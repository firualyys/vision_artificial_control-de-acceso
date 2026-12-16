"""Construcción de la base de rostros (embeddings) a partir de data/workers/<Nombre>/."""
import cv2
import numpy as np

from .rostros import ReconocedorFacial
from .utils import ruta

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def carpeta_trabajador(nombre):
    return ruta("data/workers") / nombre


def listar_fotos(nombre):
    c = carpeta_trabajador(nombre)
    return sorted(p for p in c.iterdir() if p.suffix.lower() in EXT) if c.exists() else []


def leer_imagen(p):
    # imdecode admite rutas con tildes o ñ en Windows (cv2.imread no)
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def construir_base(cfg_rostros):
    """Devuelve ({nombre: (fotos_validas, fotos_totales)}, mensaje_error)."""
    rec = ReconocedorFacial({**cfg_rostros, "habilitado": True, "base_datos": "__no_cargar__.npz"})
    if not rec.habilitado:
        return {}, "Faltan los modelos de rostro: ejecuta  python download_models.py"
    raiz = ruta("data/workers")
    raiz.mkdir(parents=True, exist_ok=True)
    nombres, embs, reporte = [], [], {}
    for carpeta in sorted(p for p in raiz.iterdir() if p.is_dir()):
        fotos = listar_fotos(carpeta.name)
        validas = 0
        for p in fotos:
            img = leer_imagen(p)
            if img is None:
                continue
            if max(img.shape[:2]) > 1280:
                f = 1280 / max(img.shape[:2])
                img = cv2.resize(img, None, fx=f, fy=f)
            caras = rec.detectar(img)
            if len(caras) == 0:
                continue
            cara = caras[np.argmax(caras[:, 2] * caras[:, 3])]
            embs.append(rec.embedding(img, cara))
            nombres.append(carpeta.name)
            validas += 1
        reporte[carpeta.name] = (validas, len(fotos))
    destino = ruta(cfg_rostros["base_datos"])
    if embs:
        np.savez(destino, nombres=np.array(nombres), embeddings=np.array(embs, np.float32))
    elif destino.exists():
        destino.unlink()          # nadie registrado: borrar la base antigua
    return reporte, None
