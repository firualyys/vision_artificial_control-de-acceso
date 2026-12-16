"""Estadísticas históricas, métricas de rendimiento y evaluación de la biometría facial."""
import json
import time

import cv2
import numpy as np
import pandas as pd

from .base_rostros import leer_imagen, listar_fotos
from .rostros import ReconocedorFacial
from .utils import ruta


# ------------------------------------------------------------------ sesiones
def fecha_sesion(carpeta):
    try:
        return pd.to_datetime(carpeta.name, format="ejecucion_%Y%m%d_%H%M%S")
    except ValueError:
        return pd.NaT


def cargar_sesiones():
    """Tabla con el resumen de cada sesión de vigilancia (una fila por carpeta outputs/ejecucion_*)."""
    filas = []
    for c in sorted(ruta("outputs").glob("ejecucion_*")):
        f = c / "resumen.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        alertas = sum(n for t, n in r.get("eventos_por_tipo", {}).items() if t != "IDENTIFICADO")
        filas.append({
            "carpeta": c, "inicio": fecha_sesion(c), "camara": r.get("camara", "—"),
            "duracion_s": r.get("duracion_video_s", 0), "frames": r.get("frames", 0),
            "fps": r.get("fps_promedio_proceso", 0), "personas": r.get("personas_distintas", 0),
            "no_autorizadas": r.get("personas_no_autorizadas", 0), "alertas": alertas,
        })
    return pd.DataFrame(filas)


def cargar_eventos():
    """Todos los eventos de todas las sesiones, con fecha y hora reales."""
    partes = []
    for c in sorted(ruta("outputs").glob("ejecucion_*")):
        f = c / "eventos.csv"
        if not f.exists() or f.stat().st_size == 0:
            continue
        ev = pd.read_csv(f)
        if ev.empty:
            continue
        inicio = fecha_sesion(c)
        ev["sesion"] = c.name
        # la columna "hora" es la hora de reloj del evento; la fecha viene del nombre de la sesión
        ev["fecha_hora"] = pd.to_datetime(inicio.strftime("%Y-%m-%d ") + ev["hora"].astype(str), errors="coerce")
        partes.append(ev)
    if not partes:
        return pd.DataFrame()
    ev = pd.concat(partes, ignore_index=True)
    ev["dia"] = ev["fecha_hora"].dt.date
    ev["hora_dia"] = ev["fecha_hora"].dt.hour
    return ev


# ------------------------------------------------------------------ rendimiento
def medir_velocidad(cfg, n=20):
    """Tiempo medio por frame de cada etapa del pipeline (ms)."""
    from .deteccion import DetectorSeguidor

    videos = sorted(ruta("data/videos").rglob("*.mp4"))
    frame = None
    if videos:
        cap = cv2.VideoCapture(str(videos[0]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
        ok, frame = cap.read()
        cap.release()
    if frame is None:
        frame = np.random.default_rng(0).integers(0, 255, (540, 960, 3), np.uint8)
    esc = min(1.0, 960 / frame.shape[1])
    frame = cv2.resize(frame, None, fx=esc, fy=esc) if esc < 1 else frame

    res = {"resolucion": f"{frame.shape[1]}×{frame.shape[0]}"}
    det = DetectorSeguidor(cfg["deteccion"])
    det.actualizar(frame)                                   # calentamiento
    t = time.perf_counter()
    for _ in range(n):
        det.actualizar(frame)
    res["deteccion_ms"] = (time.perf_counter() - t) / n * 1000

    rec = ReconocedorFacial({**cfg["rostros"], "habilitado": True})
    if rec.habilitado:
        t = time.perf_counter()
        for _ in range(n):
            caras = rec.detectar(frame)
        res["rostro_det_ms"] = (time.perf_counter() - t) / n * 1000
        if len(caras):
            t = time.perf_counter()
            for _ in range(n):
                rec.embedding(frame, caras[0])
            res["rostro_emb_ms"] = (time.perf_counter() - t) / n * 1000
    total = res["deteccion_ms"] + res.get("rostro_det_ms", 0) / cfg["rostros"].get("cada_n_frames", 3)
    res["fps_estimado"] = 1000 / total
    return res


# ------------------------------------------------------------------ biometría
def evaluar_biometria(cfg_rostros, trabajadores):
    """Validación 'dejando uno fuera' con las fotos del personal registrado.

    - Genuinos: cada foto se compara con las demás fotos (de todos) excepto ella misma.
      Acierto si la más parecida es de la misma persona y supera el umbral.
    - Impostores: se quita de la galería a la persona completa (simula un desconocido);
      es falsa aceptación si alguna otra persona supera el umbral.
    """
    rec = ReconocedorFacial({**cfg_rostros, "habilitado": True, "base_datos": "__no_cargar__.npz"})
    if not rec.habilitado:
        return None, "Faltan los modelos de rostro (python download_models.py)."
    nombres, embs, t_emb = [], [], []
    for n in trabajadores:
        for p in listar_fotos(n):
            img = leer_imagen(p)
            if img is None:
                continue
            if max(img.shape[:2]) > 1280:
                f = 1280 / max(img.shape[:2])
                img = cv2.resize(img, None, fx=f, fy=f)
            t = time.perf_counter()
            caras = rec.detectar(img)
            if len(caras) == 0:
                continue
            embs.append(rec.embedding(img, caras[np.argmax(caras[:, 2] * caras[:, 3])]))
            t_emb.append((time.perf_counter() - t) * 1000)
            nombres.append(n)
    nombres = np.array(nombres)
    personas = sorted(set(nombres))
    if len(personas) < 2 or min((nombres == p).sum() for p in personas) < 2:
        return None, "Se necesitan al menos 2 personas registradas con 2 o más fotos válidas cada una."

    E = np.array(embs, np.float32)
    S = E @ E.T
    np.fill_diagonal(S, -1)
    umbral = cfg_rostros["umbral_coseno"]
    aciertos, rechazos, confusiones, genuinas = 0, 0, 0, []
    for i in range(len(E)):
        j = int(np.argmax(S[i]))
        misma = nombres == nombres[i]
        misma[i] = False
        genuinas.append(float(S[i][misma].max()))
        if S[i, j] < umbral:
            rechazos += 1
        elif nombres[j] == nombres[i]:
            aciertos += 1
        else:
            confusiones += 1
    impostoras, falsas = [], 0
    for i in range(len(E)):
        otras = nombres != nombres[i]
        s = float(S[i][otras].max())
        impostoras.append(s)
        falsas += s >= umbral
    n = len(E)
    return {
        "personas": len(personas), "muestras": n, "umbral": umbral,
        "exactitud": aciertos / n, "frr": rechazos / n, "confusion": confusiones / n, "far": falsas / n,
        "t_rostro_ms": float(np.mean(t_emb)),
        "genuinas": genuinas, "impostoras": impostoras,
    }, None
