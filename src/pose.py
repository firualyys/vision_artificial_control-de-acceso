"""Estimación de pose humana (YOLOv8-pose) y análisis de postura para alertas de seguridad.

La pose se estima sobre el recorte ampliado de cada persona que ya sigue el detector:
así funciona con personas pequeñas o lejanas y el costo depende de cuántas personas hay.

Puntos clave COCO (17):
 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
 11-12 caderas, 13-14 rodillas, 15-16 tobillos   (impar = izquierdo, par = derecho)
"""
import math

import cv2
import numpy as np
from ultralytics import YOLO

from .utils import ruta

NARIZ, HOMBROS, MUNECAS, CADERAS, RODILLAS, TOBILLOS = 0, (5, 6), (9, 10), (11, 12), (13, 14), (15, 16)

# líneas del esqueleto
ESQUELETO = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
             (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

POR_DEFECTO = {
    "habilitado": True,
    "pesos": "models/yolov8n-pose.pt",   # se descarga sola si no existe
    "confianza": 0.25,                    # confianza mínima de la persona en el recorte
    "conf_punto": 0.40,                   # confianza mínima de cada punto
    "imgsz": 256,                         # tamaño del recorte que analiza el modelo
    "cada_n_frames": 1,                   # estimar la pose cada N frames
    "dibujar_esqueleto": True,
    # alertas: segundos que debe mantenerse la postura antes de avisar
    "s_caida": 1.0,
    "s_manos_arriba": 1.5,
    "s_agachado": 2.0,
    "s_corriendo": 1.0,
    "angulo_caida": 55,                   # inclinación del tronco respecto a la vertical (grados)
    "velocidad_carrera": 1.6,             # alturas del cuerpo por segundo
}

# tipo de evento -> texto de la postura (para la etiqueta de la persona)
POSTURAS = {
    "PERSONA_CAIDA": "CAIDA",
    "MANOS_ARRIBA": "MANOS ARRIBA",
    "POSTURA_AGACHADA": "AGACHADO",
    "CORRIENDO": "CORRIENDO",
}


def config_pose(cfg):
    """Configuración de pose con valores por defecto (sirve aunque config.yaml no tenga la sección)."""
    return {**POR_DEFECTO, **(cfg.get("pose") or {})}


class EstimadorPose:
    def __init__(self, cfg):
        self.cfg = config_pose(cfg)
        self.habilitado = bool(self.cfg["habilitado"])
        self.model = None
        if self.habilitado:
            pesos = ruta(self.cfg["pesos"])
            self.model = YOLO(str(pesos) if pesos.exists() else pesos.name)

    def estimar(self, frame, personas):
        """Devuelve {track_id: array (17, 3) con x, y, confianza en coordenadas del frame}."""
        if not self.habilitado or not personas:
            return {}
        alto, ancho = frame.shape[:2]
        recortes, origen = [], []
        for t in personas:
            x1, y1, x2, y2 = t.box
            mx, my = int((x2 - x1) * 0.25), int((y2 - y1) * 0.12)
            a, b = max(0, x1 - mx), max(0, y1 - my)
            c, d = min(ancho, x2 + mx), min(alto, y2 + my)
            if c - a < 8 or d - b < 8:
                continue
            recortes.append(frame[b:d, a:c])
            origen.append((t.id, a, b))
        if not recortes:
            return {}
        res = self.model.predict(recortes, conf=self.cfg["confianza"], imgsz=self.cfg["imgsz"], verbose=False)
        poses = {}
        for r, (tid, a, b) in zip(res, origen):
            if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
                continue
            k = r.keypoints.data[int(r.boxes.conf.argmax())].cpu().numpy().astype(np.float32).copy()
            k[:, 0] += a
            k[:, 1] += b
            poses[tid] = k
        return poses


# ---------------------------------------------------------------- geometría
def _punto(k, i, c):
    return k[i, :2] if k[i, 2] >= c else None


def _medio(k, par, c):
    p = [k[i, :2] for i in par if k[i, 2] >= c]
    return np.mean(p, axis=0) if p else None


def medidas(k, conf=0.4):
    """Medidas de la postura a partir de los 17 puntos (None si no se ven)."""
    hombro, cadera = _medio(k, HOMBROS, conf), _medio(k, CADERAS, conf)
    m = {"angulo_tronco": None, "tronco": None, "manos_arriba": False, "piernas": None}
    if hombro is None or cadera is None:
        return m
    dx, dy = cadera - hombro
    tronco = math.hypot(dx, dy)
    if tronco < 4:
        return m
    m["tronco"] = tronco
    # 0° = de pie; 90° = tronco horizontal; >90° = cabeza más baja que la cadera
    m["angulo_tronco"] = math.degrees(math.atan2(abs(dx), dy))
    munecas = [_punto(k, i, conf) for i in MUNECAS]
    if all(w is not None for w in munecas):
        nariz = _punto(k, NARIZ, conf)
        limite = nariz[1] if nariz is not None else hombro[1] - 0.35 * tronco
        m["manos_arriba"] = all(w[1] < limite for w in munecas)
    tobillo = _medio(k, TOBILLOS, conf)
    if tobillo is None:
        tobillo = _medio(k, RODILLAS, conf)
    if tobillo is not None:
        # altura vertical de las piernas en unidades de tronco (de pie ~1.6-2.0; agachado < 0.8)
        m["piernas"] = (tobillo[1] - cadera[1]) / tronco
    return m


def velocidad(trayectoria, alto_caja, fps, n=6):
    """Velocidad de los pies en alturas del cuerpo por segundo (últimos n puntos)."""
    if len(trayectoria) < n or alto_caja < 10:
        return 0.0
    p0, p1 = np.array(trayectoria[-n], float), np.array(trayectoria[-1], float)
    return float(np.linalg.norm(p1 - p0)) / alto_caja / ((n - 1) / fps)


def evaluar_postura(est, k, caja, fps, cfg_pose):
    """Actualiza los contadores de postura de una persona y devuelve [(tipo, detalle)] de alertas."""
    c = cfg_pose
    x1, y1, x2, y2 = caja
    ancho, alto = x2 - x1, max(1, y2 - y1)
    m = medidas(k, c["conf_punto"]) if k is not None else medidas(np.zeros((17, 3), np.float32))
    ang = m["angulo_tronco"]

    caida = (ang is not None and ang > c["angulo_caida"]) or (ang is None and ancho > 1.4 * alto)
    if ang is not None and ancho > 1.2 * alto:
        caida = caida or ang > 40
    condiciones = {
        "PERSONA_CAIDA": caida,
        "MANOS_ARRIBA": bool(m["manos_arriba"]) and not caida,
        "POSTURA_AGACHADA": (not caida and m["piernas"] is not None and m["piernas"] < 0.8),
        "CORRIENDO": (not caida and velocidad(est.trayectoria, alto, fps) > c["velocidad_carrera"]),
    }
    limites = {"PERSONA_CAIDA": c["s_caida"], "MANOS_ARRIBA": c["s_manos_arriba"],
               "POSTURA_AGACHADA": c["s_agachado"], "CORRIENDO": c["s_corriendo"]}
    detalles = {
        "PERSONA_CAIDA": "Posible caída o desmayo: el cuerpo está en posición horizontal",
        "MANOS_ARRIBA": "Brazos levantados por encima de la cabeza: posible asalto o pedido de auxilio",
        "POSTURA_AGACHADA": "Persona agachada o gateando: posible intento de ocultarse",
        "CORRIENDO": "Desplazamiento a la carrera",
    }
    alertas, actual = [], ""
    for tipo, activa in condiciones.items():
        t = est.postura_s.get(tipo, 0.0)
        t = t + 1.0 / fps if activa else 0.0
        est.postura_s[tipo] = t
        if activa and t >= limites[tipo]:
            alertas.append((tipo, f"{detalles[tipo]} ({t:.0f} s)"))
            actual = actual or POSTURAS[tipo]
    est.postura = actual
    return alertas


# ---------------------------------------------------------------- dibujo
def dibujar_esqueleto(img, k, color, conf=0.4):
    if k is None:
        return
    pts = [(int(x), int(y)) if c >= conf else None for x, y, c in k]
    capa = img.copy()
    for a, b in ESQUELETO:
        if pts[a] is not None and pts[b] is not None:
            cv2.line(capa, pts[a], pts[b], color, 2, cv2.LINE_AA)
    cv2.addWeighted(capa, 0.75, img, 0.25, 0, img)
    for p in pts[5:]:
        if p is not None:
            cv2.circle(img, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, 3, color, 1, cv2.LINE_AA)
    if pts[0] is not None:
        cv2.circle(img, pts[0], 4, color, -1, cv2.LINE_AA)
