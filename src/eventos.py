"""Registro de eventos y reglas de acceso (trazabilidad / responsabilidad)."""
import csv
import time
from pathlib import Path

import cv2

from .rostros import DESCONOCIDO

# Alertas que convierten a una persona en "no autorizada"
TIPOS_INTRUSION = {"PERSONA_NO_AUTORIZADA", "ACCESO_INDEBIDO"}


class RegistroEventos:
    CAMPOS = ["t_video_s", "frame", "hora", "tipo", "track_id", "persona", "zona", "x", "z", "detalle", "captura"]

    def __init__(self, carpeta, cfg):
        self.cfg = cfg
        self.carpeta = Path(carpeta)
        (self.carpeta / "capturas").mkdir(parents=True, exist_ok=True)
        self.f = open(self.carpeta / "eventos.csv", "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.CAMPOS)
        self.w.writeheader()
        self.ultimo = {}          # (track_id, tipo) -> t_video
        self.eventos = []

    def registrar(self, tipo, est, zona, pos, t_video, frame_idx, detalle="", img=None, caja=None):
        clave = (est.id, tipo)
        if clave in self.ultimo and t_video - self.ultimo[clave] < self.cfg["enfriamiento_s"]:
            return False
        self.ultimo[clave] = t_video
        captura = ""
        if img is not None and caja is not None and self.cfg["guardar_capturas"]:
            x1, y1, x2, y2 = caja
            recorte = img[max(0, y1):y2, max(0, x1):x2]
            if recorte.size:
                captura = f"capturas/f{frame_idx:06d}_id{est.id}_{tipo}.jpg"
                cv2.imwrite(str(self.carpeta / captura), recorte)
        ev = dict(t_video_s=round(t_video, 2), frame=frame_idx, hora=time.strftime("%H:%M:%S"), tipo=tipo,
                  track_id=est.id, persona=est.identidad or "Pendiente", zona=zona,
                  x=round(pos[0], 2), z=round(pos[1], 2), detalle=detalle, captura=captura)
        self.w.writerow(ev)
        self.f.flush()
        self.eventos.append(ev)
        return True

    def cerrar(self):
        self.f.close()


def evaluar_reglas(est, zona, regla, trabajadores, cfg_ev):
    """Devuelve una lista de (tipo, detalle) con las alertas actuales de una persona."""
    alertas = []
    lleva = f" · lleva {', '.join(sorted(est.objetos))}" if est.objetos else ""
    restringida = bool(regla.get("restringida"))

    if est.identidad == DESCONOCIDO:
        # Rostro visto y comparado: no pertenece al personal registrado
        alertas.append(("PERSONA_NO_AUTORIZADA", f"Rostro no registrado en {zona}{lleva}"))
    elif est.identidad is not None:
        # Trabajador registrado: ¿tiene permiso para esta zona?
        permitidas = trabajadores.get(est.identidad, {}).get("zonas_autorizadas", []) or []
        if restringida and zona not in permitidas:
            alertas.append(("ACCESO_INDEBIDO", f"{est.identidad} sin permiso para {zona}{lleva}"))
    elif restringida and est.segundos > cfg_ev["max_s_sin_identificar"]:
        # Nadie pudo verificar quién es (rostro tapado, de espaldas o muy lejos)
        alertas.append(("SIN_IDENTIFICAR", f"Rostro no visible en zona restringida {zona}{lleva}"))

    if est.identidad in (None, DESCONOCIDO) and est.segundos > cfg_ev["max_s_permanencia"]:
        alertas.append(("MERODEO", f"Permanece {est.segundos:.0f} s en {zona}"))
    return alertas


def es_no_autorizada(alertas):
    return any(t in TIPOS_INTRUSION for t, _ in alertas)
