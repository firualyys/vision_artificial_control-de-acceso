"""Detección de personas y objetos con YOLOv8 y seguimiento multi-objeto con ByteTrack."""
from dataclasses import dataclass

from ultralytics import YOLO

from .utils import ruta


@dataclass
class Track:
    id: int
    box: tuple      # (x1, y1, x2, y2) en píxeles
    conf: float
    nombre: str = "persona"


class DetectorSeguidor:
    CLASE_PERSONA = 0  # COCO

    def __init__(self, cfg):
        pesos = ruta(cfg["pesos"])
        # Si el archivo no existe, Ultralytics descarga el modelo por su nombre
        self.model = YOLO(str(pesos) if pesos.exists() else pesos.name)
        self.cfg = cfg
        self.objetos = {int(k): v for k, v in (cfg.get("clases_objetos") or {}).items()}

    def actualizar(self, frame):
        """Devuelve (personas, objetos), cada uno con un ID persistente."""
        r = self.model.track(
            frame,
            persist=True,                 # mantiene el estado del tracker entre frames
            classes=[self.CLASE_PERSONA] + list(self.objetos),
            conf=self.cfg["confianza"],
            iou=self.cfg["iou"],
            imgsz=self.cfg["imgsz"],
            tracker=self.cfg["tracker"],
            verbose=False,
        )[0]
        if r.boxes is None or r.boxes.id is None:
            return [], []
        cajas = r.boxes.xyxy.cpu().numpy().astype(int)
        ids = r.boxes.id.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        clases = r.boxes.cls.cpu().numpy().astype(int)
        personas, objetos = [], []
        for b, i, c, k in zip(cajas, ids, confs, clases):
            t = Track(int(i), tuple(int(v) for v in b), float(c))
            if k == self.CLASE_PERSONA:
                personas.append(t)
            else:
                t.nombre = self.objetos[k]
                objetos.append(t)
        return personas, objetos
