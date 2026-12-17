"""Estado temporal de cada persona seguida (memoria del tracking)."""
from collections import Counter, deque

from .rostros import DESCONOCIDO


class EstadoPersona:
    def __init__(self, tid, frame, cfg_rostros, largo_trazado=40):
        self.id = tid
        self.primer_frame = frame
        self.ultimo_frame = frame
        self.segundos = 0.0               # tiempo de permanencia en escena
        self.trayectoria = deque(maxlen=largo_trazado)
        self.objetos = set()              # objetos que se le han visto llevar
        self.votos = Counter()
        self.cfg_r = cfg_rostros
        self.identidad = None             # None = pendiente
        self.similitud = 0.0
        self.caja_rostro = None
        self.frame_rostro = -999
        # postura (estimación de pose)
        self.pose = None                  # 17 puntos clave (x, y, confianza) o None
        self.postura_s = {}               # tipo de postura -> segundos que se mantiene
        self.postura = ""                 # postura de alerta actual (texto corto) o ""

    # ---------------- Identidad (votación de rostros) ----------------
    def necesita_identificar(self):
        return self.identidad is None or self.identidad == DESCONOCIDO

    def agregar_voto(self, nombre, sim, caja, frame):
        self.votos[nombre] += 1
        self.caja_rostro, self.frame_rostro = caja, frame
        conocidos = [(n, c) for n, c in self.votos.items() if n != DESCONOCIDO]
        if conocidos:
            n, c = max(conocidos, key=lambda x: x[1])
            if c >= self.cfg_r["votos_confirmar"]:
                self.identidad, self.similitud = n, sim
                return
        if self.identidad is None and self.votos[DESCONOCIDO] >= self.cfg_r["votos_desconocido"]:
            self.identidad = DESCONOCIDO

    @property
    def caja_rostro_fresca(self):
        return self.caja_rostro is not None and self.ultimo_frame - self.frame_rostro <= 2

    @property
    def etiqueta(self):
        return self.identidad if self.identidad else "Verificando..."
