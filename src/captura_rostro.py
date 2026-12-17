"""Registro guiado del rostro con la cámara.

Muestra el video dentro de un círculo rodeado de puntos. Los puntos pasan de rojo a verde
mientras la persona mantiene el rostro centrado y quieto; cada cierto avance se guarda una
foto. Al completar el círculo se dibuja un check verde.
"""
import math

import cv2
import numpy as np

from .utils import ruta

# Colores BGR
FONDO = (236, 233, 231)
VERDE = (80, 175, 76)
ROJO = (68, 68, 222)
GRIS = (190, 190, 190)

FASES = [
    "Mira de frente a la cámara",
    "Gira ligeramente la cabeza hacia un lado",
    "Ahora gira ligeramente hacia el otro lado",
]


class CapturaGuiada:
    def __init__(self, cfg_rostros, n_fotos=8, n_puntos=40, frames_por_punto=3, radio=170):
        # Umbral 0,6: en el registro conviene aceptar rostros algo menos nítidos
        self.detector = cv2.FaceDetectorYN.create(str(ruta(cfg_rostros["detector"])), "", (320, 320),
                                                  0.6, 0.3, 5)
        self.n_fotos, self.n_puntos = n_fotos, n_puntos
        self.total = n_puntos * frames_por_punto      # frames válidos para completar el círculo
        self.r = radio
        self.progreso = 0
        self.fotos = []                               # fotos guardadas (frames BGR originales)
        self.prev = None                              # centro del rostro en el frame anterior
        self.mensaje = "Coloca tu rostro dentro del círculo"

    @property
    def completo(self):
        return self.progreso >= self.total

    # ------------------------------------------------------------------
    def _evaluar(self, cuadro):
        """Revisa el rostro dentro del cuadro del círculo. Devuelve (es_valido, mensaje)."""
        d = cuadro.shape[0]
        self.detector.setInputSize((d, d))
        _, caras = self.detector.detect(cuadro)
        if caras is None or len(caras) == 0:
            self.prev = None
            return False, "No se detecta un rostro. Acércate a la cámara"
        if len(caras) > 1:
            self.prev = None
            return False, "Solo debe haber una persona frente a la cámara"
        x, y, w, h = caras[0][:4]
        cx, cy = x + w / 2, y + h / 2
        if w < 0.28 * d:
            return False, "Acércate un poco más"
        if w > 0.75 * d:
            return False, "Aléjate un poco de la cámara"
        if math.hypot(cx - d / 2, cy - d / 2) > 0.18 * d:
            self.prev = (cx, cy)
            return False, "Centra tu rostro en el círculo"
        quieto = self.prev is not None and math.hypot(cx - self.prev[0], cy - self.prev[1]) < 0.04 * d
        self.prev = (cx, cy)
        if not quieto:
            return False, "Permanece quieto, con tu rostro en el centro del círculo"
        fase = min(len(FASES) - 1, self.progreso * len(FASES) // self.total)
        return True, FASES[fase]

    def procesar(self, frame):
        """Procesa un frame de la cámara y devuelve la vista para mostrar (BGR)."""
        h, w = frame.shape[:2]
        lado = min(h, w)
        y0, x0 = (h - lado) // 2, (w - lado) // 2
        d = 2 * self.r
        # Vista tipo espejo, recortada al cuadrado central y escalada al círculo
        cuadro = cv2.resize(cv2.flip(frame[y0:y0 + lado, x0:x0 + lado], 1), (d, d))

        if not self.completo:
            valido, self.mensaje = self._evaluar(cuadro)
            if valido:
                antes = self.progreso
                self.progreso += 1
                paso = self.total / self.n_fotos
                if int(self.progreso / paso) > int(antes / paso):
                    self.fotos.append(frame.copy())     # se guarda el frame original, sin espejo
                if self.completo:
                    self.mensaje = "Rostro registrado correctamente"
        return self._dibujar(cuadro)

    # ------------------------------------------------------------------
    def _dibujar(self, cuadro):
        r, margen = self.r, 46
        W = H = 2 * (r + margen)
        c = (W // 2, H // 2)
        lienzo = np.full((H, W, 3), FONDO, np.uint8)

        # Video solo dentro del círculo
        mascara = np.zeros((2 * r, 2 * r), np.uint8)
        cv2.circle(mascara, (r, r), r, 255, -1, cv2.LINE_AA)
        zona = lienzo[c[1] - r:c[1] + r, c[0] - r:c[0] + r]
        alfa = (mascara.astype(np.float32) / 255)[..., None]
        zona[:] = (cuadro * alfa + zona * (1 - alfa)).astype(np.uint8)

        # Anillo de puntos: verdes según el avance, rojos los que faltan
        verdes = int(self.n_puntos * min(1.0, self.progreso / self.total))
        for i in range(self.n_puntos):
            ang = -math.pi / 2 + 2 * math.pi * i / self.n_puntos     # desde arriba, horario
            p = (int(c[0] + (r + 22) * math.cos(ang)), int(c[1] + (r + 22) * math.sin(ang)))
            cv2.circle(lienzo, p, 6, VERDE if i < verdes else ROJO, -1, cv2.LINE_AA)

        if self.completo:
            # Velo verde y check
            velo = lienzo.copy()
            cv2.circle(velo, c, r, VERDE, -1, cv2.LINE_AA)
            lienzo = cv2.addWeighted(velo, 0.55, lienzo, 0.45, 0)
            cv2.circle(lienzo, c, int(r * 0.45), (255, 255, 255), -1, cv2.LINE_AA)
            s = r * 0.45
            pts = np.array([(c[0] - 0.45 * s, c[1] + 0.02 * s), (c[0] - 0.1 * s, c[1] + 0.35 * s),
                            (c[0] + 0.5 * s, c[1] - 0.3 * s)], np.int32)
            cv2.polylines(lienzo, [pts], False, VERDE, max(6, int(r / 16)), cv2.LINE_AA)
        return lienzo
