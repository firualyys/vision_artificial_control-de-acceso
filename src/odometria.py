"""Odometría visual monocular: ORB + matriz esencial + recoverPose.

Estima la trayectoria (x, z) de la cámara móvil (robot de inspección / celular).
Al ser monocular, la escala es desconocida: cada keyframe avanza `escala_paso`.
"""
import cv2
import numpy as np

from .utils import cargar_yaml, matriz_k_aproximada, ruta


class OdometriaVisual:
    def __init__(self, cfg, ancho, alto):
        self.cfg = cfg
        self.habilitado = cfg.get("habilitado", True)
        calib = ruta(cfg["calibracion"])
        if calib.exists():
            d = np.load(calib)
            self.K, self.dist = d["K"], d["dist"]
            print(f"[VO] Calibración cargada de {calib}")
        else:
            self.K, self.dist = matriz_k_aproximada(ancho, alto), None
            print("[VO] Sin calibración: se usa una matriz K aproximada.")
        self.orb = cv2.ORB_create(nfeatures=cfg["n_features"])
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.R = np.eye(3)
        self.t = np.zeros((3, 1))
        self.prev = None          # (keypoints, descriptores) del último keyframe
        self.trayectoria = [(0.0, 0.0)]
        self.n_keyframes = 0

    @property
    def posicion(self):
        return float(self.t[0, 0]), float(self.t[2, 0])

    def actualizar(self, frame, cajas_personas=()):
        if not self.habilitado:
            return self.posicion
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.dist is not None:
            gris = cv2.undistort(gris, self.K, self.dist)

        # Máscara: ignorar personas (objetos móviles que rompen la hipótesis de escena estática)
        mascara = np.full(gris.shape, 255, np.uint8)
        if self.cfg["enmascarar_personas"]:
            for x1, y1, x2, y2 in cajas_personas:
                mascara[max(0, y1):y2, max(0, x1):x2] = 0

        kp, des = self.orb.detectAndCompute(gris, mascara)
        if des is None or len(kp) < self.cfg["min_matches"]:
            return self.posicion
        if self.prev is None:
            self.prev = (kp, des)
            return self.posicion

        kp0, des0 = self.prev
        pares = self.bf.knnMatch(des0, des, k=2)
        buenos = [m for m, n in (p for p in pares if len(p) == 2) if m.distance < self.cfg["ratio_lowe"] * n.distance]
        if len(buenos) < self.cfg["min_matches"]:
            self.prev = (kp, des)      # se perdió el seguimiento: reiniciar keyframe
            return self.posicion

        p0 = np.float32([kp0[m.queryIdx].pt for m in buenos])
        p1 = np.float32([kp[m.trainIdx].pt for m in buenos])
        # Poco movimiento -> sin parallax suficiente; esperar (no se cambia el keyframe)
        if np.median(np.linalg.norm(p1 - p0, axis=1)) < self.cfg["desplazamiento_min_px"]:
            return self.posicion

        # Con video casi estático o puntos degenerados, OpenCV puede lanzar una excepción
        # (p. ej. la aserción de solvePoly). En ese caso se descarta este par de frames
        # y se sigue con el siguiente en lugar de detener la aplicación.
        try:
            E, inl = cv2.findEssentialMat(p1, p0, self.K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape[0] < 3 or E.shape[1] != 3:
                return self.posicion
            E = E[:3]          # si hay varias soluciones, se usa la primera
            n_inl, R, t, _ = cv2.recoverPose(E, p1, p0, self.K, mask=inl)
        except cv2.error:
            return self.posicion
        if n_inl < self.cfg["min_inliers"]:
            return self.posicion

        tf = t.ravel()
        if not self.cfg["asumir_avance"] or (abs(tf[2]) > abs(tf[0]) and abs(tf[2]) > abs(tf[1])):
            # Composición de la pose en el sistema del mundo (primer frame)
            self.t = self.t + self.cfg["escala_paso"] * (self.R @ t)
            self.R = R @ self.R
            self.trayectoria.append(self.posicion)
            self.n_keyframes += 1
        self.prev = (kp, des)
        return self.posicion
