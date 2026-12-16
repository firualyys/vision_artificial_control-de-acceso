"""Determina en qué zona de la planta se encuentra la cámara (y por tanto las personas que ve)."""
import cv2


class GestorZonas:
    def __init__(self, cfg):
        self.cfg = cfg
        self.modo = cfg["modo"]
        self.actual = cfg["zona_por_defecto"]
        self.marcadores = {int(k): v for k, v in cfg.get("marcadores", {}).items()}
        self.reglas = cfg.get("reglas", {})
        self.marcas_mapa = []     # (x, z, zona): dónde se vio cada marcador
        if self.modo == "aruco":
            dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["diccionario_aruco"]))
            self.det_aruco = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters())
        self.ultimas_esquinas = []

    def actualizar(self, frame, pos):
        self.ultimas_esquinas = []
        if self.modo == "aruco":
            esquinas, ids, _ = self.det_aruco.detectMarkers(frame)
            if ids is not None:
                for c, i in zip(esquinas, ids.ravel()):
                    if int(i) in self.marcadores:
                        self.ultimas_esquinas.append((c, int(i)))
                        nueva = self.marcadores[int(i)]
                        if nueva != self.actual or not self.marcas_mapa:
                            self.marcas_mapa.append((pos[0], pos[1], nueva))
                        self.actual = nueva
        elif self.modo == "mapa":
            x, z = pos
            for zona, (x0, z0, x1, z1) in self.cfg["rectangulos_mapa"].items():
                if x0 <= x <= x1 and z0 <= z <= z1:
                    self.actual = zona
                    break
        return self.actual

    def regla(self, zona):
        return self.reglas.get(zona, {"restringida": False})
