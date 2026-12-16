"""Reconocimiento facial con OpenCV: YuNet (detección) + SFace (embeddings 128-D)."""
import cv2
import numpy as np

from .utils import recortar_caja, ruta

DESCONOCIDO = "Desconocido"


class ReconocedorFacial:
    def __init__(self, cfg):
        self.cfg = cfg
        self.habilitado = False
        det, rec = ruta(cfg["detector"]), ruta(cfg["reconocedor"])
        if not cfg.get("habilitado", True):
            return
        if not det.exists() or not rec.exists():
            print("[Rostros] Faltan modelos ONNX. Ejecuta: python download_models.py")
            return
        self.detector = cv2.FaceDetectorYN.create(str(det), "", (320, 320), 0.8, 0.3, 50)
        self.reconocedor = cv2.FaceRecognizerSF.create(str(rec), "")
        self.nombres, self.embeddings = [], np.zeros((0, 128), np.float32)
        bd = ruta(cfg["base_datos"])
        if bd.exists():
            d = np.load(bd, allow_pickle=False)
            self.nombres, self.embeddings = list(d["nombres"]), d["embeddings"].astype(np.float32)
            print(f"[Rostros] {len(set(self.nombres))} personas, {len(self.nombres)} muestras cargadas.")
        else:
            print("[Rostros] No hay base de datos; todos serán 'Desconocido'. Ejecuta enroll.py")
        self.habilitado = True

    # ------------------------------------------------------------------
    def detectar(self, img):
        """Devuelve un array Nx15 (x, y, w, h, 5 landmarks, score) o vacío."""
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, caras = self.detector.detect(img)
        return caras if caras is not None else np.zeros((0, 15), np.float32)

    def embedding(self, img, cara):
        alineada = self.reconocedor.alignCrop(img, cara)
        f = self.reconocedor.feature(alineada).flatten().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)

    def comparar(self, emb):
        """Nombre más parecido y su similitud coseno."""
        if len(self.nombres) == 0:
            return DESCONOCIDO, 0.0
        sims = self.embeddings @ emb
        i = int(np.argmax(sims))
        s = float(sims[i])
        return (self.nombres[i] if s >= self.cfg["umbral_coseno"] else DESCONOCIDO), s

    def identificar_en_persona(self, frame, box):
        """Busca un rostro en la mitad superior de la caja de una persona.

        Devuelve (nombre, similitud, caja_rostro_global) o None si no se ve un rostro.
        """
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = recortar_caja((x1 - 0.1 * (x2 - x1), y1 - 0.05 * (y2 - y1),
                                        x2 + 0.1 * (x2 - x1), y1 + 0.55 * (y2 - y1)), W, H)
        recorte = frame[y1:y2, x1:x2]
        if recorte.shape[0] < 40 or recorte.shape[1] < 40:
            return None
        # Ampliar recortes pequeños para que YuNet encuentre la cara
        esc = max(1.0, 240.0 / recorte.shape[1])
        if esc > 1.0:
            recorte = cv2.resize(recorte, None, fx=esc, fy=esc, interpolation=cv2.INTER_LINEAR)
        caras = self.detectar(recorte)
        if len(caras) == 0:
            return None
        cara = caras[np.argmax(caras[:, 2] * caras[:, 3])]   # la más grande
        nombre, sim = self.comparar(self.embedding(recorte, cara))
        fx, fy, fw, fh = cara[:4] / esc
        return nombre, sim, (int(x1 + fx), int(y1 + fy), int(x1 + fx + fw), int(y1 + fy + fh))
