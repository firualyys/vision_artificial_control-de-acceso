"""Registro de trabajadores (enrolamiento facial).

1) Capturar fotos con la webcam:
       python enroll.py --capturar Ana --n 20
2) (o) Poner fotos manualmente en data/workers/<Nombre>/*.jpg
3) Construir la base de datos de embeddings:
       python enroll.py --construir
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.rostros import ReconocedorFacial
from src.utils import cargar_yaml, ruta

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def capturar(rec, nombre, n, camara):
    carpeta = ruta("data/workers") / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(camara)
    guardadas, k = len(list(carpeta.glob("*.jpg"))), 0
    objetivo = guardadas + n
    print("Mira a la cámara y gira un poco la cabeza. ESPACIO = guardar, A = automático, Q = salir")
    auto = False
    while guardadas < objetivo:
        ok, frame = cap.read()
        if not ok:
            break
        caras = rec.detectar(frame)
        vis = frame.copy()
        for c in caras:
            x, y, w, h = c[:4].astype(int)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, f"{nombre}: {guardadas}/{objetivo}  {'AUTO' if auto else ''}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Enrolamiento", vis)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("a"):
            auto = not auto
        k += 1
        if len(caras) == 1 and (tecla == ord(" ") or (auto and k % 8 == 0)):
            cv2.imwrite(str(carpeta / f"{nombre}_{guardadas:03d}.jpg"), frame)
            guardadas += 1
    cap.release()
    cv2.destroyAllWindows()
    print(f"{guardadas} fotos en {carpeta}")


def construir(rec, cfg):
    raiz = ruta("data/workers")
    nombres, embs = [], []
    for carpeta in sorted(p for p in raiz.iterdir() if p.is_dir()):
        n_ok = 0
        for img_p in sorted(carpeta.iterdir()):
            if img_p.suffix.lower() not in EXT:
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            if max(img.shape[:2]) > 1280:                 # fotos de celular muy grandes
                f = 1280 / max(img.shape[:2])
                img = cv2.resize(img, None, fx=f, fy=f)
            caras = rec.detectar(img)
            if len(caras) == 0:
                print(f"  [!] sin rostro: {img_p.name}")
                continue
            cara = caras[np.argmax(caras[:, 2] * caras[:, 3])]
            embs.append(rec.embedding(img, cara))
            nombres.append(carpeta.name)
            n_ok += 1
        print(f"{carpeta.name}: {n_ok} muestras")
    if not embs:
        raise SystemExit("No se encontró ningún rostro. Revisa data/workers/<Nombre>/")
    destino = ruta(cfg["rostros"]["base_datos"])
    np.savez(destino, nombres=np.array(nombres), embeddings=np.array(embs, np.float32))
    print(f"Base de datos guardada en {destino}")

    # Comprobación con workers.yaml
    registrados = set(cargar_yaml("workers.yaml").get("trabajadores", {}) or {})
    faltan = set(nombres) - registrados
    if faltan:
        print(f"[Aviso] Sin permisos en workers.yaml (no podrán entrar a zonas restringidas): {sorted(faltan)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capturar", metavar="NOMBRE")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--construir", action="store_true")
    args = ap.parse_args()

    cfg = cargar_yaml("config.yaml")
    rec = ReconocedorFacial({**cfg["rostros"], "base_datos": "__no_cargar__.npz"})
    if not rec.habilitado:
        raise SystemExit("Primero ejecuta: python download_models.py")
    if args.capturar:
        capturar(rec, args.capturar, args.n, args.camara)
    if args.construir or args.capturar:
        construir(rec, cfg)


if __name__ == "__main__":
    main()
