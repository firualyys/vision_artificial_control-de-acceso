"""Calibración de cámara con tablero de ajedrez (opcional, mejora la odometría visual).

1) Generar el tablero para imprimir:   python calibrate.py --generar
2) Calibrar con la webcam:              python calibrate.py --camara 0
   o con fotos/video del celular:       python calibrate.py --imagenes "data/calib/*.jpg"
                                        python calibrate.py --video data/calib/tablero.mp4
Resultado: data/calibracion.npz  (K, dist) que usa la odometría.
IMPORTANTE: calibra con la MISMA cámara y resolución que usarás en la demo
(main.py redimensiona a 960 px de ancho por defecto; aquí se hace lo mismo).
"""
import argparse
import glob

import cv2
import numpy as np

from src.utils import ruta


def generar(cols, filas, lado_px=100):
    img = np.full(((filas + 1) * lado_px + 80, (cols + 1) * lado_px + 80), 255, np.uint8)
    for i in range(filas + 1):
        for j in range(cols + 1):
            if (i + j) % 2 == 0:
                y, x = 40 + i * lado_px, 40 + j * lado_px
                img[y:y + lado_px, x:x + lado_px] = 0
    destino = ruta("data/tablero_ajedrez.png")
    cv2.imwrite(str(destino), img)
    print(f"Tablero de {cols}x{filas} esquinas internas guardado en {destino}. Imprímelo y pégalo en algo rígido.")


def redim(img, ancho):
    return cv2.resize(img, None, fx=ancho / img.shape[1], fy=ancho / img.shape[1]) if img.shape[1] > ancho else img


def frames_de(args):
    if args.imagenes:
        for p in sorted(glob.glob(args.imagenes)):
            yield cv2.imread(p), False
    else:
        cap = cv2.VideoCapture(args.video if args.video else args.camara)
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            i += 1
            yield f, (args.video is None)   # en vivo se muestra ventana
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generar", action="store_true")
    ap.add_argument("--cols", type=int, default=9, help="esquinas internas horizontales")
    ap.add_argument("--filas", type=int, default=6, help="esquinas internas verticales")
    ap.add_argument("--lado-mm", type=float, default=25.0)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--imagenes")
    ap.add_argument("--ancho", type=int, default=960)
    ap.add_argument("--n", type=int, default=20, help="vistas a recolectar")
    args = ap.parse_args()

    if args.generar:
        generar(args.cols, args.filas)
        return

    patron = (args.cols, args.filas)
    objp = np.zeros((args.cols * args.filas, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.filas].T.reshape(-1, 2) * args.lado_mm
    obj_pts, img_pts, tam = [], [], None
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    k = 0
    for f, en_vivo in frames_de(args):
        if f is None:
            continue
        f = redim(f, args.ancho)
        gris = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        tam = gris.shape[::-1]
        k += 1
        if not args.imagenes and k % 15:      # en video, una vista cada 15 frames
            if en_vivo:
                cv2.imshow("Calibracion", f)
                cv2.waitKey(1)
            continue
        ok, esq = cv2.findChessboardCorners(gris, patron, None)
        if ok:
            esq = cv2.cornerSubPix(gris, esq, (11, 11), (-1, -1), criterio)
            obj_pts.append(objp)
            img_pts.append(esq)
            cv2.drawChessboardCorners(f, patron, esq, ok)
            print(f"Vista {len(obj_pts)}/{args.n}")
        if en_vivo:
            cv2.imshow("Calibracion", f)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if len(obj_pts) >= args.n:
            break
    cv2.destroyAllWindows()
    if len(obj_pts) < 8:
        raise SystemExit(f"Solo {len(obj_pts)} vistas válidas; se necesitan al menos 8.")

    err, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, tam, None, None)
    np.savez(ruta("data/calibracion.npz"), K=K, dist=dist, tam=np.array(tam), error=err)
    print(f"Error de reproyección RMS: {err:.3f} px (bueno si < 1.0)")
    print("K =\n", np.round(K, 2))
    print("dist =", np.round(dist.ravel(), 4))
    print("Guardado en data/calibracion.npz")


if __name__ == "__main__":
    main()
