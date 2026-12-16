"""Versión de línea de comandos (la interfaz gráfica está en app.py).

    python main.py --fuente data/videos/recorrido.mp4
    python main.py --fuente 0                 # webcam
"""
import argparse
import json

import cv2

from src.sistema import SistemaVigilancia
from src.utils import cargar_yaml, ruta


def main():
    ap = argparse.ArgumentParser(description="Detección de personas no autorizadas")
    ap.add_argument("--fuente", default="0", help="ruta de video o índice de cámara")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--trabajadores", default="workers.yaml")
    ap.add_argument("--salida", default="outputs")
    ap.add_argument("--sin-ventana", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--ancho", type=int, default=960, help="redimensionar el frame a este ancho")
    args = ap.parse_args()

    cfg = cargar_yaml(args.config)
    trabajadores = cargar_yaml(args.trabajadores).get("trabajadores", {}) or {}
    fuente = int(args.fuente) if args.fuente.isdigit() else str(ruta(args.fuente))
    cap = cv2.VideoCapture(fuente)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"No se pudo leer la fuente: {args.fuente}")
    esc = args.ancho / frame.shape[1] if frame.shape[1] > args.ancho else 1.0
    redim = (lambda f: cv2.resize(f, None, fx=esc, fy=esc)) if esc != 1.0 else (lambda f: f)
    frame = redim(frame)

    sis = SistemaVigilancia(cfg, trabajadores, frame.shape[1], frame.shape[0],
                     cap.get(cv2.CAP_PROP_FPS) or 30.0, args.salida)
    print(f"[Main] Procesando... resultados en {sis.salida}")
    while ok:
        vista = sis.procesar(frame)
        if not args.sin_ventana:
            cv2.imshow("Deteccion de personas no autorizadas", vista)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        if args.max_frames and sis.idx >= args.max_frames:
            break
        ok, frame = cap.read()
        if ok:
            frame = redim(frame)
    cap.release()
    cv2.destroyAllWindows()
    print(json.dumps(sis.finalizar(), indent=2, ensure_ascii=False))
    print(f"[Main] Listo. Revisa {sis.salida}")


if __name__ == "__main__":
    main()
