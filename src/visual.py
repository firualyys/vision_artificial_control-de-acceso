"""Dibujo de anotaciones, panel lateral (mapa VO + eventos) y gráfico final."""
import time

import cv2
import numpy as np

from .pose import dibujar_esqueleto
from .rostros import DESCONOCIDO

VERDE, ROJO, AMARILLO, BLANCO, GRIS = (60, 200, 60), (40, 40, 230), (0, 210, 255), (255, 255, 255), (90, 90, 90)
ANCHO_PANEL = 420


def _txt(img, s, org, color=BLANCO, esc=0.5, grosor=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, esc, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, esc, color, grosor, cv2.LINE_AA)


def _etiqueta(img, s, x, y, color, esc=0.5):
    (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, esc, 1)
    x = max(0, min(x, img.shape[1] - tw - 4))
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 3), (0, 0, 0), -1)
    cv2.putText(img, s, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, esc, color, 1, cv2.LINE_AA)

def _suavizar(pts, k=5):
    """Promedio móvil para que el trazado no se vea tembloroso."""
    a = np.array(pts, np.float32)
    if len(a) < k:
        return a.astype(np.int32)
    ker = np.ones(k, np.float32) / k
    x = np.convolve(np.pad(a[:, 0], (k // 2, k // 2), mode="edge"), ker, "valid")
    y = np.convolve(np.pad(a[:, 1], (k // 2, k // 2), mode="edge"), ker, "valid")
    return np.stack([x, y], 1).astype(np.int32)


def dibujar_trazado(img, trayectoria, color):
    """Trazado del recorrido en la cámara: grueso, con borde, puntos y flecha de dirección."""
    if len(trayectoria) < 2:
        return
    pts = _suavizar(list(trayectoria))
    n = len(pts)
    base = max(2, img.shape[1] // 320)            # grosor según la resolución
    capa = img.copy()
    segs = [(tuple(map(int, pts[i - 1])), tuple(map(int, pts[i])), base + 1 + int(base * 3 * i / n))
            for i in range(1, n)]                     # más grueso cuanto más reciente
    for p, q, g in segs:                              # primero el borde oscuro...
        cv2.line(capa, p, q, (0, 0, 0), g + 4, cv2.LINE_AA)
    for p, q, g in segs:                              # ...luego la línea de color encima
        cv2.line(capa, p, q, color, g, cv2.LINE_AA)
    for i in range(0, n - 1, 15):                 # puntos de paso
        cv2.circle(capa, tuple(map(int, pts[i])), base + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(capa, tuple(map(int, pts[i])), max(1, base - 1), BLANCO, -1, cv2.LINE_AA)
    cv2.addWeighted(capa, 0.85, img, 0.15, 0, img)
    # inicio (círculo hueco) y posición actual con flecha de dirección
    cv2.circle(img, tuple(map(int, pts[0])), base * 3, color, 2, cv2.LINE_AA)
    atras = pts[max(0, n - 8)]
    if np.linalg.norm(pts[-1] - atras) > 4:
        cv2.arrowedLine(img, tuple(map(int, atras)), tuple(map(int, pts[-1])), BLANCO,
                        base + 1, cv2.LINE_AA, tipLength=0.5)
    cv2.circle(img, tuple(map(int, pts[-1])), base * 2 + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, tuple(map(int, pts[-1])), base * 2, color, -1, cv2.LINE_AA)

def dibujar_personas(img, tracks, estados, alertas_por_id, no_autorizadas, esqueleto=False):
    for t in tracks:
        est = estados[t.id]
        x1, y1, x2, y2 = t.box
        if t.id in no_autorizadas or alertas_por_id.get(t.id):
            color, estado = ROJO, "NO AUTORIZADO" if t.id in no_autorizadas else "ALERTA"
        elif est.identidad is None:
            color, estado = AMARILLO, "Verificando"
        else:
            color, estado = VERDE, "Autorizado"

        # Trazado: últimos puntos de los pies, más grueso cuanto más reciente
        dibujar_trazado(img, est.trayectoria, color)

        if esqueleto:
            dibujar_esqueleto(img, est.pose, color)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if est.postura:
            estado = f"{estado} | {est.postura}"
        nombre = est.etiqueta
        if est.identidad not in (None, DESCONOCIDO):
            nombre += f" ({est.similitud:.2f})"
        _etiqueta(img, f"ID {t.id} | {nombre}", x1, max(16, y1 - 24), color, 0.5)
        extra = f" | {', '.join(sorted(est.objetos))}" if est.objetos else ""
        _etiqueta(img, f"{estado} | {est.segundos:.0f} s{extra}", x1, max(34, y1 - 6), color, 0.45)


def dibujar_objetos(img, objetos):
    for o in objetos:
        x1, y1, x2, y2 = o.box
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
        _etiqueta(img, o.nombre, x1, max(14, y1 - 4), (220, 220, 220), 0.4)


def dibujar_hud(img, camara, zona):
    """Superposición tipo CCTV: cámara, zona, fecha/hora y REC."""
    h, w = img.shape[:2]
    franja = img[0:28].copy()
    cv2.rectangle(franja, (0, 0), (w, 28), (0, 0, 0), -1)
    img[0:28] = cv2.addWeighted(franja, 0.55, img[0:28], 0.45, 0)
    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.circle(img, (14, 14), 5, (40, 40, 230), -1)
    cv2.putText(img, f"REC  {camara}  |  {str(zona).replace('_', ' ').upper()}", (26, 19), f, 0.48,
                (235, 235, 235), 1, cv2.LINE_AA)
    sello = time.strftime("%Y-%m-%d  %H:%M:%S")
    (tw, _), _ = cv2.getTextSize(sello, f, 0.48, 1)
    cv2.putText(img, sello, (w - tw - 12, 19), f, 0.48, (235, 235, 235), 1, cv2.LINE_AA)


def dibujar_aruco(img, esquinas):
    for c, i in esquinas:
        pts = c.reshape(-1, 2).astype(int)
        cv2.polylines(img, [pts], True, (255, 0, 255), 2)
        _txt(img, f"Zona marker {i}", tuple(pts[0]), (255, 0, 255), 0.5)


def _mapa(trayectoria, alertas, marcas, tam):
    m = np.full((tam, tam, 3), 30, np.uint8)
    pts = np.array(trayectoria + [(e["x"], e["z"]) for e in alertas] + [(x, z) for x, z, _ in marcas], np.float32)
    lo, hi = pts.min(0), pts.max(0)
    rango = max(float((hi - lo).max()), 1.0)
    margen = 25

    def px(x, z):
        u = margen + (x - lo[0]) / rango * (tam - 2 * margen)
        v = tam - margen - (z - lo[1]) / rango * (tam - 2 * margen)
        return int(u), int(v)

    for a, b in zip(trayectoria[:-1], trayectoria[1:]):
        cv2.line(m, px(*a), px(*b), (255, 200, 0), 2, cv2.LINE_AA)
    for x, z, zona in marcas:
        cv2.drawMarker(m, px(x, z), (255, 0, 255), cv2.MARKER_DIAMOND, 12, 2)
        _txt(m, zona, (px(x, z)[0] + 6, px(x, z)[1] - 6), (255, 0, 255), 0.4)
    for e in alertas:
        cv2.circle(m, px(e["x"], e["z"]), 5, ROJO, -1)
    cv2.circle(m, px(*trayectoria[-1]), 7, VERDE, -1)
    return m


def componer_panel(frame, zona, regla, pos, vo, eventos, zonas, n_personas, fps):
    h = frame.shape[0]
    panel = np.full((h, ANCHO_PANEL, 3), 20, np.uint8)
    y = 25
    _txt(panel, "DETECCION DE NO AUTORIZADOS", (10, y), AMARILLO, 0.6, 2); y += 28
    _txt(panel, f"Zona: {zona}", (10, y)); y += 20
    _txt(panel, f"Acceso: {'RESTRINGIDO' if regla.get('restringida') else 'libre'}", (10, y)); y += 20
    _txt(panel, f"Personas: {n_personas}   FPS: {fps:.1f}", (10, y)); y += 20
    _txt(panel, f"VO pos (x,z): ({pos[0]:.1f}, {pos[1]:.1f})  KF: {vo.n_keyframes}", (10, y)); y += 12
    tam = min(ANCHO_PANEL - 20, max(120, h // 2 - 40))
    alertas = [e for e in eventos if e["tipo"] != "IDENTIFICADO"]
    panel[y:y + tam, 10:10 + tam] = _mapa(vo.trayectoria, alertas, zonas.marcas_mapa, tam)
    y += tam + 22
    _txt(panel, "Ultimos eventos:", (10, y), AMARILLO); y += 18
    for e in reversed(eventos[-12:]):
        if y > h - 8:
            break
        color = VERDE if e["tipo"] == "IDENTIFICADO" else ROJO
        _txt(panel, f"{e['t_video_s']:6.1f}s {e['tipo'][:20]} {e['persona'][:12]}", (10, y), color, 0.42)
        y += 16
    return np.hstack([frame, panel])


def guardar_mapa_final(ruta_png, trayectoria, eventos, marcas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = np.array(trayectoria)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(tr[:, 0], tr[:, 1], "-", color="tab:blue", lw=2, label="Trayectoria (VO)")
    ax.plot(*tr[0], "go", ms=10, label="Inicio")
    ax.plot(*tr[-1], "ks", ms=8, label="Fin")
    estilos = {"PERSONA_NO_AUTORIZADA": "rX", "ACCESO_INDEBIDO": "m^", "SIN_IDENTIFICAR": "y*", "MERODEO": "cs",
               "PERSONA_CAIDA": "kv", "MANOS_ARRIBA": "rP"}
    for tipo, est in estilos.items():
        pts = [(e["x"], e["z"]) for e in eventos if e["tipo"] == tipo]
        if pts:
            p = np.array(pts)
            ax.plot(p[:, 0], p[:, 1], est, ms=11, label=f"{tipo} ({len(pts)})", alpha=0.8)
    for x, z, zona in marcas:
        ax.annotate(zona, (x, z), color="purple", fontsize=9, xytext=(5, 5), textcoords="offset points")
        ax.plot(x, z, "D", color="purple")
    ax.set_xlabel("x (unidades VO)")
    ax.set_ylabel("z (unidades VO)")
    ax.set_title("Recorrido de vigilancia y ubicación de alertas")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)
