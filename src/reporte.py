"""Informe PDF de una sesión de vigilancia (para entregar al área de seguridad)."""
import io
import json
import time

import cv2
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

PRODUCTO = "SENTINEL"
VERSION = "v1.0"
AZUL = colors.HexColor("#1F3A5F")
GRIS = colors.HexColor("#5B6575")
LINEA = colors.HexColor("#D5DAE1")
FONDO = colors.HexColor("#F3F5F8")
NIVEL = {  # tipo -> (texto, nivel, color)
    "PERSONA_NO_AUTORIZADA": ("Persona no autorizada", "CRÍTICO", "#DC3C3D"),
    "ACCESO_INDEBIDO": ("Acceso indebido", "CRÍTICO", "#DC3C3D"),
    "SIN_IDENTIFICAR": ("Rostro no visible", "ALTO", "#E0703A"),
    "MERODEO": ("Permanencia prolongada", "MEDIO", "#C98A00"),
    "PERSONA_CAIDA": ("Persona caída", "CRÍTICO", "#DC3C3D"),
    "MANOS_ARRIBA": ("Manos arriba / auxilio", "CRÍTICO", "#DC3C3D"),
    "POSTURA_AGACHADA": ("Persona agachada", "ALTO", "#E0703A"),
    "CORRIENDO": ("Persona corriendo", "MEDIO", "#C98A00"),
    "IDENTIFICADO": ("Personal identificado", "INFO", "#0A8A1E"),
}

E = {
    "t": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17, textColor=AZUL, leading=21),
    "s": ParagraphStyle("s", fontName="Helvetica", fontSize=9, textColor=GRIS, leading=12),
    "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11, textColor=AZUL, spaceBefore=10, spaceAfter=5),
    "p": ParagraphStyle("p", fontName="Helvetica", fontSize=9, leading=12, alignment=TA_LEFT),
    "c": ParagraphStyle("c", fontName="Helvetica", fontSize=7.5, leading=9, textColor=GRIS),
    "k": ParagraphStyle("k", fontName="Helvetica-Bold", fontSize=15, leading=18),
    "kl": ParagraphStyle("kl", fontName="Helvetica", fontSize=7, textColor=GRIS, leading=9),
}


def _bonito(x):
    return str(x).replace("_", " ")


def _img(ruta, ancho, alto_max):
    img = cv2.imread(str(ruta))
    if img is None:
        return None
    h, w = img.shape[:2]
    esc = min(ancho / w, alto_max / h)
    return Image(str(ruta), width=w * esc, height=h * esc)


def _fotograma(video, frame_idx, destino):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, f = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(destino), f)
    return ok


def _pie(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINEA)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GRIS)
    canvas.drawString(18 * mm, 9.5 * mm, f"{PRODUCTO} {VERSION} · Informe generado automáticamente · Uso interno")
    canvas.drawRightString(A4[0] - 18 * mm, 9.5 * mm, f"Página {doc.page}")
    canvas.restoreState()


def generar_informe(carpeta):
    """Devuelve los bytes del PDF de la sesión guardada en `carpeta`."""
    res = {}
    if (carpeta / "resumen.json").exists():
        res = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(carpeta / "eventos.csv") if (carpeta / "eventos.csv").exists() else pd.DataFrame()
    alertas = ev[ev["tipo"] != "IDENTIFICADO"] if not ev.empty else ev
    try:
        inicio = time.strftime("%d/%m/%Y %H:%M:%S", time.strptime(carpeta.name, "ejecucion_%Y%m%d_%H%M%S"))
    except ValueError:
        inicio = carpeta.name
    criticas = alertas[alertas["tipo"].isin(["PERSONA_NO_AUTORIZADA", "ACCESO_INDEBIDO"])] if not alertas.empty else alertas

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=20 * mm,
                            title=f"Informe de incidentes {inicio}", author=PRODUCTO)
    ancho = A4[0] - 36 * mm
    h = []

    # ---------- encabezado
    estado, color_estado = (("INTRUSIÓN REGISTRADA", "#DC3C3D") if len(criticas) else
                            (("ALERTAS PARA REVISIÓN", "#C98A00") if len(alertas) else ("SIN INCIDENCIAS", "#0A8A1E")))
    cab = Table([[Paragraph(f"{PRODUCTO} · Informe de incidentes", E["t"]),
                  Paragraph(f'<font color="{color_estado}"><b>{estado}</b></font>',
                            ParagraphStyle("e", fontName="Helvetica-Bold", fontSize=10, alignment=2))],
                 [Paragraph("Sistema de detección de personas no autorizadas · Planta industrial", E["s"]), ""]],
                colWidths=[ancho * 0.68, ancho * 0.32])
    cab.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 1), (-1, 1), 1.2, AZUL),
                             ("BOTTOMPADDING", (0, 1), (-1, 1), 8)]))
    h += [cab, Spacer(1, 8)]

    datos = [["Sesión", carpeta.name, "Inicio", inicio],
             ["Cámara", res.get("camara", "—"), "Duración", f"{res.get('duracion_video_s', 0)} s · {res.get('frames', 0)} frames"],
             ["Emitido", time.strftime("%d/%m/%Y %H:%M:%S"), "Rendimiento", f"{res.get('fps_promedio_proceso', 0)} FPS"]]
    t = Table(datos, colWidths=[ancho * 0.13, ancho * 0.37, ancho * 0.15, ancho * 0.35])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8.5),
                           ("FONT", (2, 0), (2, -1), "Helvetica-Bold", 8.5), ("TEXTCOLOR", (0, 0), (0, -1), GRIS),
                           ("TEXTCOLOR", (2, 0), (2, -1), GRIS), ("BACKGROUND", (0, 0), (-1, -1), FONDO),
                           ("BOX", (0, 0), (-1, -1), 0.5, LINEA), ("TOPPADDING", (0, 0), (-1, -1), 4)]))
    h += [t]

    # ---------- indicadores
    ident = [n for n in res.get("identidades", []) if n != "Desconocido"]
    kp = [("Personas detectadas", res.get("personas_distintas", 0), "#1F3A5F"),
          ("No autorizadas", res.get("personas_no_autorizadas", 0), "#DC3C3D"),
          ("Alertas", len(alertas), "#C98A00"),
          ("Personal identificado", len(ident), "#0A8A1E")]
    celdas = [[Paragraph(f'<font color="{c}">{v}</font>', E["k"]) for _, v, c in kp],
              [Paragraph(l.upper(), E["kl"]) for l, _, _ in kp]]
    k = Table(celdas, colWidths=[ancho / 4] * 4)
    k.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, LINEA), ("INNERGRID", (0, 0), (-1, -1), 0.5, LINEA),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, 0), 7)]))
    h += [Paragraph("Resumen", E["h"]), k]

    # ---------- conclusiones
    txt = []
    if len(criticas):
        ids = sorted(criticas["track_id"].unique())
        zonas = sorted(criticas["zona"].map(_bonito).unique())
        txt.append(f"Se registraron <b>{len(criticas)} alerta(s) crítica(s)</b> asociadas a {len(ids)} persona(s) "
                   f"(ID {', '.join(map(str, ids))}) en: {', '.join(zonas)}.")
    else:
        txt.append("No se registraron intrusiones durante la sesión.")
    if ident:
        txt.append(f"Personal autorizado identificado: {', '.join(_bonito(n) for n in ident)}.")
    if res.get("keyframes_vo", 0):
        txt.append(f"La cámara de patrullaje reconstruyó su recorrido con {res['keyframes_vo']} keyframes de odometría visual.")
    h += [Paragraph("Conclusiones", E["h"])] + [Paragraph("• " + x, E["p"]) for x in txt]

    # ---------- fotograma del primer incidente crítico
    video = carpeta / "video_anotado.mp4"
    if len(criticas) and video.exists():
        tmp = carpeta / "_informe_fotograma.jpg"
        e0 = criticas.iloc[0]
        if _fotograma(video, e0["frame"], tmp):
            im = _img(tmp, ancho, 85 * mm)
            if im:
                h += [KeepTogether([Paragraph("Primer incidente crítico", E["h"]), im,
                                    Paragraph(f"{e0['hora']} · ID {e0['track_id']} · {NIVEL.get(e0['tipo'], (e0['tipo'],))[0]} · "
                                              f"{_bonito(e0['zona'])} · t = {e0['t_video_s']} s", E["c"])])]

    # ---------- tabla de alertas
    h.append(Paragraph(f"Registro de alertas ({len(alertas)})", E["h"]))
    if alertas.empty:
        h.append(Paragraph("Sin alertas.", E["p"]))
    else:
        filas = [["Hora", "Nivel", "Evento", "ID", "Persona", "Zona", "Detalle"]]
        estilos = []
        for i, (_, r) in enumerate(alertas.head(60).iterrows(), 1):
            texto, nivel, col = NIVEL.get(r["tipo"], (r["tipo"], "INFO", "#5B6575"))
            persona = "Sin identificar" if str(r["persona"]) in ("Pendiente", "nan") else _bonito(r["persona"])
            filas.append([r["hora"], nivel, texto, str(r["track_id"]), persona, _bonito(r["zona"]),
                          Paragraph(_bonito(r.get("detalle", "")) if pd.notna(r.get("detalle", "")) else "", E["c"])])
            estilos.append(("TEXTCOLOR", (1, i), (1, i), colors.HexColor(col)))
        t = Table(filas, colWidths=[ancho * x for x in (0.09, 0.09, 0.19, 0.05, 0.15, 0.15, 0.28)], repeatRows=1)
        t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 7.8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.8),
                               ("FONT", (1, 1), (1, -1), "Helvetica-Bold", 7.5), ("BACKGROUND", (0, 0), (-1, 0), AZUL),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, FONDO]),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.3, LINEA)] + estilos))
        h.append(t)
        if len(alertas) > 60:
            h.append(Paragraph(f"Se muestran 60 de {len(alertas)} alertas. La bitácora completa está en eventos.csv.", E["c"]))

    # ---------- evidencias
    capturas = [carpeta / c for c in alertas.get("captura", pd.Series(dtype=str)).dropna() if str(c)]
    capturas = [c for c in capturas if c.exists()][:12]
    if capturas:
        celdas, fila = [], []
        for c in capturas:
            partes = c.stem.split("_")
            im = _img(c, ancho / 4 - 8, 45 * mm)
            fila.append([im, Paragraph(f"{partes[1].upper()} · {NIVEL.get('_'.join(partes[2:]), ('',))[0]}", E["c"])])
            if len(fila) == 4:
                celdas.append(fila)
                fila = []
        if fila:
            celdas.append(fila + [""] * (4 - len(fila)))
        g = Table(celdas, colWidths=[ancho / 4] * 4)
        g.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        h += [Paragraph("Evidencias fotográficas", E["h"]), g]

    # ---------- recorrido
    mapa = carpeta / "mapa_trayectoria.png"
    if mapa.exists() and res.get("keyframes_vo", 0):
        im = _img(mapa, ancho * 0.75, 110 * mm)
        if im:
            h += [KeepTogether([Paragraph("Recorrido de patrullaje y ubicación de alertas", E["h"]), im])]

    doc.build(h, onFirstPage=_pie, onLaterPages=_pie)
    (carpeta / "_informe_fotograma.jpg").unlink(missing_ok=True)
    return buf.getvalue()
