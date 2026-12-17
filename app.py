"""Centro de Monitoreo de Seguridad: detección de personas no autorizadas.

Ejecutar:  streamlit run app.py      (o doble clic en iniciar_app.bat)
"""
import base64
import copy
import io
import json
import shutil
import time
import wave
import zipfile

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml

from src import ui
from src.analitica import cargar_eventos, cargar_sesiones, evaluar_biometria, medir_velocidad
from src.reporte import generar_informe
from src.base_rostros import carpeta_trabajador, construir_base, leer_imagen, listar_fotos
from src.captura_rostro import CapturaGuiada
from src.sistema import SistemaVigilancia
from src.utils import cargar_yaml, ruta
from src.visual import _mapa

st.set_page_config(page_title=f"{ui.PRODUCTO} · Centro de Monitoreo", page_icon=str(ruta("assets/icono.png")),
                   layout="wide", initial_sidebar_state="collapsed")
ui.aplicar_estilos()

CFG_BASE = cargar_yaml("config.yaml")
ZONAS = list(CFG_BASE["zonas"]["reglas"].keys())
ZONAS_RESTRINGIDAS = [z for z, r in CFG_BASE["zonas"]["reglas"].items() if r.get("restringida")]
PRIVACIDAD = {
    "Ocultar rostro del personal autorizado": "verificados",
    "Ocultar rostro de no identificados": "desconocidos",
    "Ocultar todos los rostros": "todos",
    "No ocultar rostros": "ninguno",
}
COLUMNAS_EVENTOS = {"hora": "Hora", "t_video_s": "t video (s)", "tipo": "Evento", "track_id": "ID",
                    "persona": "Persona", "zona": "Zona", "detalle": "Detalle"}
INTRUSION = ["PERSONA_NO_AUTORIZADA", "ACCESO_INDEBIDO"]
ALARMA = INTRUSION + ["SIN_IDENTIFICAR", "PERSONA_CAIDA", "MANOS_ARRIBA"]   # eventos que activan la sirena
ICONO_EVENTO = {"PERSONA_NO_AUTORIZADA": "🚨", "ACCESO_INDEBIDO": "⛔", "SIN_IDENTIFICAR": "⚠️",
                "MERODEO": "⏱️", "IDENTIFICADO": "✅", "PERSONA_CAIDA": "🆘", "MANOS_ARRIBA": "🙌",
                "POSTURA_AGACHADA": "🔻", "CORRIENDO": "🏃"}


# ================================================================ utilidades
def cargar_trabajadores():
    return cargar_yaml("workers.yaml").get("trabajadores", {}) or {}


def guardar_trabajadores(trab):
    with open(ruta("workers.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"trabajadores": trab}, f, allow_unicode=True, sort_keys=False)


@st.cache_data
def sonido_alarma():
    """Sirena corta de dos tonos (WAV generado, sin archivos externos)."""
    sr = 22050
    t = np.arange(int(sr * 1.6)) / sr
    f = np.where((t * 2.5).astype(int) % 2 == 0, 880, 660)
    onda = 0.45 * np.sign(np.sin(2 * np.pi * f * t)) * np.minimum(1, (1.6 - t) * 8)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((onda * 32767 * 0.6).astype(np.int16).tobytes())
    return buf.getvalue()


def nombre_evento(tipo):
    return ui.EVENTOS.get(tipo, (None, tipo, ""))[1]


def bonito(texto):
    return str(texto).replace("_", " ")


def nombres_con_biometria():
    bd = ruta(CFG_BASE["rostros"]["base_datos"])
    try:
        return set(np.load(bd)["nombres"].tolist()) if bd.exists() else set()
    except Exception:
        return set()


def actualizar_base():
    with st.spinner("Procesando biometría facial..."):
        reporte, error = construir_base(CFG_BASE["rostros"])
    if error:
        st.session_state["msg"] = ("error", error)
    else:
        detalle = ", ".join(f"{bonito(n)}: {ok}/{tot} fotos válidas" for n, (ok, tot) in reporte.items())
        st.session_state["msg"] = ("success", f"Biometría actualizada. {detalle}")


@st.cache_data(show_spinner=False)
def miniatura(path_str, _mtime):
    """Foto cuadrada de 160 px en base64 (se recalcula si el archivo cambia)."""
    img = leer_imagen(path_str)
    if img is None:
        return None
    h, w = img.shape[:2]
    lado = min(h, w)
    y0 = max(0, int((h - lado) * 0.25))          # recorte cargado hacia arriba (rostro)
    x0 = (w - lado) // 2
    img = cv2.resize(img[y0:y0 + lado, x0:x0 + lado], (160, 160))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode() if ok else None


def estado_modulos():
    cfg = CFG_BASE
    hay_rostros = ruta(cfg["rostros"]["detector"]).exists() and ruta(cfg["rostros"]["reconocedor"]).exists()
    n = len(nombres_con_biometria())
    if not hay_rostros:
        rostros = ("critico", "BIOMETRÍA: SIN MODELOS")
    else:
        rostros = ("bien" if n else "aviso", f"BIOMETRÍA: {n} PERSONAS")
    calib = ruta(cfg["odometria"]["calibracion"]).exists()
    return [
        ("bien", "DETECCIÓN Y TRACKING"),
        rostros,
        ("bien", "CÁMARA CALIBRADA") if calib else ("aviso", "CALIBRACIÓN APROX."),
    ]


# ================================================================ controles de vigilancia
FUENTES = ["Video", "Webcam", "Celular"]
EJEMPLO_URL = "http://192.168.1.5:8080/video"


def es_en_vivo(origen):
    """Webcam (índice) o celular / cámara IP (URL): no tienen un número fijo de frames."""
    return not isinstance(origen, str) or origen.lower().startswith(("http://", "https://", "rtsp://"))


def url_valida(url):
    url = (url or "").strip()
    return url if url.lower().startswith(("http://", "https://", "rtsp://")) else None


def guardar_subida(archivo):
    carpeta = ruta("data/videos/subidos")
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / archivo.name
    if not destino.exists() or destino.stat().st_size != archivo.size:
        destino.write_bytes(archivo.getbuffer())
    return str(destino)


def campo_url(clave):
    return url_valida(st.text_input("Dirección del celular", key=clave, placeholder=EJEMPLO_URL,
                                    help="App IP Webcam (Android) o DroidCam. El celular y la PC deben "
                                         "estar en la misma red Wi-Fi."))


def ajustes(cfg):
    """Ajustes avanzados comunes a todas las cámaras (botón de engranaje)."""
    with st.popover("", icon=":material/tune:", width="stretch", help="Ajustes"):
        cfg["rostros"]["habilitado"] = st.toggle("Reconocimiento facial", True)
        pose = cfg.setdefault("pose", {})
        pose["habilitado"] = st.toggle("Análisis de postura", True,
                                       help="Caídas, manos arriba, personas agachadas o corriendo")
        pose["dibujar_esqueleto"] = st.toggle("Mostrar esqueleto", True, disabled=not pose["habilitado"])
        cfg["privacidad"]["politica"] = PRIVACIDAD[st.selectbox("Privacidad", list(PRIVACIDAD))]
        cfg["eventos"]["max_s_permanencia"] = st.slider(
            "Permanencia máxima de un no autorizado (s)", 5, 120, int(cfg["eventos"]["max_s_permanencia"]), 5,
            help="Después de este tiempo se genera una alerta de merodeo")
        cfg["deteccion"]["confianza"] = st.slider("Confianza mínima de detección", 0.20, 0.80,
                                                  float(cfg["deteccion"]["confianza"]), 0.05)
        ancho = st.select_slider("Resolución de análisis", [480, 640, 800, 960, 1280],
                                 value=640 if st.session_state.get("ctl_modo") == "Varias cámaras" else 960,
                                 format_func=lambda v: f"{v} px")
        saltar = st.slider("Analizar 1 de cada N frames", 1, 4, 1, help="Valores mayores = más rápido")
        st.toggle("Alarma sonora en intrusiones", True, key="alarma")
    return ancho, saltar


def fija(cfg, zona, restringida=None):
    """Copia de la configuración para una cámara fija que vigila una zona."""
    c = copy.deepcopy(cfg)
    c["zonas"].update(modo="fija", zona_por_defecto=zona)
    if restringida is not None:
        c["zonas"]["reglas"][zona] = {"restringida": restringida}
    c["odometria"]["habilitado"] = False
    return c


def controles_una(cfg):
    fuente = st.segmented_control("Fuente", FUENTES, default="Video", label_visibility="collapsed",
                                  key="ctl_fuente") or "Video"
    tipo = st.segmented_control("Tipo de cámara", ["Cámara fija", "Patrullaje"], default="Cámara fija",
                                label_visibility="collapsed", key="ctl_tipo",
                                help="Patrullaje: recorrido con marcadores ArUco y odometría visual") or "Cámara fija"
    movil = tipo == "Patrullaje"
    zona, restringida = None, None
    if not movil:
        c1, c2 = st.columns([1.25, 1], vertical_alignment="center")
        zona = c1.selectbox("Zona", ZONAS, format_func=bonito, label_visibility="collapsed", key="ctl_zona")
        restringida = c2.toggle("Restringida", bool(cfg["zonas"]["reglas"][zona].get("restringida")),
                                key=f"ctl_rest_{zona}", help="Solo puede entrar el personal con permiso para esta zona")
    origen = None
    if fuente == "Video":
        with st.container(key="subida"):
            archivo = st.file_uploader("Grabación a analizar", type=["mp4", "avi", "mov", "mkv", "webm"],
                                       label_visibility="collapsed")
        if archivo is not None:
            origen = guardar_subida(archivo)
    elif fuente == "Webcam":
        origen = int(st.number_input("Índice de la cámara web", 0, 5, 0, help="0 = cámara integrada del equipo"))
    else:
        origen = campo_url("ctl_url")
    nombre = {"Webcam": "CAM-WEB", "Celular": "CAM-CEL"}.get(fuente, "CAM-PATRULLA" if movil else "CAM-01")
    return [{"nombre": nombre, "origen": origen, "zona": zona, "restringida": restringida, "movil": movil}]


def controles_varias():
    n = st.segmented_control("Cantidad de cámaras", [2, 3, 4], default=2, key="ctl_ncam",
                             format_func=lambda v: f"{v} cámaras", label_visibility="collapsed") or 2
    with st.container(key="subida"):
        archivos = st.file_uploader("Videos de las cámaras", type=["mp4", "avi", "mov", "mkv", "webm"],
                                    accept_multiple_files=True, label_visibility="collapsed")
    videos = {a.name: guardar_subida(a) for a in archivos or []}
    nombres = list(videos)
    camaras = []
    cols = st.columns(2, gap="small")
    for i in range(n):
        nombre = f"CAM-{i + 1:02d}"
        k = f"m{i}"
        # valores actuales (para la etiqueta del botón, que se dibuja antes que su contenido)
        fuente = st.session_state.get(f"{k}_fuente") or "Video"
        zona = st.session_state.get(f"{k}_zona", ZONAS[i % len(ZONAS)])
        if fuente == "Video":
            idx = min(i, len(nombres) - 1)
            vid = st.session_state.get(f"{k}_video") if st.session_state.get(f"{k}_video") in videos else (
                nombres[idx] if nombres else None)
            origen = videos.get(vid)
        elif fuente == "Webcam":
            origen = int(st.session_state.get(f"{k}_idx", 0))
        else:
            origen = url_valida(st.session_state.get(f"{k}_url"))
        listo = ":material/check_circle:" if origen is not None else ":material/radio_button_unchecked:"
        with cols[i % 2].popover(nombre, icon=listo, width="stretch", help=f"{nombre} · {bonito(zona)} · {fuente}"):
            st.selectbox("Zona", ZONAS, index=ZONAS.index(zona), format_func=bonito, key=f"{k}_zona")
            st.segmented_control("Fuente", FUENTES, default="Video", key=f"{k}_fuente")
            if fuente == "Video":
                if nombres:
                    st.selectbox("Video", nombres, index=nombres.index(vid) if vid in nombres else 0,
                                 key=f"{k}_video")
                else:
                    st.caption("Suba uno o más videos en el recuadro del panel.")
            elif fuente == "Webcam":
                st.number_input("Índice de la cámara web", 0, 5, 0, key=f"{k}_idx")
            else:
                campo_url(f"{k}_url")
        camaras.append({"nombre": nombre, "origen": origen, "zona": zona, "restringida": None, "movil": False})
    return camaras


def controles():
    """Controles de vigilancia (panel derecho). Devuelve la lista de cámaras y los ajustes comunes."""
    cfg = copy.deepcopy(CFG_BASE)
    ui.md(st, ui.rotulo("Cámaras"))
    modo = st.segmented_control("Modo", ["Una cámara", "Varias cámaras"], default="Una cámara",
                                label_visibility="collapsed", key="ctl_modo") or "Una cámara"
    camaras = controles_una(cfg) if modo == "Una cámara" else controles_varias()
    b1, b2, b3 = st.columns([2, 1.3, 0.7], gap="small")
    with b3:
        ancho, saltar = ajustes(cfg)
    for c in camaras:
        if c["movil"]:
            c["cfg"] = copy.deepcopy(cfg)
        else:
            c["cfg"] = fija(cfg, c["zona"], c["restringida"])
    listas = [c for c in camaras if c["origen"] is not None]
    iniciar = b1.button("Iniciar vigilancia", type="primary", icon=":material/play_arrow:",
                        disabled=not listas, width="stretch")
    b2.button("Detener", icon=":material/stop:", width="stretch")   # cualquier clic interrumpe el bucle
    return camaras, ancho, saltar, iniciar


# ================================================================ monitoreo en vivo
def datos_escena(r=None, n_alertas=0):
    """Cuatro cifras del panel derecho: [(etiqueta, valor, estado)]."""
    if r is None:
        return [("Personas", "—", "neutro"), ("Autorizadas", "—", "neutro"),
                ("No autorizadas", "—", "neutro"), ("Alertas", "—", "neutro")]
    return [("Personas", r["personas"], "neutro"),
            ("Autorizadas", r["autorizadas"], "bien" if r["autorizadas"] else "neutro"),
            ("No autorizadas", r["no_autorizadas"], "critico" if r["no_autorizadas"] else "neutro"),
            ("Alertas", n_alertas, "serio" if n_alertas else "neutro")]


def alerta_monitor(r):
    """Estado general de la escena: (estado, texto) para la cabecera de la cámara."""
    if r["no_autorizadas"]:
        n = r["no_autorizadas"]
        return "critico", f"INTRUSIÓN · {n} no autorizada{'s' if n > 1 else ''}"
    if r.get("sin_identificar"):
        return "serio", "VERIFICACIÓN PENDIENTE"
    return "bien", "ZONA SEGURA"


def abrir_fuente(cam, ancho, saltar):
    """Abre la fuente de una cámara y crea su sistema de vigilancia. Devuelve None si no entrega imagen."""
    origen = cam["origen"]
    cap = cv2.VideoCapture(origen)
    vivo = es_en_vivo(origen)
    if vivo:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # siempre el cuadro más reciente
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        cap.release()
        return None
    esc = min(1.0, ancho / frame.shape[1])
    redim = (lambda f: cv2.resize(f, None, fx=esc, fy=esc)) if esc < 1.0 else (lambda f: f)
    frame = redim(frame)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps <= 120 else 30.0
    sis = SistemaVigilancia(cam["cfg"], cargar_trabajadores(), frame.shape[1], frame.shape[0],
                            fps / saltar, con_panel=False, camara=cam["nombre"])
    total = 0 if vivo else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return dict(cam, cap=cap, sis=sis, frame=frame, redim=redim, vivo=vivo, total=max(0, total),
                leidos=1, ok=True, vistos=0, ultima=None, info="", estado=None)


def resumen_global(fuentes, todas=False):
    """Suma las cifras de todas las cámaras para el panel Escena."""
    r = {"personas": 0, "autorizadas": 0, "no_autorizadas": 0}
    alertas = 0
    for f in fuentes:
        rf = f["sis"].ultimo_resumen_frame
        if f["ok"] or todas:
            for k in r:
                r[k] += rf.get(k, 0)
        alertas += sum(1 for e in f["sis"].registro.eventos if e["tipo"] != "IDENTIFICADO")
    return r, alertas


def eventos_todos(fuentes):
    """Eventos de todas las cámaras, con el nombre de la cámara, en orden de hora."""
    if len(fuentes) == 1:
        return fuentes[0]["sis"].registro.eventos
    ev = [dict(e, camara=f["nombre"]) for f in fuentes for e in f["sis"].registro.eventos]
    return sorted(ev, key=lambda e: str(e.get("hora", "")))


def ejecutar(camaras, ancho, saltar, ph):
    camaras = [c for c in camaras if c["origen"] is not None]
    fuentes = []
    with st.spinner("Conectando cámaras e iniciando el sistema de vigilancia..."):
        for i, cam in enumerate(camaras):
            f = abrir_fuente(cam, ancho, saltar)
            if f is None:
                ui.md(ph["celdas"][i], ui.vista_camara(
                    None, info=f"{cam['nombre']} · {bonito(cam['zona'] or '')}",
                    vacio="No se pudo conectar. Revise la dirección o que el video exista."))
                st.toast(f"**{cam['nombre']}**: no se pudo abrir la fuente.", icon="⚠️")
                continue
            f["celda"] = ph["celdas"][i]
            fuentes.append(f)
    if not fuentes:
        return
    varias = len(camaras) > 1
    ultima_alarma, n_alarma, vuelta = 0.0, 0, 0
    try:
        while any(f["ok"] for f in fuentes):
            for f in fuentes:
                if not f["ok"]:
                    continue
                sis = f["sis"]
                f["ultima"] = sis.procesar(f["frame"])
                # avisos emergentes y alarma para los eventos nuevos
                for e in sis.registro.eventos[f["vistos"]:]:
                    persona = "Sin identificar" if e["persona"] in ("Pendiente", None) else bonito(e["persona"])
                    cam = f"{f['nombre']} · " if varias else ""
                    st.toast(f"**{nombre_evento(e['tipo'])}** · {cam}ID {e['track_id']} · {persona} · "
                             f"{bonito(e['zona'])}", icon=ICONO_EVENTO.get(e["tipo"], "ℹ️"))
                    if (e["tipo"] in ALARMA and st.session_state.get("alarma", True)
                            and time.time() - ultima_alarma > 6):
                        ultima_alarma, n_alarma = time.time(), n_alarma + 1
                        # unos bytes de silencio distintos cada vez obligan al navegador a reproducir de nuevo
                        ph["audio"].audio(sonido_alarma() + b"\x00\x00" * n_alarma, format="audio/wav",
                                          autoplay=True)
                f["vistos"] = len(sis.registro.eventos)
                if sis.idx % 5 == 1:
                    r = sis.ultimo_resumen_frame
                    avance = "EN VIVO" if f["vivo"] or not f["total"] else f"{100 * f['leidos'] / f['total']:.0f} %"
                    f["info"] = f"{bonito(r['zona'])} · {avance} · {sis.fps:.1f} FPS"
                    f["estado"] = alerta_monitor(r)
                    if ph["mapa"] is not None and sis.idx % 10 == 1:
                        alertas = [e for e in sis.registro.eventos if e["tipo"] != "IDENTIFICADO"]
                        m = _mapa(sis.vo.trayectoria, alertas, sis.zonas.marcas_mapa, 360)
                        ph["mapa"].image(cv2.cvtColor(m, cv2.COLOR_BGR2RGB), width="stretch")
                ui.md(f["celda"], ui.vista_camara(f["ultima"], info=f["info"], estado=f["estado"]))
                # siguiente cuadro
                for _ in range(saltar - 1):
                    f["cap"].grab()
                    f["leidos"] += 1
                ok, frame = f["cap"].read()
                f["leidos"] += 1
                if ok:
                    f["frame"] = f["redim"](frame)
                else:
                    # esta cámara terminó: se guarda su registro sin esperar a las demás
                    f["ok"] = False
                    f["cap"].release()
                    st.session_state["ultimo_resumen"] = sis.finalizar()
                    f["guardado"] = True
                    ui.md(f["celda"], ui.vista_camara(f["ultima"], info="Análisis finalizado",
                                                      estado=("bien", "FINALIZADO")))
            vuelta += 1
            if vuelta % 5 == 1:
                r, n_alertas = resumen_global(fuentes)
                ui.md(ph["kpi"], ui.cifras(datos_escena(r, n_alertas)))
                ui.md(ph["log"], ui.bitacora(eventos_todos(fuentes)))
            if not varias and fuentes[0]["total"]:
                ph["barra"].progress(min(1.0, fuentes[0]["leidos"] / fuentes[0]["total"]))
    finally:
        # También se ejecuta al pulsar "Detener": guarda video, bitácora, mapa y resumen de cada cámara
        for f in fuentes:
            if not f.get("guardado"):
                f["cap"].release()
                st.session_state["ultimo_resumen"] = f["sis"].finalizar()
    for f in fuentes:
        ui.md(f["celda"], ui.vista_camara(f["ultima"], info="Análisis finalizado", estado=("bien", "FINALIZADO")))
    r, n_alertas = resumen_global(fuentes, todas=True)
    ui.md(ph["kpi"], ui.cifras(datos_escena(r, n_alertas)))
    ui.md(ph["log"], ui.bitacora(eventos_todos(fuentes)))
    ph["barra"].empty()
    st.toast("Vigilancia finalizada. El registro está en la sección Incidentes.", icon="✅")


def tab_monitoreo(col_v, col_p):
    with col_p:
        camaras, ancho, saltar, iniciar = controles()
        ui.md(st, ui.rotulo("Escena"))
        ph = {"kpi": st.empty()}
        ui.md(st, ui.rotulo("Bitácora"))
        ph["log"] = st.empty()
        ph["mapa"] = None
        if len(camaras) == 1 and camaras[0]["movil"]:
            ui.md(st, ui.rotulo("Recorrido"))
            ph["mapa"] = st.empty()
        with st.container(key="oculto_audio"):
            ph["audio"] = st.empty()
    n = len(camaras)
    with col_v:
        if n == 1:
            with st.container(key="zona_cam"):
                ph["celdas"] = [st.empty()]
        else:
            with st.container(key=f"grid_cam_{'fila' if n == 2 else 'cuad'}"):
                ph["celdas"] = []
                for fila in range(0, n, 2):
                    cols = st.columns(2, gap="small")
                    ph["celdas"] += [cols[j].empty() for j in range(min(2, n - fila))]
        ph["barra"] = st.empty()

    if iniciar:
        ejecutar(camaras, ancho, saltar, ph)
        return
    ui.md(ph["kpi"], ui.cifras(datos_escena()))
    for cam, celda in zip(camaras, ph["celdas"]):
        if cam["origen"] is None:
            texto = ("Configure esta cámara en el panel derecho." if n > 1 else
                     "Cargue una grabación, elija la webcam o conecte un celular en el panel derecho.")
        else:
            texto = "Fuente lista. Pulse Iniciar vigilancia."
        ui.md(celda, ui.vista_camara(None, info=f"{cam['nombre']} · {bonito(cam['zona'] or 'Patrullaje')}",
                                     vacio=texto))
    ui.md(ph["log"], ui.bitacora([]))
    if ph["mapa"] is not None:
        ui.md(ph["mapa"], ui.sin_senal("SIN RECORRIDO", "Aparecerá al iniciar el patrullaje.", "", chico=True))


# ================================================================ personal autorizado
def guardar_fotos(nombre, archivos):
    carpeta = carpeta_trabajador(nombre)
    carpeta.mkdir(parents=True, exist_ok=True)
    for f in archivos or []:
        (carpeta / f.name).write_bytes(f.getbuffer())


def captura_guiada():
    """Abre la webcam y guía al trabajador hasta completar el círculo de puntos.

    Las fotos quedan en st.session_state["capturas_registro"] (bytes JPG).
    """
    camara = CFG_BASE.get("camara_registro", 0)
    cap = cv2.VideoCapture(camara)
    if not cap.isOpened():
        st.error("No se pudo abrir la cámara. Revise que esté conectada y que no la use otra aplicación.")
        return
    guia = CapturaGuiada(CFG_BASE["rostros"])
    c1, c2, c3 = st.columns([1, 1.4, 1])
    vista, texto = c2.empty(), c2.empty()
    ultimo, t0 = None, time.time()
    try:
        while not guia.completo and time.time() - t0 < 60:
            ok, frame = cap.read()
            if not ok:
                st.error("La cámara no entrega imágenes.")
                return
            vista.image(cv2.cvtColor(guia.procesar(frame), cv2.COLOR_BGR2RGB), width="stretch")
            if guia.mensaje != ultimo:
                ultimo = guia.mensaje
                texto.markdown(f"<p style='text-align:center;font-size:1.05rem'>{ultimo}</p>",
                               unsafe_allow_html=True)
        # último cuadro con el check
        vista.image(cv2.cvtColor(guia.procesar(frame), cv2.COLOR_BGR2RGB), width="stretch")
    finally:
        cap.release()
    if guia.completo:
        st.session_state["capturas_registro"] = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                                                 for f in guia.fotos]
        texto.success(f"Rostro registrado correctamente: {len(guia.fotos)} fotos capturadas.", icon="✅")
    else:
        texto.warning("Tiempo agotado. Vuelva a intentarlo con el rostro centrado y buena iluminación.")


@st.dialog("Registrar personal autorizado", width="large")
def dialogo_registro():
    c1, c2 = st.columns(2)
    nombre = c1.text_input("Nombre completo *", placeholder="Ej. Ana Pérez")
    codigo = c2.text_input("Código de empleado", placeholder="Ej. EMP-0142")
    cargo = c1.text_input("Cargo", placeholder="Ej. Soldadora")
    area = c2.text_input("Área", placeholder="Ej. Producción")
    zonas = st.multiselect("Zonas restringidas autorizadas", ZONAS_RESTRINGIDAS, format_func=bonito,
                           placeholder="Ninguna: solo áreas generales")

    metodo = st.segmented_control("Registro del rostro", ["Captura guiada con cámara", "Subir fotografías"],
                                  default="Captura guiada con cámara")
    fotos = []
    capturas = st.session_state.get("capturas_registro", [])
    if metodo == "Subir fotografías":
        fotos = st.file_uploader("Fotografías del rostro *", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                                 key="fotos_registro",
                                 help="Entre 5 y 20 fotos nítidas, de frente y con ligeros giros de cabeza")
    else:
        st.caption("Coloque el rostro dentro del círculo y permanezca quieto. Los puntos se pondrán en verde "
                   "a medida que se capturan las fotos.")
        b1, b2 = st.columns(2)
        if b1.button("Iniciar captura del rostro", icon=":material/photo_camera:",
                     type="secondary" if capturas else "primary"):
            st.session_state.pop("capturas_registro", None)
            captura_guiada()
            capturas = st.session_state.get("capturas_registro", [])
        elif capturas:
            st.success(f"Rostro capturado: {len(capturas)} fotos listas.", icon="✅")
        if capturas and b2.button("Repetir captura", icon=":material/restart_alt:"):
            st.session_state.pop("capturas_registro", None)
            st.rerun(scope="fragment")

    st.caption("Las fotografías se usan solo para generar la plantilla biométrica del control de acceso.")
    if st.button("Registrar personal", type="primary", icon=":material/how_to_reg:"):
        clave = nombre.strip().replace(" ", "_")
        if not clave:
            st.error("El nombre es obligatorio.")
            return
        if not fotos and not capturas:
            st.error("Capture el rostro con la cámara o agregue al menos una fotografía.")
            return
        trab = cargar_trabajadores()
        guardar_fotos(clave, fotos)
        sello = time.strftime("%Y%m%d_%H%M%S")
        for i, jpg in enumerate(capturas):
            (carpeta_trabajador(clave) / f"guiada_{sello}_{i:02d}.jpg").write_bytes(jpg)
        st.session_state.pop("capturas_registro", None)
        trab[clave] = {"codigo": codigo.strip(), "cargo": cargo.strip(), "area": area.strip(),
                       "zonas_autorizadas": zonas}
        guardar_trabajadores(trab)
        actualizar_base()
        st.rerun()


def gestionar_personal(clave, datos):
    """Contenido del menú 'Gestionar' de cada ficha."""
    zonas = st.multiselect("Zonas autorizadas", ZONAS_RESTRINGIDAS, format_func=bonito, key=f"z_{clave}",
                           default=[z for z in datos.get("zonas_autorizadas", []) if z in ZONAS_RESTRINGIDAS])
    cargo = st.text_input("Cargo", datos.get("cargo", ""), key=f"c_{clave}")
    nuevas = st.file_uploader("Agregar fotografías", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                              key=f"fotos_{clave}")
    foto_cam = None
    if st.toggle("Tomar foto con la cámara", key=f"tc_{clave}"):
        foto_cam = st.camera_input("Captura", key=f"cam_{clave}", label_visibility="collapsed")
    if st.button("Guardar cambios", type="primary", key=f"g_{clave}", icon=":material/save:"):
        trab = cargar_trabajadores()
        trab[clave] = {**trab.get(clave, {}), "cargo": cargo.strip(), "zonas_autorizadas": zonas}
        guardar_trabajadores(trab)
        guardar_fotos(clave, nuevas)
        if foto_cam is not None:
            (carpeta_trabajador(clave) / f"cam_{time.strftime('%Y%m%d_%H%M%S')}.jpg").write_bytes(foto_cam.getvalue())
        if nuevas or foto_cam is not None:
            actualizar_base()
        else:
            st.session_state["msg"] = ("success", f"Datos de {bonito(clave)} actualizados.")
        st.rerun()
    st.divider()
    confirmar = st.checkbox("Confirmo dar de baja a esta persona", key=f"cd_{clave}")
    if st.button("Dar de baja", key=f"d_{clave}", icon=":material/person_remove:", disabled=not confirmar):
        trab = cargar_trabajadores()
        trab.pop(clave, None)
        guardar_trabajadores(trab)
        shutil.rmtree(carpeta_trabajador(clave), ignore_errors=True)
        actualizar_base()
        st.rerun()


def tab_personal():
    if "msg" in st.session_state:
        tipo, txt = st.session_state.pop("msg")
        getattr(st, tipo)(txt)

    trab = cargar_trabajadores()
    biometria = nombres_con_biometria()
    n_fotos = {n: len(listar_fotos(n)) for n in trab}

    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        ui.md(st, ui.seccion("Personal autorizado",
                             "Registro biométrico del personal con acceso a la planta y sus permisos por zona"))
    with c2:
        b1, b2 = st.columns(2)
        if b1.button("Registrar personal", type="primary", icon=":material/person_add:"):
            dialogo_registro()
        if b2.button("Actualizar biometría", icon=":material/sync:"):
            actualizar_base()
            st.rerun()

    activos = sum(1 for n in trab if n in biometria)
    ui.md(st, ui.kpis([
        {"lbl": "Personal registrado", "val": len(trab)},
        {"lbl": "Biometría activa", "val": activos,
         "sub": ("bien", "Listos para verificación") if activos else None},
        {"lbl": "Pendientes", "val": len(trab) - activos,
         "sub": ("aviso", "Sin fotos válidas") if len(trab) - activos else ("bien", "Todo en orden")},
        {"lbl": "Zonas restringidas", "val": len(ZONAS_RESTRINGIDAS)},
    ]))

    if not trab:
        with st.container(key="card_vacio"):
            ui.md(st, ui.sin_senal("SIN PERSONAL REGISTRADO",
                                   "Pulse <b>Registrar personal</b> para agregar al primer trabajador autorizado.",
                                   ui.ICONO_PERSONA))
        return

    busqueda = st.text_input("Buscar", placeholder="Buscar por nombre, cargo, área o código",
                             label_visibility="collapsed")
    q = busqueda.strip().lower()
    lista = [(n, d) for n, d in trab.items()
             if not q or q in " ".join([bonito(n), d.get("cargo", ""), d.get("area", ""), d.get("codigo", "")]).lower()]
    if not lista:
        st.info("Ningún registro coincide con la búsqueda.")
        return

    cols = st.columns(3, gap="small")
    for i, (clave, d) in enumerate(lista):
        fotos = listar_fotos(clave)
        foto = miniatura(str(fotos[0]), fotos[0].stat().st_mtime) if fotos else None
        with cols[i % 3]:
            with st.container(key=f"card_per_{i}"):
                ui.md(st, ui.ficha_personal(clave, d.get("cargo", ""), d.get("codigo", ""), d.get("area", ""),
                                            d.get("zonas_autorizadas", []) or [], n_fotos[clave],
                                            clave in biometria, foto))
                with st.popover("Gestionar", icon=":material/manage_accounts:"):
                    gestionar_personal(clave, d)


# ================================================================ incidentes
def fecha_legible(p):
    try:
        texto = time.strftime("%d/%m/%Y · %H:%M:%S", time.strptime(p.name, "ejecucion_%Y%m%d_%H%M%S"))
    except ValueError:
        return p.name
    try:
        cam = json.loads((p / "resumen.json").read_text(encoding="utf-8")).get("camara")
        return f"{texto} · {cam}" if cam else texto
    except (OSError, ValueError):
        return texto


def zip_carpeta(carpeta):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in carpeta.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(carpeta))
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def informe_pdf(carpeta, _mtime):
    from pathlib import Path
    return generar_informe(Path(carpeta))


def tab_incidentes():
    corridas = sorted(ruta("outputs").glob("ejecucion_*"), reverse=True)
    ui.md(st, ui.seccion("Registro de incidentes", "Evidencias, bitácora y grabación de cada sesión de vigilancia"))
    if not corridas:
        with st.container(key="card_sin_inc"):
            ui.md(st, ui.sin_senal("SIN SESIONES REGISTRADAS",
                                   "Inicie una vigilancia en la sección Monitoreo para generar registros."))
        return
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    sel = c1.selectbox("Sesión de vigilancia", corridas, format_func=fecha_legible)
    c2.button("Actualizar", icon=":material/refresh:")

    f_res, f_ev = sel / "resumen.json", sel / "eventos.csv"
    res = json.loads(f_res.read_text(encoding="utf-8")) if f_res.exists() else {}
    if not res:
        st.warning("Esta sesión no terminó correctamente (no tiene resumen).")
    ev = pd.read_csv(f_ev) if f_ev.exists() else pd.DataFrame(columns=list(COLUMNAS_EVENTOS) + ["captura"])
    alertas = ev[ev["tipo"] != "IDENTIFICADO"]
    personas = res.get("personas_distintas") or ev["track_id"].nunique()
    intrusos = res.get("personas_no_autorizadas", ev[ev["tipo"].isin(INTRUSION)]["track_id"].nunique())
    identificados = [n for n in res.get("identidades", []) if n != "Desconocido"]

    ui.md(st, ui.kpis([
        {"lbl": "Duración", "val": f"{res.get('duracion_video_s', 0)} s",
         "sub": ("neutro", f"{res.get('frames', 0)} frames")},
        {"lbl": "Personas detectadas", "val": personas or 0},
        {"lbl": "No autorizadas", "val": intrusos,
         "sub": ("critico", "Intrusión registrada") if intrusos else ("bien", "Sin intrusos")},
        {"lbl": "Alertas", "val": len(alertas),
         "sub": ("serio", "Requieren revisión") if len(alertas) else ("bien", "Sin incidencias")},
        {"lbl": "Personal identificado", "val": len(identificados)},
    ]))

    col_v, col_r = st.columns([3, 2], gap="small")
    with col_v:
        with st.container(key="card_cam_rec"):
            ui.md(st, ui.titulo_card("Grabación anotada", ui.nota(fecha_legible(sel))))
            video = sel / "video_anotado.mp4"
            if video.exists():
                st.video(str(video))
            else:
                ui.md(st, ui.sin_senal("SIN GRABACIÓN", "Esta sesión no guardó video.", chico=True))
    with col_r:
        with st.container(key="card_tipos"):
            ui.md(st, ui.titulo_card("Eventos por tipo"))
            ui.md(st, ui.lista_conteo(ev["tipo"].value_counts().to_dict()))
        mapa = sel / "mapa_trayectoria.png"
        if mapa.exists() and res.get("keyframes_vo", 0) > 0:
            with st.container(key="card_mapa_res"):
                ui.md(st, ui.titulo_card("Recorrido de patrullaje"))
                st.image(str(mapa))

    with st.container(key="card_tabla"):
        ui.md(st, ui.titulo_card("Bitácora completa", ui.nota(f"{len(ev)} registros")))
        if ev.empty:
            ui.md(st, ui.bitacora([]))
        else:
            tipos = st.multiselect("Filtrar por tipo", sorted(ev["tipo"].unique()), format_func=nombre_evento,
                                   placeholder="Todos los eventos", label_visibility="collapsed")
            vista = ev[ev["tipo"].isin(tipos)] if tipos else ev
            vista = vista.assign(tipo=vista["tipo"].map(nombre_evento), persona=vista["persona"].map(bonito),
                                 zona=vista["zona"].map(bonito))
            vista = vista[[c for c in COLUMNAS_EVENTOS if c in vista.columns]].rename(columns=COLUMNAS_EVENTOS)
            st.dataframe(vista, hide_index=True, width="stretch", height=300)

    capturas = sorted((sel / "capturas").glob("*.jpg"))
    if capturas:
        with st.container(key="card_evidencias"):
            ui.md(st, ui.titulo_card("Evidencias fotográficas", ui.nota(f"{len(capturas)} capturas")))
            cols = st.columns(6)
            for i, p in enumerate(capturas[-18:]):
                partes = p.stem.split("_")
                cols[i % 6].image(str(p), caption=f"{partes[1].upper()} · {nombre_evento('_'.join(partes[2:]))}")

    d0, d1, d2, _ = st.columns([1.2, 1, 1, 2])
    with st.spinner("Preparando informe..."):
        pdf = informe_pdf(str(sel), f_ev.stat().st_mtime if f_ev.exists() else 0)
    d0.download_button("Informe PDF", pdf, f"informe_{sel.name}.pdf", "application/pdf", type="primary",
                       icon=":material/picture_as_pdf:")
    if f_ev.exists():
        d1.download_button("Bitácora (CSV)", f_ev.read_bytes(), "bitacora.csv", "text/csv",
                           icon=":material/download:")
    d2.download_button("Expediente (ZIP)", zip_carpeta(sel), f"{sel.name}.zip", "application/zip",
                       icon=":material/folder_zip:")


# ================================================================ ayuda
def tab_ayuda():
    with st.container(key="card_arq"):
        ui.md(st, ui.titulo_card("Arquitectura del sistema", ui.nota("flujo por cada frame")))
        ui.md(st, ui.arquitectura())
    ui.md(st, ui.seccion("Procedimiento de operación", "Cuatro pasos para vigilar una zona"))
    ui.md(st, ui.pasos([
        ("Registrar personal", "En Personal autorizado, registre a cada trabajador con fotos de su rostro y sus zonas."),
        ("Configurar", "En el panel derecho elija Una cámara o Varias cámaras, la fuente (video, webcam o celular) y la zona."),
        ("Vigilar", "En Monitoreo pulse Iniciar vigilancia. Detener guarda la sesión hasta ese momento."),
        ("Revisar", "En Incidentes revise la grabación y las evidencias, y descargue el informe PDF o el expediente."),
    ]))
    col1, col2 = st.columns(2, gap="small")
    with col1:
        with st.container(key="card_ayuda_tareas"):
            ui.md(st, ui.titulo_card("Tareas de visión artificial"))
            ui.md(st, ui.filas([
                ("Detección (YOLO)", "Personas y objetos que portan"),
                ("Tracking (ByteTrack)", "ID, trazado y tiempo de permanencia"),
                ("Reconocimiento facial", "Quién es y si está autorizado"),
                ("Odometría visual", "Dónde se vio a cada intruso"),
                ("Privacidad", "Oculta el rostro del personal autorizado"),
            ]))
    with col2:
        with st.container(key="card_ayuda_colores"):
            ui.md(st, ui.titulo_card("Códigos de color en el video"))
            ui.md(st, ui.leyenda([
                ("aviso", "Amarillo", "Verificando identidad"),
                ("bien", "Verde", "Personal autorizado"),
                ("critico", "Rojo", "Persona no autorizada o con alerta"),
                ("neutro", "Gris", "Objeto detectado"),
            ]))


# ================================================================ gráficos (Altair, tema oscuro)
ACENTO = ui.COLOR["acento"]


def _tema(chart, alto=240):
    return (chart.properties(height=alto, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor="#7F8B99", titleColor="#7F8B99", gridColor="#1A2230", domainColor="#2A3544",
                            tickColor="#2A3544", labelFont="Inter", titleFont="Inter", labelFontSize=11,
                            titleFontSize=11, titleFontWeight=500)
            .configure_legend(labelColor="#C9D1DD", titleColor="#7F8B99", labelFont="Inter", orient="top")
            .configure_text(font="Inter"))


def barras(df, x, y, titulo_x, titulo_y, horizontal=False, color=None, alto=240, orden=None):
    """Barras de una serie (un solo color) con extremos redondeados y tooltip."""
    marca = alt.Chart(df).mark_bar(
        cornerRadiusEnd=4, color=color or ACENTO,
        **({"height": {"band": 0.62}} if horizontal else {"width": {"band": 0.62}}))
    tip = [alt.Tooltip(f"{x}:N" if not horizontal else f"{y}:N", title=titulo_x if not horizontal else titulo_y),
           alt.Tooltip(f"{y}:Q" if not horizontal else f"{x}:Q", title=titulo_y if not horizontal else titulo_x)]
    if horizontal:
        enc = marca.encode(x=alt.X(f"{x}:Q", title=titulo_x, axis=alt.Axis(tickMinStep=1, format="d")),
                           y=alt.Y(f"{y}:N", title=None, sort=orden or "-x", axis=alt.Axis(labelLimit=180)), tooltip=tip)
    else:
        enc = marca.encode(x=alt.X(f"{x}:O", title=titulo_x, sort=orden, axis=alt.Axis(labelAngle=0)),
                           y=alt.Y(f"{y}:Q", title=titulo_y, axis=alt.Axis(tickMinStep=1, format="d")), tooltip=tip)
    return _tema(enc, alto)


# ================================================================ estadísticas
def tab_estadisticas():
    ui.md(st, ui.seccion("Estadísticas de seguridad", "Histórico acumulado de todas las sesiones de vigilancia"))
    ev_todo = cargar_eventos()
    ses = cargar_sesiones()
    if ses.empty:
        with st.container(key="card_est_vacio"):
            ui.md(st, ui.sin_senal("SIN DATOS HISTÓRICOS",
                                   "Las estadísticas aparecen después de la primera sesión de vigilancia."))
        return

    periodo = st.segmented_control("Periodo", ["Hoy", "Últimos 7 días", "Últimos 30 días", "Todo"], default="Todo",
                                   label_visibility="collapsed")
    hoy = pd.Timestamp.now().normalize()
    desde = {"Hoy": hoy, "Últimos 7 días": hoy - pd.Timedelta(days=6),
             "Últimos 30 días": hoy - pd.Timedelta(days=29)}.get(periodo)
    if desde is not None:
        ses = ses[ses["inicio"] >= desde]
        ev_todo = ev_todo[ev_todo["fecha_hora"] >= desde] if not ev_todo.empty else ev_todo
    ev = ev_todo[ev_todo["tipo"] != "IDENTIFICADO"] if not ev_todo.empty else ev_todo
    criticos = ev[ev["tipo"].isin(INTRUSION)] if not ev.empty else ev
    ident = ev_todo[ev_todo["tipo"] == "IDENTIFICADO"] if not ev_todo.empty else ev_todo

    ui.md(st, ui.kpis([
        {"lbl": "Sesiones", "val": len(ses),
         "sub": ("neutro", f"{ses['duracion_s'].sum() / 60:.1f} min analizados")},
        {"lbl": "Alertas", "val": len(ev)},
        {"lbl": "Intrusiones", "val": len(criticos),
         "sub": ("critico", "Alertas críticas") if len(criticos) else ("bien", "Sin intrusiones")},
        {"lbl": "Personas detectadas", "val": int(ses["personas"].sum())},
        {"lbl": "Personal identificado", "val": ident["persona"].nunique() if not ident.empty else 0},
    ]))
    if ev.empty:
        st.info("No hay alertas en el periodo seleccionado.")
        return

    c1, c2 = st.columns(2, gap="small")
    with c1, st.container(key="card_est_dia"):
        ui.md(st, ui.titulo_card("Alertas por día"))
        d = ev.groupby("dia").size()
        d.index = pd.to_datetime(d.index)
        # al menos los últimos 7 días, con ceros donde no hubo alertas
        rango = pd.date_range(min(d.index.min(), hoy - pd.Timedelta(days=6)), max(d.index.max(), hoy))
        d = d.reindex(rango, fill_value=0).rename_axis("dia").reset_index(name="alertas")
        d["dia"] = d["dia"].dt.strftime("%d/%m")
        st.altair_chart(barras(d, "dia", "alertas", "Día", "Alertas", orden=list(d["dia"])), width="stretch")
    with c2, st.container(key="card_est_hora"):
        ui.md(st, ui.titulo_card("Alertas por hora del día", ui.nota("franjas de mayor riesgo")))
        h = ev.groupby("hora_dia").size().reindex(range(24), fill_value=0).reset_index(name="alertas")
        h["hora"] = h["hora_dia"].map(lambda x: f"{x:02d}h")
        st.altair_chart(barras(h, "hora", "alertas", "Hora", "Alertas", orden=list(h["hora"])),
                        width="stretch")

    c3, c4, c5 = st.columns(3, gap="small")
    with c3, st.container(key="card_est_tipo"):
        ui.md(st, ui.titulo_card("Alertas por tipo"))
        t = ev["tipo"].value_counts().reset_index()
        t.columns = ["tipo", "alertas"]
        t["evento"] = t["tipo"].map(nombre_evento)
        t["color"] = t["tipo"].map(lambda x: ui.COLOR[ui.EVENTOS.get(x, ("neutro",))[0]])
        graf = alt.Chart(t).mark_bar(cornerRadiusEnd=4, height={"band": 0.62}).encode(
            x=alt.X("alertas:Q", title="Alertas", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("evento:N", title=None, sort="-x", axis=alt.Axis(labelLimit=180)), color=alt.Color("color:N", scale=None),
            tooltip=[alt.Tooltip("evento:N", title="Evento"), alt.Tooltip("alertas:Q", title="Alertas")])
        st.altair_chart(_tema(graf, 200), width="stretch")
    with c4, st.container(key="card_est_zona"):
        ui.md(st, ui.titulo_card("Alertas por zona"))
        z = ev["zona"].map(bonito).value_counts().reset_index()
        z.columns = ["zona", "alertas"]
        st.altair_chart(barras(z, "alertas", "zona", "Alertas", "Zona", horizontal=True, alto=200),
                        width="stretch")
    with c5, st.container(key="card_est_pers"):
        ui.md(st, ui.titulo_card("Personal identificado", ui.nota("veces reconocido")))
        if ident.empty:
            ui.md(st, ui.sin_senal("SIN IDENTIFICACIONES", "Registre personal autorizado.", "", chico=True))
        else:
            p = ident["persona"].map(bonito).value_counts().head(8).reset_index()
            p.columns = ["persona", "veces"]
            st.altair_chart(barras(p, "veces", "persona", "Veces", "Persona", horizontal=True,
                                   color=ui.COLOR["bien"], alto=200), width="stretch")

    with st.container(key="card_est_ses"):
        ui.md(st, ui.titulo_card("Sesiones de vigilancia", ui.nota(f"{len(ses)} registradas")))
        tabla = ses.sort_values("inicio", ascending=False).assign(
            inicio=lambda d: d["inicio"].dt.strftime("%d/%m/%Y %H:%M"))[
            ["inicio", "camara", "duracion_s", "personas", "no_autorizadas", "alertas", "fps"]]
        st.dataframe(tabla.rename(columns={"inicio": "Inicio", "camara": "Cámara", "duracion_s": "Duración (s)",
                                           "personas": "Personas", "no_autorizadas": "No autorizadas",
                                           "alertas": "Alertas", "fps": "FPS proceso"}),
                     hide_index=True, width="stretch", height=240)


# ================================================================ métricas
def tab_metricas():
    ui.md(st, ui.seccion("Métricas del sistema", "Rendimiento del procesamiento y precisión de la biometría facial"))
    ses = cargar_sesiones()
    ui.md(st, ui.kpis([
        {"lbl": "FPS promedio (sesiones)", "val": f"{ses['fps'].mean():.1f}" if not ses.empty else "—",
         "sub": ("neutro", "velocidad real de análisis")},
        {"lbl": "Frames analizados", "val": f"{int(ses['frames'].sum()):,}".replace(",", " ") if not ses.empty else 0},
        {"lbl": "Tiempo analizado", "val": f"{ses['duracion_s'].sum() / 60:.1f} min" if not ses.empty else "—"},
        {"lbl": "Sesiones", "val": len(ses)},
    ]))

    c1, c2 = st.columns(2, gap="small")
    with c1, st.container(key="card_met_vel"):
        ui.md(st, ui.titulo_card("Velocidad por etapa", ui.nota("prueba en este equipo")))
        if st.button("Medir velocidad", icon=":material/timer:", key="b_vel"):
            with st.spinner("Midiendo (20 repeticiones por etapa)..."):
                st.session_state["vel"] = medir_velocidad(CFG_BASE)
        v = st.session_state.get("vel")
        if v:
            filas_v = [("Detección + tracking (YOLOv8n)", f"{v['deteccion_ms']:.1f} ms")]
            if "rostro_det_ms" in v:
                filas_v.append(("Detección de rostro (YuNet)", f"{v['rostro_det_ms']:.1f} ms"))
            if "rostro_emb_ms" in v:
                filas_v.append(("Embedding facial (SFace)", f"{v['rostro_emb_ms']:.1f} ms"))
            filas_v += [("Resolución de prueba", v["resolucion"]), ("FPS estimado del pipeline", f"{v['fps_estimado']:.1f}")]
            ui.md(st, ui.filas(filas_v))
        else:
            ui.md(st, ui.sin_senal("SIN MEDICIÓN", "Pulse <b>Medir velocidad</b> para cronometrar cada etapa.", "",
                                   chico=True))
    with c2, st.container(key="card_met_bio"):
        ui.md(st, ui.titulo_card("Precisión del reconocimiento facial", ui.nota("validación dejando uno fuera")))
        if st.button("Evaluar biometría", icon=":material/fact_check:", key="b_bio"):
            with st.spinner("Comparando todas las fotos registradas..."):
                st.session_state["bio"] = evaluar_biometria(CFG_BASE["rostros"], cargar_trabajadores())
        r = st.session_state.get("bio")
        if r and r[1]:
            st.warning(r[1])
        elif r:
            m = r[0]
            ui.md(st, ui.filas([
                ("Exactitud de identificación", f"{m['exactitud'] * 100:.1f} %"),
                ("Falso rechazo (FRR)", f"{m['frr'] * 100:.1f} %"),
                ("Falsa aceptación (FAR)", f"{m['far'] * 100:.1f} %"),
                ("Confusión entre personas", f"{m['confusion'] * 100:.1f} %"),
                ("Muestras / personas", f"{m['muestras']} / {m['personas']}"),
                ("Tiempo por rostro", f"{m['t_rostro_ms']:.1f} ms"),
            ]))
        else:
            ui.md(st, ui.sin_senal("SIN EVALUAR", "Necesita 2 o más personas con 2 o más fotos cada una.", "",
                                   chico=True))

    r = st.session_state.get("bio")
    if r and r[0]:
        m = r[0]
        with st.container(key="card_met_dist"):
            ui.md(st, ui.titulo_card("Distribución de similitud", ui.nota(f"umbral = {m['umbral']}")))
            d = pd.DataFrame({"similitud": m["genuinas"] + m["impostoras"],
                              "comparación": ["Misma persona"] * len(m["genuinas"]) +
                                             ["Persona distinta"] * len(m["impostoras"])})
            base = alt.Chart(d).mark_bar(opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("similitud:Q", bin=alt.Bin(step=0.05), title="Similitud coseno"),
                y=alt.Y("count():Q", title="Comparaciones", stack=None),
                color=alt.Color("comparación:N", title=None,
                                scale=alt.Scale(domain=["Misma persona", "Persona distinta"],
                                                range=["#338ced", "#e76624"])),
                tooltip=[alt.Tooltip("comparación:N", title="Tipo"), alt.Tooltip("count():Q", title="Comparaciones")])
            regla = alt.Chart(pd.DataFrame({"u": [m["umbral"]]})).mark_rule(color="#DCE3EC", strokeDash=[4, 3]).encode(x="u:Q")
            st.altair_chart(_tema(base + regla, 230), width="stretch")
            st.caption("Las barras azules (misma persona) deben quedar a la derecha del umbral y las naranjas "
                       "(persona distinta) a la izquierda. Cuanto menos se mezclen, más confiable es el sistema.")


# ================================================================ configuración
def guardar_config(cfg):
    destino = ruta("config.yaml")
    shutil.copy(destino, ruta("config.yaml.bak"))           # respaldo de la versión anterior
    with open(destino, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def tab_configuracion():
    ui.md(st, ui.seccion("Configuración del sistema",
                         "Zonas, reglas de alerta y biometría. Se guarda en config.yaml (con respaldo config.yaml.bak)"))
    if "msg_conf" in st.session_state:
        st.success(st.session_state.pop("msg_conf"))
    cfg = copy.deepcopy(CFG_BASE)
    z = cfg["zonas"]
    marcador_de = {v: int(k) for k, v in z.get("marcadores", {}).items()}
    zonas_df = pd.DataFrame([{"Zona": n, "Marcador ArUco": marcador_de.get(n), "Restringida": bool(r.get("restringida"))}
                             for n, r in z["reglas"].items()])

    with st.form("form_config", border=False):
        c1, c2 = st.columns([3, 2], gap="small")
        with c1, st.container(key="card_conf_zonas"):
            ui.md(st, ui.titulo_card("Zonas de la planta", ui.nota("ID del marcador ArUco que identifica cada zona")))
            editado = st.data_editor(zonas_df, num_rows="dynamic", hide_index=True, width="stretch", key="ed_zonas",
                                     column_config={
                                         "Zona": st.column_config.TextColumn(required=True, help="Sin espacios (use _)"),
                                         "Marcador ArUco": st.column_config.NumberColumn(min_value=0, max_value=49, step=1),
                                         "Restringida": st.column_config.CheckboxColumn()})
            st.caption("Agregue una fila para crear una zona. Imprima su marcador con  python generar_marcadores.py")
        with c2, st.container(key="card_conf_alertas"):
            ui.md(st, ui.titulo_card("Reglas de alerta"))
            ev = cfg["eventos"]
            ev["max_s_sin_identificar"] = st.number_input(
                "Segundos para identificar en zona restringida", 1.0, 60.0, float(ev["max_s_sin_identificar"]), 0.5)
            ev["max_s_permanencia"] = st.number_input(
                "Permanencia máxima de un no autorizado (s)", 5.0, 600.0, float(ev["max_s_permanencia"]), 5.0)
            ev["enfriamiento_s"] = st.number_input(
                "Tiempo mínimo entre alertas repetidas (s)", 1.0, 300.0, float(ev["enfriamiento_s"]), 1.0)
            ev["guardar_capturas"] = st.toggle("Guardar fotos de evidencia", bool(ev.get("guardar_capturas", True)))

        c3, c4 = st.columns(2, gap="small")
        with c3, st.container(key="card_conf_bio"):
            ui.md(st, ui.titulo_card("Biometría facial"))
            ro = cfg["rostros"]
            ro["umbral_coseno"] = st.slider("Umbral de similitud", 0.20, 0.70, float(ro["umbral_coseno"]), 0.01,
                                            help="Más alto = más estricto (menos falsas aceptaciones, más rechazos)")
            ro["votos_confirmar"] = st.number_input("Coincidencias para confirmar identidad", 1, 15,
                                                    int(ro["votos_confirmar"]))
            ro["votos_desconocido"] = st.number_input("Fallos para declarar desconocido", 1, 30,
                                                      int(ro["votos_desconocido"]))
        with c4, st.container(key="card_conf_det"):
            ui.md(st, ui.titulo_card("Detección y privacidad"))
            de = cfg["deteccion"]
            de["confianza"] = st.slider("Confianza mínima de detección", 0.20, 0.80, float(de["confianza"]), 0.05)
            de["largo_trazado"] = st.slider("Largo del trazado (puntos)", 20, 300, int(de.get("largo_trazado", 150)), 10)
            inv = {v: k for k, v in PRIVACIDAD.items()}
            pol = st.selectbox("Privacidad por defecto", list(PRIVACIDAD),
                               index=list(PRIVACIDAD).index(inv.get(cfg["privacidad"]["politica"], list(PRIVACIDAD)[0])))
            cfg["privacidad"]["politica"] = PRIVACIDAD[pol]
        guardar = st.form_submit_button("Guardar configuración", type="primary", icon=":material/save:")

    if guardar:
        filas_z = editado.dropna(subset=["Zona"])
        nombres = [str(n).strip().replace(" ", "_") for n in filas_z["Zona"]]
        ids = [int(m) for m in filas_z["Marcador ArUco"].dropna()]
        if not nombres or len(set(nombres)) != len(nombres):
            st.error("Debe haber al menos una zona y los nombres no pueden repetirse.")
            return
        if len(set(ids)) != len(ids):
            st.error("Dos zonas no pueden usar el mismo marcador ArUco.")
            return
        z["reglas"] = {n: {"restringida": bool(r)} for n, r in zip(nombres, filas_z["Restringida"])}
        z["marcadores"] = {int(m): n for n, m in zip(nombres, filas_z["Marcador ArUco"]) if pd.notna(m)}
        z["rectangulos_mapa"] = {n: c for n, c in z.get("rectangulos_mapa", {}).items() if n in nombres}
        if z.get("zona_por_defecto") not in nombres:
            z["zona_por_defecto"] = nombres[0]
        guardar_config(cfg)
        st.session_state["msg_conf"] = "Configuración guardada. Se aplica a las próximas sesiones de vigilancia."
        st.rerun()


# ================================================================ página
# Izquierda: la cámara (o el contenido de la sección). Derecha: marca, navegación y todo lo demás.
SECCIONES = {
    "Monitoreo": (":material/videocam:", None),
    "Personal": (":material/badge:", tab_personal),
    "Incidentes": (":material/policy:", tab_incidentes),
    "Estadísticas": (":material/monitoring:", tab_estadisticas),
    "Métricas": (":material/speed:", tab_metricas),
    "Configuración": (":material/settings:", tab_configuracion),
    "Ayuda": (":material/help:", tab_ayuda),
}
col_main, col_der = st.columns([3.3, 1], gap="large")
with col_der:
    panel = st.container(key="panel_der")
with panel:
    components.html(ui.marca_panel(estado_modulos()), height=104)
    seccion = st.radio("Sección", list(SECCIONES), horizontal=True, key="nav", label_visibility="collapsed",
                       format_func=lambda n: f"{SECCIONES[n][0]} {n}")
if seccion == "Monitoreo":
    tab_monitoreo(col_main, panel)
else:
    with col_main:
        SECCIONES[seccion][1]()
