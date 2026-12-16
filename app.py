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
from src.sistema import SistemaVigilancia
from src.utils import cargar_yaml, ruta
from src.visual import _mapa

st.set_page_config(page_title=f"{ui.PRODUCTO} · Centro de Monitoreo", page_icon=str(ruta("assets/icono.png")),
                   layout="wide", initial_sidebar_state="expanded")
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
ALARMA = INTRUSION + ["SIN_IDENTIFICAR"]          # eventos que activan la sirena
ICONO_EVENTO = {"PERSONA_NO_AUTORIZADA": "🚨", "ACCESO_INDEBIDO": "⛔", "SIN_IDENTIFICAR": "⚠️",
                "MERODEO": "⏱️", "IDENTIFICADO": "✅"}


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


# ================================================================ consola lateral
def barra_lateral():
    sb = st.sidebar
    ui.md(sb, ui.marca_sidebar())

    ui.md(sb, ui.etiqueta("Fuente de video"))
    fuente = sb.radio("Fuente", ["Archivo de video", "Cámara web"], label_visibility="collapsed")

    ui.md(sb, ui.etiqueta("Tipo de cámara"))
    tipo = sb.radio("Tipo", ["Cámara fija", "Cámara de patrullaje"], label_visibility="collapsed",
                    captions=["Vigila una zona (CCTV o video)", "Recorrido con marcadores ArUco y odometría visual"])
    cfg = copy.deepcopy(CFG_BASE)
    movil = tipo == "Cámara de patrullaje"
    zona = None
    if not movil:
        ui.md(sb, ui.etiqueta("Zona vigilada"))
        zona = sb.selectbox("Zona", ZONAS, format_func=bonito, label_visibility="collapsed")
        regla = cfg["zonas"]["reglas"][zona]
        restringida = sb.toggle("Zona restringida", bool(regla.get("restringida")),
                                help="Solo puede entrar el personal con permiso para esta zona")
        cfg["zonas"].update(modo="fija", zona_por_defecto=zona)
        cfg["zonas"]["reglas"][zona] = {"restringida": restringida}
        cfg["odometria"]["habilitado"] = False

    ui.md(sb, ui.etiqueta("Parámetros"))
    with sb.expander("Opciones avanzadas", icon=":material/tune:"):
        cfg["rostros"]["habilitado"] = st.toggle("Reconocimiento facial", True)
        cfg["privacidad"]["politica"] = PRIVACIDAD[st.selectbox("Privacidad", list(PRIVACIDAD))]
        cfg["eventos"]["max_s_permanencia"] = st.slider(
            "Permanencia máxima de un no autorizado (s)", 5, 120, int(cfg["eventos"]["max_s_permanencia"]), 5,
            help="Después de este tiempo se genera una alerta de merodeo")
        cfg["deteccion"]["confianza"] = st.slider("Confianza mínima de detección", 0.20, 0.80,
                                                  float(cfg["deteccion"]["confianza"]), 0.05)
        ancho = st.select_slider("Resolución de análisis", [640, 800, 960, 1280], value=960,
                                 format_func=lambda v: f"{v} px")
        saltar = st.slider("Analizar 1 de cada N frames", 1, 4, 1, help="Valores mayores = más rápido")
        st.toggle("Alarma sonora en intrusiones", True, key="alarma")
    return cfg, fuente, ancho, saltar, movil, zona


# ================================================================ monitoreo en vivo
def kpis_monitor(r=None, n_alertas=0):
    if r is None:
        return [{"lbl": t, "val": "—"} for t in
                ("Zona", "Personas en escena", "Personal autorizado", "No autorizadas", "Alertas")]
    return [
        {"lbl": "Zona", "val": bonito(r["zona"]), "txt": True,
         "sub": ("aviso", "Acceso restringido") if r["restringida"] else ("bien", "Acceso general")},
        {"lbl": "Personas en escena", "val": r["personas"],
         "sub": ("neutro", f"{r['verificando']} en verificación") if r["verificando"] else None},
        {"lbl": "Personal autorizado", "val": r["autorizadas"]},
        {"lbl": "No autorizadas", "val": r["no_autorizadas"],
         "sub": ("critico", "Intrusión detectada") if r["no_autorizadas"] else ("bien", "Sin intrusos")},
        {"lbl": "Alertas", "val": n_alertas,
         "sub": ("serio", "Revisar bitácora") if n_alertas else ("bien", "Sin incidencias")},
    ]


def banner_monitor(r):
    if r["no_autorizadas"]:
        n = r["no_autorizadas"]
        return ui.banner("critico", "Intrusión detectada",
                         f"{n} persona{'s' if n > 1 else ''} no autorizada{'s' if n > 1 else ''} en {bonito(r['zona'])}")
    if r.get("sin_identificar"):
        n = r["sin_identificar"]
        return ui.banner("serio", "Verificación pendiente",
                         f"{n} persona{'s' if n > 1 else ''} sin identificar en zona restringida {bonito(r['zona'])}")
    return ui.banner("bien", "Zona segura", f"Sin personas no autorizadas en {bonito(r['zona'])}")


def ejecutar(cfg, origen, ancho, saltar, ph, camara):
    es_camara = not isinstance(origen, str)
    cap = cv2.VideoCapture(origen)
    if not cap.isOpened():
        st.error("No se pudo abrir la fuente de video.")
        return
    total = 0 if es_camara else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        st.error("La fuente no entrega imágenes.")
        cap.release()
        return
    esc = min(1.0, ancho / frame.shape[1])
    redim = (lambda f: cv2.resize(f, None, fx=esc, fy=esc)) if esc < 1.0 else (lambda f: f)
    frame = redim(frame)

    with st.spinner("Iniciando sistema de vigilancia..."):
        sis = SistemaVigilancia(cfg, cargar_trabajadores(), frame.shape[1], frame.shape[0],
                                fps / saltar, con_panel=False, camara=camara)
    leidos, vistos, ultima_alarma, n_alarma = 1, 0, 0.0, 0
    try:
        while ok:
            vista = sis.procesar(frame)
            # avisos emergentes y alarma para los eventos nuevos
            for e in sis.registro.eventos[vistos:]:
                persona = "Sin identificar" if e["persona"] in ("Pendiente", None) else bonito(e["persona"])
                st.toast(f"**{nombre_evento(e['tipo'])}** · ID {e['track_id']} · {persona} · {bonito(e['zona'])}",
                         icon=ICONO_EVENTO.get(e["tipo"], "ℹ️"))
                if (e["tipo"] in ALARMA and st.session_state.get("alarma", True)
                        and time.time() - ultima_alarma > 6):
                    ultima_alarma, n_alarma = time.time(), n_alarma + 1
                    # unos bytes de silencio distintos cada vez obligan al navegador a reproducir de nuevo
                    ph["audio"].audio(sonido_alarma() + b"\x00\x00" * n_alarma, format="audio/wav", autoplay=True)
            vistos = len(sis.registro.eventos)
            ph["imagen"].image(cv2.cvtColor(vista, cv2.COLOR_BGR2RGB))
            r = sis.ultimo_resumen_frame
            alertas = [e for e in sis.registro.eventos if e["tipo"] != "IDENTIFICADO"]
            ui.md(ph["kpi"], ui.kpis(kpis_monitor(r, len(alertas))))
            if sis.idx % 5 == 1:
                ui.md(ph["banner"], banner_monitor(r))
                estado = "vivo" if es_camara else f"{100 * leidos / max(1, total):.0f} %"
                ui.md(ph["cab"], ui.cabecera_camara(camara, r["zona"], estado, sis.fps))
                ui.md(ph["log"], ui.bitacora(sis.registro.eventos))
                if ph["mapa"] is not None and sis.idx % 10 == 1:
                    m = _mapa(sis.vo.trayectoria, alertas, sis.zonas.marcas_mapa, 360)
                    ph["mapa"].image(cv2.cvtColor(m, cv2.COLOR_BGR2RGB))
            if total:
                ph["barra"].progress(min(1.0, leidos / total))
            for _ in range(saltar - 1):
                cap.grab()
                leidos += 1
            ok, frame = cap.read()
            leidos += 1
            if ok:
                frame = redim(frame)
    finally:
        # También se ejecuta al pulsar "Detener": guarda video, bitácora, mapa y resumen
        cap.release()
        st.session_state["ultimo_resumen"] = sis.finalizar()
    ui.md(ph["cab"], ui.cabecera_camara(camara, sis.ultimo_resumen_frame.get("zona", "—"), "finalizado"))
    ui.md(ph["log"], ui.bitacora(sis.registro.eventos))
    ph["barra"].empty()
    st.toast("Vigilancia finalizada. El registro está en la pestaña Incidentes.", icon="✅")


def tab_monitoreo(cfg, fuente, ancho, saltar, movil, zona):
    c_src, c_btn = st.columns([3, 2], vertical_alignment="bottom", gap="medium")
    origen = None
    with c_src:
        if fuente == "Archivo de video":
            archivo = st.file_uploader("Grabación a analizar", type=["mp4", "avi", "mov", "mkv", "webm"])
            if archivo is not None:
                carpeta = ruta("data/videos/subidos")
                carpeta.mkdir(parents=True, exist_ok=True)
                destino = carpeta / archivo.name
                if not destino.exists() or destino.stat().st_size != archivo.size:
                    destino.write_bytes(archivo.getbuffer())
                origen = str(destino)
        else:
            origen = int(st.number_input("Cámara", 0, 5, 0, help="0 = cámara integrada del equipo"))
    with c_btn:
        b1, b2, _ = st.columns([1.4, 1, 0.4])
        iniciar = b1.button("Iniciar vigilancia", type="primary", icon=":material/play_arrow:",
                            disabled=origen is None)
        b2.button("Detener", icon=":material/stop:")   # cualquier clic interrumpe el bucle
    camara = "CAM-WEB" if fuente == "Cámara web" else ("CAM-PATRULLA" if movil else "CAM-01")

    ph = {"banner": st.empty(), "kpi": st.empty()}
    with st.container(key="oculto_audio"):
        ph["audio"] = st.empty()
    col_v, col_l = st.columns([7, 3], gap="small")
    with col_v:
        with st.container(key="card_cam"):
            ph["cab"] = st.empty()
            ph["imagen"] = st.empty()
            ph["barra"] = st.empty()
    with col_l:
        with st.container(key="card_log"):
            ui.md(st, ui.titulo_card("Bitácora", ui.nota("en vivo")))
            ph["log"] = st.empty()
        ph["mapa"] = None
        if movil:
            with st.container(key="card_mapa"):
                ui.md(st, ui.titulo_card("Recorrido de patrullaje", ui.nota("odometría visual")))
                ph["mapa"] = st.empty()

    if iniciar:
        ejecutar(cfg, origen, ancho, saltar, ph, camara)
        return
    ui.md(ph["banner"], ui.banner("neutro", "Sistema en espera",
                                  "Seleccione una fuente de video y pulse Iniciar vigilancia"))
    ui.md(ph["kpi"], ui.kpis(kpis_monitor()))
    ui.md(ph["cab"], ui.cabecera_camara(camara, zona or "Patrullaje", "espera"))
    texto = ("Suba una grabación o seleccione la cámara web en la consola lateral."
             if origen is None else "Fuente lista. Pulse <b>Iniciar vigilancia</b> para comenzar.")
    ui.md(ph["imagen"], ui.sin_senal("SIN SEÑAL DE VIDEO", texto))
    ui.md(ph["log"], ui.bitacora([]))
    if ph["mapa"] is not None:
        ui.md(ph["mapa"], ui.sin_senal("SIN RECORRIDO", "Aparecerá al iniciar el patrullaje.", "", chico=True))


# ================================================================ personal autorizado
def guardar_fotos(nombre, archivos):
    carpeta = carpeta_trabajador(nombre)
    carpeta.mkdir(parents=True, exist_ok=True)
    for f in archivos or []:
        (carpeta / f.name).write_bytes(f.getbuffer())


@st.dialog("Registrar personal autorizado", width="large")
def dialogo_registro():
    c1, c2 = st.columns(2)
    nombre = c1.text_input("Nombre completo *", placeholder="Ej. Ana Pérez")
    codigo = c2.text_input("Código de empleado", placeholder="Ej. EMP-0142")
    cargo = c1.text_input("Cargo", placeholder="Ej. Soldadora")
    area = c2.text_input("Área", placeholder="Ej. Producción")
    zonas = st.multiselect("Zonas restringidas autorizadas", ZONAS_RESTRINGIDAS, format_func=bonito,
                           placeholder="Ninguna: solo áreas generales")
    fotos = st.file_uploader("Fotografías del rostro *", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                             key="fotos_registro", help="Entre 5 y 20 fotos nítidas, de frente y con ligeros giros de cabeza")
    with st.expander("Tomar una foto con la cámara", icon=":material/photo_camera:"):
        foto_cam = st.camera_input("Captura", label_visibility="collapsed")
    st.caption("Las fotografías se usan solo para generar la plantilla biométrica del control de acceso.")
    if st.button("Registrar personal", type="primary", icon=":material/how_to_reg:"):
        clave = nombre.strip().replace(" ", "_")
        if not clave:
            st.error("El nombre es obligatorio.")
            return
        if not fotos and foto_cam is None:
            st.error("Agregue al menos una fotografía del rostro.")
            return
        trab = cargar_trabajadores()
        guardar_fotos(clave, fotos)
        if foto_cam is not None:
            (carpeta_trabajador(clave) / f"cam_{time.strftime('%Y%m%d_%H%M%S')}.jpg").write_bytes(foto_cam.getvalue())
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
        return time.strftime("%d/%m/%Y · %H:%M:%S", time.strptime(p.name, "ejecucion_%Y%m%d_%H%M%S"))
    except ValueError:
        return p.name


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
                                   "Inicie una vigilancia en la pestaña Monitoreo para generar registros."))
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
        ("Configurar", "En la consola lateral elija la fuente, el tipo de cámara y si la zona es restringida."),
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
cfg, fuente, ancho, saltar, movil, zona = barra_lateral()
components.html(ui.barra_superior(estado_modulos()), height=70)
t_mon, t_per, t_inc, t_est, t_met, t_conf, t_ayuda = st.tabs([
    ":material/videocam: Monitoreo", ":material/badge: Personal autorizado", ":material/policy: Incidentes",
    ":material/monitoring: Estadísticas", ":material/speed: Métricas", ":material/settings: Configuración",
    ":material/help: Ayuda"])
# El monitoreo se dibuja al final porque el análisis es un bucle largo:
# así las demás pestañas ya están cargadas mientras corre el video.
with t_per:
    tab_personal()
with t_inc:
    tab_incidentes()
with t_est:
    tab_estadisticas()
with t_met:
    tab_metricas()
with t_conf:
    tab_configuracion()
with t_ayuda:
    tab_ayuda()
with t_mon:
    tab_monitoreo(cfg, fuente, ancho, saltar, movil, zona)
ui.md(st, ui.pie())
