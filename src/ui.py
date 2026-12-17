"""Estilos y componentes visuales de la interfaz (HTML + CSS para Streamlit).

Estilo "centro de monitoreo de seguridad": fondo casi negro, paneles sobrios,
telemetría en tipografía monoespaciada y colores reservados para estados.
Un color de estado nunca va solo: siempre acompañado de un texto.
"""
import base64
import html

import cv2

import streamlit as st

PRODUCTO = "SENTINEL"
VERSION = "v1.0"

COLOR = {
    "fondo": "#080B10",
    "panel": "#0E131A",
    "panel_2": "#131A24",
    "borde": "#1E2733",
    "texto": "#DCE3EC",
    "texto_2": "#7F8B99",
    "acento": "#3B82F6",
    # estados (fijos)
    "bien": "#0AAC23",
    "aviso": "#FBB315",
    "serio": "#F18A59",
    "critico": "#DC3C3D",
    "neutro": "#5B6575",
}

# tipo de evento -> (estado, texto, nivel)
EVENTOS = {
    "PERSONA_NO_AUTORIZADA": ("critico", "Persona no autorizada", "CRÍTICO"),
    "ACCESO_INDEBIDO": ("critico", "Acceso indebido", "CRÍTICO"),
    "SIN_IDENTIFICAR": ("serio", "Rostro no visible", "ALTO"),
    "MERODEO": ("aviso", "Permanencia prolongada", "MEDIO"),
    "PERSONA_CAIDA": ("critico", "Persona caída", "CRÍTICO"),
    "MANOS_ARRIBA": ("critico", "Manos arriba / auxilio", "CRÍTICO"),
    "POSTURA_AGACHADA": ("serio", "Persona agachada", "ALTO"),
    "CORRIENDO": ("aviso", "Persona corriendo", "MEDIO"),
    "IDENTIFICADO": ("bien", "Personal identificado", "INFO"),
}

ESCUDO = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#DCE3EC" stroke-width="1.8" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l8 3v6c0 5-3.5 9.3-8 11-4.5-1.7-8-6-8-11V5l8-3z"/>'
          '<path d="M9 12l2 2 4-4"/></svg>')
ICONO_SIN_SENAL = ('<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#3A4552" stroke-width="1.5" '
                   'stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/>'
                   '<rect x="1" y="5" width="15" height="14" rx="2"/><line x1="1" y1="1" x2="23" y2="23"/></svg>')
ICONO_PERSONA = ('<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#3A4552" stroke-width="1.5" '
                 'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="4"/>'
                 '<path d="M4 21v-1a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v1"/></svg>')

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root { --mono: 'JetBrains Mono', 'Consolas', 'Courier New', monospace; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th, .stApp button p {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
.block-container, [data-testid="stMainBlockContainer"] { padding: 1.1rem 1.6rem 1rem; max-width: none; }

/* ---------- consola lateral ---------- */
section[data-testid="stSidebar"] { background: #06080C; border-right: 1px solid #1E2733; }
.sb-brand { display: flex; align-items: center; gap: 10px; padding: 0 0 16px; margin-bottom: 4px;
  border-bottom: 1px solid #1E2733; }
.sb-brand .t { font-weight: 600; font-size: 13px; letter-spacing: .08em; color: #DCE3EC; }
.sb-brand .s { font-size: 11.5px; color: #7F8B99; }
.sb-lbl { font-family: var(--mono); font-size: 10.5px; font-weight: 600; letter-spacing: .12em;
  text-transform: uppercase; color: #7F8B99; margin: 18px 0 6px; }

/* ---------- barra superior ---------- */
.top { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
  padding: 12px 16px; margin-bottom: 14px; background: #0E131A; border: 1px solid #1E2733; border-radius: 6px; }
.top-l { display: flex; align-items: center; gap: 12px; }
.escudo { width: 36px; height: 36px; border-radius: 6px; background: #131A24; border: 1px solid #2A3544;
  display: flex; align-items: center; justify-content: center; flex: none; }
.top-t { font-size: 14px; font-weight: 700; letter-spacing: .1em; color: #DCE3EC; text-transform: uppercase; }
.top-s { font-size: 12px; color: #7F8B99; margin-top: 1px; }
.mods { display: flex; gap: 18px; flex-wrap: wrap; align-items: center; }
.mod { display: inline-flex; align-items: center; gap: 7px; font-family: var(--mono); font-size: 11px;
  color: #AEB8C4; letter-spacing: .03em; white-space: nowrap; }
.dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex: none; }

/* ---------- pestañas ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid #1E2733; }
.stTabs [data-baseweb="tab"] { height: 40px; padding: 0 16px; background: transparent; color: #7F8B99; }
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 12px; letter-spacing: .08em; text-transform: uppercase; }
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p { color: #DCE3EC; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #3B82F6; height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 14px; }

/* ---------- paneles (st.container(key="card_...")) ---------- */
[class*="st-key-card_"] { background: #0E131A; border: 1px solid #1E2733; border-radius: 6px; padding: 14px 16px 16px; }
.card-t { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 2px;
  font-family: var(--mono); font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #AEB8C4; }
.card-s { font-family: var(--mono); font-size: 11px; color: #7F8B99; font-weight: 400; letter-spacing: .04em; text-transform: none; }

/* ---------- banner de estado ---------- */
.banner { display: flex; align-items: center; gap: 12px; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px;
  border: 1px solid; font-size: 13px; }
.banner .bt { font-family: var(--mono); font-weight: 600; letter-spacing: .1em; text-transform: uppercase; font-size: 12px; }
.banner .bx { color: #C9D1DD; }
.banner.critico { background: rgba(220,60,61,0.12); border-color: rgba(220,60,61,0.55); }
.banner.critico .bt { color: #FF8A8B; }
.banner.bien { background: rgba(10,172,35,0.08); border-color: rgba(10,172,35,0.35); }
.banner.bien .bt { color: #5FD475; }
.banner.serio { background: rgba(241,138,89,0.10); border-color: rgba(241,138,89,0.5); }
.banner.serio .bt { color: #F7A77F; }
.banner.neutro { background: #0E131A; border-color: #1E2733; }
.banner.neutro .bt { color: #AEB8C4; }
@keyframes parpadeo { 0%, 100% { opacity: 1; } 50% { opacity: .25; } }
.blink { animation: parpadeo 1.1s infinite; }

/* ---------- indicadores ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin: 0 0 12px; }
.kpi { background: #0E131A; border: 1px solid #1E2733; border-left: 3px solid #2A3544; border-radius: 6px; padding: 11px 14px; }
.kpi-l { font-family: var(--mono); font-size: 10.5px; color: #7F8B99; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; }
.kpi-v { font-family: var(--mono); font-size: 26px; font-weight: 600; color: #DCE3EC; margin-top: 6px; line-height: 1.1;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi-v.txt { font-family: 'Inter', sans-serif; font-size: 20px; }
.kpi-s { font-size: 11.5px; color: #AEB8C4; margin-top: 6px; display: flex; align-items: center; gap: 7px; }

/* ---------- cámara ---------- */
.cam-h { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.cam-id { font-family: var(--mono); font-size: 12px; font-weight: 600; letter-spacing: .08em; color: #DCE3EC; }
.cam-id span { color: #7F8B99; font-weight: 400; }
.tag { display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; border-radius: 4px;
  font-family: var(--mono); font-size: 10.5px; font-weight: 600; letter-spacing: .1em; color: #C9D1DD;
  background: #131A24; border: 1px solid #2A3544; }
[class*="st-key-card_cam"] img { border-radius: 4px; }
.nosignal { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
  min-height: 62vh; border-radius: 4px; background-color: #05070A;
  background-image: repeating-linear-gradient(0deg, rgba(255,255,255,0.018) 0 1px, transparent 1px 3px); }
.nosignal .n1 { font-family: var(--mono); font-size: 13px; font-weight: 600; letter-spacing: .2em; color: #5B6575; margin-top: 12px; }
.nosignal .n2 { font-size: 12.5px; color: #5B6575; margin-top: 6px; max-width: 380px; line-height: 1.5; }
.nosignal.sm { min-height: 150px; }

/* ---------- monitoreo: cámara grande + panel derecho ---------- */
[class*="st-key-panel_der"] { border-left: 1px solid #1A222D; padding-left: 22px; min-height: calc(100vh - 2.2rem); }
[class*="st-key-panel_der"] iframe { display: block; }
/* navegación compacta (radio horizontal como enlaces) */
[class*="st-key-nav"] [role="radiogroup"] { gap: 4px 6px; flex-wrap: wrap; padding-bottom: 12px; border-bottom: 1px solid #1A222D; }
[class*="st-key-nav"] [data-testid="stRadioOption"] { margin: 0 !important; padding: 5px 10px; border-radius: 6px; cursor: pointer; }
[class*="st-key-nav"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) { display: none; }
[class*="st-key-nav"] [data-testid="stRadioOption"] p { font-size: 12.5px; color: #7F8B99; font-weight: 500; }
[class*="st-key-nav"] [data-testid="stRadioOption"]:hover p { color: #DCE3EC; }
[class*="st-key-nav"] [data-selected="true"] { background: #131A24; }
[class*="st-key-nav"] [data-selected="true"] p { color: #E6EBF2; font-weight: 600; }
.pag-t { font-size: 22px; font-weight: 700; color: #E6EBF2; margin: 2px 0 10px; letter-spacing: .01em; }
[class*="st-key-zona_cam"] .camv { max-height: calc(100vh - 3rem); }
[class*="st-key-zona_cam"] .camv img { max-height: calc(100vh - 3rem); object-fit: contain; }
[class*="st-key-zona_cam"] .camv:not(.vid) { aspect-ratio: auto; height: calc(100vh - 3rem); }
/* varias cámaras: una fila (2) o cuadrícula 2 x 2 (3-4) */
[class*="st-key-grid_cam"] [data-testid="stHorizontalBlock"] { gap: 10px; }
[class*="st-key-grid_cam"] [data-testid="stVerticalBlock"] { gap: 10px; }
[class*="st-key-grid_cam_cuad"] .camv { height: calc(50vh - 1.6rem); aspect-ratio: auto; }
[class*="st-key-grid_cam_cuad"] .camv img { width: 100%; height: 100%; object-fit: contain; }
[class*="st-key-grid_cam_fila"] .camv:not(.vid) { aspect-ratio: 4 / 3; }
[class*="st-key-grid_cam"] .camv .ov { font-size: 10px; padding: 4px 8px; }
[class*="st-key-grid_cam"] .camv .tl { top: 10px; left: 10px; } [class*="st-key-grid_cam"] .camv .bl { bottom: 10px; left: 10px; }
[class*="st-key-grid_cam"] .camv .br { bottom: 10px; right: 10px; }
[class*="st-key-panel_der"] [data-testid="stVerticalBlock"] { gap: .55rem; }
.rot { font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #5B6575;
  margin: 22px 0 4px; }
.rot:first-child { margin-top: 0; }
[class*="st-key-subida"] [data-testid="stFileUploaderDropzone"] { padding: 6px 12px; min-height: 0; background: transparent; }
.camv { position: relative; width: 100%; aspect-ratio: 16 / 9; border-radius: 10px; overflow: hidden; background: #05070A; }
.camv.vid { aspect-ratio: auto; }
.camv img { width: 100%; height: auto; display: block; }
.camv .ov { position: absolute; display: flex; align-items: center; gap: 8px; padding: 6px 10px; border-radius: 6px;
  font-family: var(--mono); font-size: 11px; font-weight: 600; letter-spacing: .08em; color: #E6EBF2;
  background: rgba(5,7,10,.62); backdrop-filter: blur(6px); }
.camv .tl { top: 14px; left: 14px; } .camv .bl { bottom: 14px; left: 14px; } .camv .br { bottom: 14px; right: 14px; }
.camv .vacio { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 10px; color: #5B6575; font-size: 13px; text-align: center; padding: 0 24px; }
.camv .vacio b { font-family: var(--mono); letter-spacing: .25em; font-size: 12px; color: #6B7686; }
.cif { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 18px; margin-bottom: 18px; }
.cif .v { font-family: var(--mono); font-size: 28px; font-weight: 600; line-height: 1.1; }
.cif .l { font-size: 12px; color: #7F8B99; margin-top: 2px; }

/* ---------- bitácora ---------- */
.log { display: flex; flex-direction: column; max-height: 42vh; overflow-y: auto; }
.log .row { display: grid; grid-template-columns: 58px 64px 1fr; gap: 8px; align-items: start; padding: 8px 2px;
  border-bottom: 1px solid #18202B; }
.log .row:last-child { border-bottom: none; }
.log .tm { font-family: var(--mono); font-size: 11px; color: #7F8B99; padding-top: 2px; }
.lvl { font-family: var(--mono); font-size: 9.5px; font-weight: 600; letter-spacing: .08em; padding: 2px 5px;
  border-radius: 3px; text-align: center; border: 1px solid; }
.log .tx { font-size: 12.5px; color: #DCE3EC; font-weight: 500; }
.log .mt { font-family: var(--mono); font-size: 10.5px; color: #7F8B99; margin-top: 2px; line-height: 1.45; }
.log-empty { font-family: var(--mono); font-size: 11.5px; color: #7F8B99; padding: 14px 2px; display: flex; align-items: center; gap: 8px; }

/* ---------- listas ---------- */
.cnt { display: flex; flex-direction: column; }
.cnt .r { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 9px 2px;
  border-bottom: 1px solid #18202B; font-size: 13px; color: #C9D1DD; }
.cnt .r:last-child { border-bottom: none; }
.cnt .l { display: flex; align-items: center; gap: 9px; }
.cnt .n { font-family: var(--mono); font-weight: 600; color: #DCE3EC; }

/* ---------- fichas de personal ---------- */
.per { display: flex; gap: 12px; align-items: flex-start; }
.per .foto { width: 72px; height: 72px; border-radius: 4px; object-fit: cover; flex: none; border: 1px solid #2A3544;
  background: #05070A; display: flex; align-items: center; justify-content: center; }
.per .nm { font-size: 14px; font-weight: 600; color: #DCE3EC; line-height: 1.25; }
.per .cg { font-size: 12px; color: #7F8B99; margin-top: 2px; }
.per .cod { font-family: var(--mono); font-size: 10.5px; color: #7F8B99; margin-top: 4px; letter-spacing: .05em; }
.per-b { margin-top: 10px; display: flex; flex-direction: column; gap: 7px; }
.per-r { display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; color: #7F8B99; }
.per-r b { font-weight: 500; color: #C9D1DD; display: inline-flex; align-items: center; gap: 6px; }
.chips { display: flex; gap: 5px; flex-wrap: wrap; }
.chip { font-family: var(--mono); font-size: 10px; letter-spacing: .04em; padding: 2px 7px; border-radius: 3px;
  color: #C9D1DD; background: #131A24; border: 1px solid #2A3544; }
.chip.off { color: #7F8B99; border-style: dashed; }

/* ---------- secciones y pasos ---------- */
.sec { margin: 2px 0 12px; }
.sec-t { font-size: 16px; font-weight: 600; color: #DCE3EC; }
.sec-s { font-size: 12.5px; color: #7F8B99; margin-top: 2px; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 14px; }
.step { background: #0E131A; border: 1px solid #1E2733; border-radius: 6px; padding: 14px; }
.step .n { font-family: var(--mono); font-size: 11px; font-weight: 600; color: #3B82F6; letter-spacing: .1em; }
.step .t { font-weight: 600; color: #DCE3EC; margin-top: 6px; font-size: 13.5px; }
.step .d { color: #7F8B99; font-size: 12.5px; margin-top: 4px; line-height: 1.5; }
.foot { text-align: center; font-family: var(--mono); color: #3A4552; font-size: 10.5px; letter-spacing: .08em; margin-top: 30px; }

/* ---------- widgets ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button, [data-testid="stPopover"] button {
  border-radius: 5px; font-weight: 600; border: 1px solid #2A3544; background: #131A24; transition: all .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #3B82F6; }
button[kind="primary"], button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: #3B82F6 !important; color: #FFFFFF !important; border: none !important; }
button[kind="primary"] p, [data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primaryFormSubmit"] p { color: #FFFFFF !important; }
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover { background: #2F6FDB !important; }
[data-testid="stFileUploaderDropzone"] { background: #0B0F15; border: 1px dashed #2A3544; border-radius: 6px; }
[data-testid="stExpander"] details { background: #0E131A; border: 1px solid #1E2733 !important; border-radius: 6px; }
[data-testid="stForm"] { border: none; padding: 0; }
[data-testid="stDataFrame"] { border-radius: 4px; overflow: hidden; }

/* ---------- producto ---------- */
[data-testid="stToolbar"], [data-testid="stMainMenu"], [data-testid="stStatusWidget"] { display: none !important; }
[class*="st-key-oculto"] { display: none !important; }
iframe[title="st.iframe"], [data-testid="stIFrame"] { border: none; }
.top-ver { font-family: var(--mono); font-size: 10px; color: #3B82F6; border: 1px solid #3B82F655; border-radius: 3px;
  padding: 1px 5px; margin-left: 8px; letter-spacing: .06em; vertical-align: 2px; }

/* uploader en español */
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small { font-size: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] div::after {
  content: "Arrastre aquí la grabación o pulse Examinar"; font-size: 13px; color: #C9D1DD; display: block; }
[data-testid="stFileUploaderDropzoneInstructions"] div::before {
  content: "MP4 · AVI · MOV · MKV · WEBM — máx. 1 GB"; font-size: 11.5px; color: #7F8B99; display: block;
  order: 2; font-family: var(--mono); }
[data-testid="stFileUploaderDropzoneInstructions"] div { display: flex; flex-direction: column; gap: 2px; }
[class*="st-key-fotos"] [data-testid="stFileUploaderDropzoneInstructions"] div::after { content: "Arrastre aquí las fotos o pulse Examinar"; }
[class*="st-key-fotos"] [data-testid="stFileUploaderDropzoneInstructions"] div::before { content: "JPG · PNG — 5 a 20 fotos del rostro"; }
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {
  content: "Examinar"; font-size: 14px; font-weight: 600; }

/* diagrama de arquitectura */
.arq { display: flex; align-items: stretch; gap: 0; flex-wrap: wrap; margin: 6px 0 4px; }
.arq .b { flex: 1 1 120px; background: #131A24; border: 1px solid #2A3544; border-radius: 6px; padding: 10px 10px 11px; min-width: 120px; }
.arq .b .n { font-family: var(--mono); font-size: 9.5px; color: #3B82F6; letter-spacing: .1em; font-weight: 600; }
.arq .b .t { font-size: 12.5px; font-weight: 600; color: #DCE3EC; margin-top: 4px; }
.arq .b .d { font-size: 11px; color: #7F8B99; margin-top: 3px; line-height: 1.4; }
.arq .f { display: flex; align-items: center; padding: 0 6px; color: #3A4552; font-size: 18px; }
.arq .b.salida { border-color: #DC3C3D66; }
"""


def _e(s):
    return html.escape(str(s))


def _dot(estado, extra=""):
    return f'<span class="dot {extra}" style="background:{COLOR[estado]}"></span>'


def md(destino, contenido):
    """Escribe HTML en st, en la barra lateral o en un placeholder."""
    destino.markdown(contenido, unsafe_allow_html=True)


def aplicar_estilos():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def barra_superior(modulos):
    """Barra superior como documento HTML independiente (con reloj en vivo en JavaScript)."""
    mods = "".join(f'<span class="mod">{_dot(e)}{_e(t)}</span>' for e, t in modulos)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html,body{{margin:0;background:transparent;font-family:Inter,'Segoe UI',sans-serif;overflow:hidden}}
.top{{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:6px 2px;background:transparent;
 border:none;box-sizing:border-box;height:52px}}
.l{{display:flex;align-items:center;gap:12px;min-width:0;flex:1 1 auto}}
.esc{{width:32px;height:32px;border-radius:8px;background:#131A24;border:1px solid #1E2733;display:flex;align-items:center;justify-content:center;flex:none}}
.t{{font-size:14px;font-weight:700;letter-spacing:.14em;color:#DCE3EC;white-space:nowrap}}
.v{{font-family:'JetBrains Mono',Consolas,monospace;font-size:10px;color:#3B82F6;border:1px solid #3B82F655;border-radius:3px;padding:1px 5px;margin-left:8px;letter-spacing:.06em;vertical-align:2px}}
.s{{font-size:12px;color:#7F8B99;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.l>div:last-child{{min-width:0}}
.r{{display:flex;align-items:center;gap:20px;flex:none}}
.mods{{display:flex;gap:16px;align-items:center}}
.mod{{display:inline-flex;align-items:center;gap:7px;font-family:'JetBrains Mono',Consolas,monospace;font-size:10.5px;color:#AEB8C4;white-space:nowrap}}
.dot{{width:7px;height:7px;border-radius:50%;display:inline-block}}
.reloj{{text-align:right;border-left:1px solid #1E2733;padding-left:18px}}
.hh{{font-family:'JetBrains Mono',Consolas,monospace;font-size:16px;font-weight:600;color:#DCE3EC;letter-spacing:.04em}}
.ff{{font-family:'JetBrains Mono',Consolas,monospace;font-size:10px;color:#7F8B99;letter-spacing:.06em;text-transform:uppercase;white-space:nowrap}}
.on{{color:#5FD475}}
@media (max-width:1250px){{.mods{{display:none}}}}
.mods{{gap:12px}}.mod{{font-size:10px}}
</style></head><body><div class="top"><div class="l"><div class="esc">{ESCUDO}</div><div>
<div class="t">{PRODUCTO}<span class="v">{VERSION}</span></div>
<div class="s">Centro de monitoreo de seguridad · Detección de personas no autorizadas</div></div></div>
<div class="r"><div class="mods">{mods}</div><div class="reloj"><div class="hh" id="h">--:--:--</div>
<div class="ff"><span class="on">● SISTEMA ACTIVO</span> · <span id="f"></span></div></div></div></div>
<script>
function tick(){{const d=new Date();
document.getElementById('h').textContent=d.toLocaleTimeString('es-PE',{{hour12:false}});
document.getElementById('f').textContent=d.toLocaleDateString('es-PE',{{day:'2-digit',month:'2-digit',year:'numeric'}});}}
tick();setInterval(tick,1000);
</script></body></html>"""


def marca_panel(modulos):
    """Marca, reloj y estado de módulos para la cabecera del panel derecho (documento HTML con reloj en JS)."""
    mods = "".join(f'<span class="mod">{_dot(e)}{_e(t)}</span>' for e, t in modulos)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html,body{{margin:0;background:transparent;font-family:Inter,'Segoe UI',sans-serif;overflow:hidden;color:#DCE3EC}}
.a{{display:flex;justify-content:space-between;align-items:center;gap:10px}}
.l{{display:flex;align-items:center;gap:10px}}
.esc{{width:30px;height:30px;border-radius:8px;background:#131A24;border:1px solid #1E2733;display:flex;align-items:center;justify-content:center}}
.esc svg{{width:16px;height:16px}}
.t{{font-size:13px;font-weight:700;letter-spacing:.16em}}
.s{{font-size:11px;color:#7F8B99;margin-top:1px}}
.hh{{font-family:'JetBrains Mono',Consolas,monospace;font-size:20px;font-weight:600;letter-spacing:.03em;text-align:right}}
.ff{{font-family:'JetBrains Mono',Consolas,monospace;font-size:10px;color:#7F8B99;text-align:right;letter-spacing:.06em}}
.mods{{display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:14px}}
.mod{{display:inline-flex;align-items:center;gap:6px;font-family:'JetBrains Mono',Consolas,monospace;font-size:9.5px;color:#8C97A5;letter-spacing:.04em}}
.dot{{width:6px;height:6px;border-radius:50%;display:inline-block}}
</style></head><body><div class="a"><div class="l"><div class="esc">{ESCUDO}</div><div>
<div class="t">{PRODUCTO}</div><div class="s">Centro de monitoreo</div></div></div>
<div><div class="hh" id="h">--:--:--</div><div class="ff" id="f"></div></div></div>
<div class="mods">{mods}</div>
<script>
function tick(){{const d=new Date();
document.getElementById('h').textContent=d.toLocaleTimeString('es-PE',{{hour12:false}});
document.getElementById('f').textContent=d.toLocaleDateString('es-PE',{{day:'2-digit',month:'2-digit',year:'numeric'}});}}
tick();setInterval(tick,1000);
</script></body></html>"""


def titulo_pagina(texto):
    return f'<div class="pag-t">{_e(texto)}</div>'


def marca_sidebar():
    return (f'<div class="sb-brand"><div class="escudo">{ESCUDO}</div><div>'
            f'<div class="t">{PRODUCTO} · CONSOLA</div><div class="s">Configuración de vigilancia</div></div></div>')


def etiqueta(texto):
    return f'<div class="sb-lbl">{_e(texto)}</div>'


def seccion(titulo, subtitulo=""):
    sub = f'<div class="sec-s">{_e(subtitulo)}</div>' if subtitulo else ""
    return f'<div class="sec"><div class="sec-t">{_e(titulo)}</div>{sub}</div>'


def titulo_card(titulo, derecha=""):
    return f'<div class="card-t"><span>{_e(titulo)}</span>{derecha}</div>'


def nota(texto):
    return f'<span class="card-s">{_e(texto)}</span>'


def kpis(items):
    """items: [{"lbl": str, "val": str|int, "sub": (estado, texto) | None, "txt": bool}]"""
    out = []
    for k in items:
        sub, borde = "", "#2A3544"
        if k.get("sub"):
            est, txt = k["sub"]
            sub = f'<div class="kpi-s">{_dot(est)}{_e(txt)}</div>'
            if est in ("critico", "serio", "aviso"):
                borde = COLOR[est]
        cls = "kpi-v txt" if k.get("txt") else "kpi-v"
        out.append(f'<div class="kpi" style="border-left-color:{borde}"><div class="kpi-l">{_e(k["lbl"])}</div>'
                   f'<div class="{cls}">{_e(k["val"])}</div>{sub}</div>')
    return f'<div class="kpi-grid">{"".join(out)}</div>'


def banner(estado, titulo, texto=""):
    """estado: 'critico' | 'serio' | 'bien' | 'neutro'."""
    dot = _dot(estado, "blink" if estado == "critico" else "")
    return (f'<div class="banner {estado}">{dot}<span class="bt">{_e(titulo)}</span>'
            f'<span class="bx">{_e(texto)}</span></div>')


def rotulo(texto):
    """Título pequeño de sección (panel derecho del monitoreo)."""
    return f'<div class="rot">{_e(texto)}</div>'


def cifras(items):
    """items: [(etiqueta, valor, estado)] en una cuadrícula de 2 columnas, sin recuadros."""
    celdas = "".join(
        f'<div><div class="v" style="color:{COLOR[e] if e != "neutro" else COLOR["texto"]}">{_e(v)}</div>'
        f'<div class="l">{_e(l)}</div></div>' for l, v, e in items)
    return f'<div class="cif">{celdas}</div>'


def vista_camara(frame=None, info="", estado=None, vacio=""):
    """Video a todo el ancho con los datos superpuestos en las esquinas.

    frame: imagen BGR o None (sin señal). estado: (estado, texto) para la esquina inferior izquierda.
    """
    if frame is not None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        fondo = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}"/>'
        sup = ""          # el propio frame ya trae cámara, zona y hora en su franja superior
    else:
        fondo = f'<div class="vacio">{ICONO_SIN_SENAL}<b>SIN SEÑAL</b><span>{_e(vacio)}</span></div>'
        sup = f'<div class="ov tl">{_dot("neutro")}{_e(info)}</div>'
        info = "EN ESPERA"
    inf_izq = ""
    if estado:
        est, txt = estado
        inf_izq = (f'<div class="ov bl" style="color:{COLOR[est]}">'
                   f'{_dot(est, "blink" if est == "critico" else "")}{_e(txt)}</div>')
    inf_der = f'<div class="ov br">{_e(info)}</div>' if info else ""
    clase = "camv vid" if frame is not None else "camv"
    return f'<div class="{clase}">{fondo}{sup}{inf_izq}{inf_der}</div>'


def panel_estado(items):
    """Indicadores en lista vertical (columna derecha del monitoreo). Mismo formato que kpis()."""
    filas = []
    for k in items:
        sub = ""
        if k.get("sub"):
            est, txt = k["sub"]
            sub = f'<div class="s">{_dot(est)}{_e(txt)}</div>'
        cls = "v txt" if k.get("txt") else "v"
        filas.append(f'<div class="r"><div><div class="l">{_e(k["lbl"])}</div>{sub}</div>'
                     f'<div class="{cls}">{_e(k["val"])}</div></div>')
    return f'<div class="est">{"".join(filas)}</div>'


def cabecera_camara(camara, zona, estado, fps=None, alerta=None):
    """estado: 'espera' | 'vivo' | 'finalizado' | progreso (p. ej. '45 %')."""
    if estado == "espera":
        tag = f'<span class="tag">{_dot("neutro")}EN ESPERA</span>'
    elif estado == "vivo":
        tag = f'<span class="tag">{_dot("critico", "blink")}REC · EN VIVO</span>'
    elif estado == "finalizado":
        tag = f'<span class="tag">{_dot("bien")}FINALIZADO</span>'
    else:
        tag = f'<span class="tag">{_dot("critico", "blink")}REC · {_e(estado)}</span>'
    fps_tag = f'<span class="tag" style="margin-right:6px">{fps:.1f} FPS</span>' if fps else ""
    pill = ""
    if alerta:
        est, txt = alerta
        c = COLOR[est]
        pill = (f'<span class="pill" style="color:{c};border-color:{c}66;background:{c}18">'
                f'{_dot(est, "blink" if est == "critico" else "")}{_e(txt)}</span>')
    return (f'<div class="cam-h"><span class="cam-id">{_e(camara)} <span>/ {_e(str(zona).replace("_", " "))}'
            f'</span></span><span>{pill}{fps_tag}{tag}</span></div>')


def sin_senal(titulo, texto, icono=ICONO_SIN_SENAL, chico=False):
    return (f'<div class="nosignal{" sm" if chico else ""}">{icono}<div class="n1">{_e(titulo)}</div>'
            f'<div class="n2">{texto}</div></div>')


def _nivel(estado, nivel):
    c = COLOR[estado]
    return f'<span class="lvl" style="color:{c};border-color:{c}55;background:{c}14">{_e(nivel)}</span>'


def bitacora(eventos, n=25):
    if not eventos:
        return f'<div class="log-empty">{_dot("bien")}Sin eventos registrados</div>'
    filas = []
    for e in reversed(eventos[-n:]):
        est, txt, nivel = EVENTOS.get(e["tipo"], ("neutro", e["tipo"], "INFO"))
        persona = "Sin identificar" if e["persona"] in ("Pendiente", None, "") else str(e["persona"]).replace("_", " ")
        zona = str(e["zona"]).replace("_", " ")
        filas.append(
            f'<div class="row"><span class="tm">{_e(e.get("hora", ""))}</span>{_nivel(est, nivel)}'
            f'<div><div class="tx">{_e(txt)}</div>'
            f'<div class="mt">{_e(e["camara"]) + " · " if e.get("camara") else ""}ID-{int(e["track_id"]):03d} · {_e(persona)} · {_e(zona)} · t={float(e["t_video_s"]):.1f}s</div>'
            f'</div></div>')
    return f'<div class="log">{"".join(filas)}</div>'


def lista_conteo(conteo):
    """conteo: {tipo: cantidad}"""
    if not conteo:
        return f'<div class="log-empty">{_dot("bien")}Sin eventos registrados</div>'
    filas = []
    for tipo, n in sorted(conteo.items(), key=lambda x: -x[1]):
        est, txt, nivel = EVENTOS.get(tipo, ("neutro", tipo, "INFO"))
        filas.append(f'<div class="r"><span class="l">{_nivel(est, nivel)}{_e(txt)}</span><span class="n">{n}</span></div>')
    return f'<div class="cnt">{"".join(filas)}</div>'


def leyenda(items):
    """items: [(estado, nombre, significado)]"""
    filas = "".join(f'<div class="r"><span class="l">{_dot(e)}{_e(n)}</span><span>{_e(s)}</span></div>'
                    for e, n, s in items)
    return f'<div class="cnt">{filas}</div>'


def filas(items):
    """items: [(nombre, descripcion)]"""
    f = "".join(f'<div class="r"><span class="l n">{_e(n)}</span><span>{_e(d)}</span></div>' for n, d in items)
    return f'<div class="cnt">{f}</div>'


def ficha_personal(nombre, cargo, codigo, area, zonas, n_fotos, biometria, foto_b64=None):
    foto = (f'<img class="foto" src="data:image/jpeg;base64,{foto_b64}"/>' if foto_b64
            else f'<div class="foto">{ICONO_PERSONA}</div>')
    chips = "".join(f'<span class="chip">{_e(z.replace("_", " "))}</span>' for z in zonas) or \
        '<span class="chip off">Solo áreas generales</span>'
    bio = (f'<b>{_dot("bien")}Activa</b>' if biometria else
           (f'<b>{_dot("aviso")}Pendiente</b>' if n_fotos else f'<b>{_dot("critico")}Sin fotos</b>'))
    sub = " · ".join(x for x in (cargo, area) if x) or "Sin cargo asignado"
    cod = f'<div class="cod">{_e(codigo)}</div>' if codigo else ""
    return (f'<div class="per">{foto}<div><div class="nm">{_e(nombre.replace("_", " "))}</div>'
            f'<div class="cg">{_e(sub)}</div>{cod}</div></div>'
            f'<div class="per-b"><div class="per-r"><span>Biometría facial</span>{bio}</div>'
            f'<div class="per-r"><span>Fotografías</span><b>{n_fotos}</b></div>'
            f'<div class="chips">{chips}</div></div>')


def pasos(lista):
    """lista: [(titulo, descripcion)]"""
    tarjetas = "".join(f'<div class="step"><div class="n">PASO {i:02d}</div><div class="t">{_e(t)}</div>'
                       f'<div class="d">{_e(d)}</div></div>' for i, (t, d) in enumerate(lista, 1))
    return f'<div class="steps">{tarjetas}</div>'


def pie():
    return (f'<div class="foot">{PRODUCTO} {VERSION} · SISTEMA DE VIGILANCIA INTELIGENTE · DETECCIÓN · TRACKING · '
            f'RECONOCIMIENTO FACIAL · ODOMETRÍA VISUAL · PROYECTO DE VISIÓN POR COMPUTADORA 2026</div>')


def arquitectura():
    """Diagrama del flujo de procesamiento por cada frame."""
    etapas = [
        ("01", "Fuente", "Cámara fija, cámara web, video o patrullaje"),
        ("02", "Detección", "YOLOv8n: personas, mochilas, bolsos, celulares"),
        ("03", "Tracking", "ByteTrack: ID, trazado y tiempo en escena"),
        ("04", "Biometría", "YuNet + SFace: identidad por votación"),
        ("05", "Zona", "ArUco + odometría visual: dónde está la cámara"),
        ("06", "Reglas", "Permisos por zona, merodeo, rostro no visible"),
    ]
    cajas = []
    for i, (n, t, d) in enumerate(etapas):
        cajas.append(f'<div class="b"><div class="n">{n}</div><div class="t">{_e(t)}</div><div class="d">{_e(d)}</div></div>')
        cajas.append('<div class="f">→</div>')
    cajas.append('<div class="b salida"><div class="n">07</div><div class="t">Respuesta</div>'
                 '<div class="d">Alarma, bitácora, evidencias, informe PDF, privacidad</div></div>')
    return f'<div class="arq">{"".join(cajas)}</div>'
