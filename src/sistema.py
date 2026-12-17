"""Motor del sistema: integra todos los módulos y procesa frame a frame.

Lo usan tanto la interfaz gráfica (app.py) como la línea de comandos (main.py).
"""
import json
import subprocess
import time
from pathlib import Path

import cv2

from .deteccion import DetectorSeguidor
from .estado import EstadoPersona
from .eventos import RegistroEventos, es_no_autorizada, evaluar_reglas
from .odometria import OdometriaVisual
from .pose import EstimadorPose, config_pose, evaluar_postura
from .privacidad import aplicar_privacidad
from .rostros import DESCONOCIDO, ReconocedorFacial
from .utils import ruta
from .visual import (ANCHO_PANEL, componer_panel, dibujar_aruco, dibujar_hud, dibujar_objetos,
                     dibujar_personas, guardar_mapa_final)
from .zonas import GestorZonas


def convertir_h264(path):
    """Recodifica el video a H.264 para que se pueda reproducir en el navegador."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        import imageio_ffmpeg
        tmp = path.with_name(path.stem + "_h264.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "26",
                        "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(path)
        return True
    except Exception as e:      # sin ffmpeg, el video sigue siendo válido (mp4v)
        print(f"[Video] No se pudo convertir a H.264: {e}")
        return False


def _dentro(punto, caja):
    x, y = punto
    x1, y1, x2, y2 = caja
    return x1 <= x <= x2 and y1 <= y <= y2


class SistemaVigilancia:
    def __init__(self, cfg, trabajadores, ancho, alto, fps_video=30.0, carpeta_salida="outputs",
                 guardar_video=True, con_panel=True, camara="CAM-01"):
        self.cfg = cfg
        self.camara = camara
        self.trabajadores = trabajadores or {}
        self.fps_video = fps_video if 1 < fps_video <= 120 else 30.0
        self.con_panel = con_panel

        # Una carpeta por cámara y sesión. Si varias cámaras arrancan en el mismo segundo,
        # la siguiente usa el segundo siguiente para no mezclar sus registros.
        base, t = ruta(carpeta_salida), time.time()
        base.mkdir(parents=True, exist_ok=True)
        while True:
            self.salida = base / time.strftime("ejecucion_%Y%m%d_%H%M%S", time.localtime(t))
            try:
                self.salida.mkdir()
                break
            except FileExistsError:
                t += 1

        self.detector = DetectorSeguidor(cfg["deteccion"])
        self.rostros = ReconocedorFacial(cfg["rostros"])
        self.cfg_pose = config_pose(cfg)
        self.pose = EstimadorPose(cfg)
        self.vo = OdometriaVisual(cfg["odometria"], ancho, alto)
        self.zonas = GestorZonas(cfg["zonas"])
        self.registro = RegistroEventos(self.salida, cfg["eventos"])

        self.writer = None
        if guardar_video:
            w = ancho + (ANCHO_PANEL if con_panel else 0)
            self.writer = cv2.VideoWriter(str(self.salida / "video_anotado.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), self.fps_video, (w, alto))
        self.estados = {}
        self.idx = 0
        self.t0 = time.time()
        self.fps = 0.0
        self.identidades = set()
        self.personas_unicas = set()
        self.intrusos = set()          # IDs que fueron "no autorizados" en algún momento
        self.ultimo_resumen_frame = {}

    def procesar(self, frame):
        """Procesa un frame BGR y devuelve la vista anotada (BGR)."""
        t_ini = time.time()
        idx, cfg = self.idx, self.cfg
        t_video = idx / self.fps_video

        personas, objetos = self.detector.actualizar(frame)               # 1) detección + tracking
        nueva_pose = self.pose.habilitado and idx % max(1, int(self.cfg_pose["cada_n_frames"])) == 0
        poses = self.pose.estimar(frame, personas) if nueva_pose else {}  # 1b) pose de cada persona
        pos = self.vo.actualizar(frame, [t.box for t in personas + objetos])  # 2) odometría visual
        zona = self.zonas.actualizar(frame, pos)                          # 3) zona
        regla = self.zonas.regla(zona)

        for t in personas:
            est = self.estados.get(t.id)
            if est is None:
                est = self.estados[t.id] = EstadoPersona(t.id, idx, cfg["rostros"],
                                                         cfg["deteccion"].get("largo_trazado", 40))
            est.ultimo_frame = idx
            est.segundos = (idx - est.primer_frame) / self.fps_video
            est.trayectoria.append(((t.box[0] + t.box[2]) // 2, t.box[3]))   # punto de los pies
            self.personas_unicas.add(t.id)
            if nueva_pose:
                est.pose = poses.get(t.id)

            # 4) reconocimiento facial (solo hasta confirmar la identidad)
            if self.rostros.habilitado and est.necesita_identificar() and idx % cfg["rostros"]["cada_n_frames"] == 0:
                antes = est.identidad
                r = self.rostros.identificar_en_persona(frame, t.box)
                if r is not None:
                    est.agregar_voto(r[0], r[1], r[2], idx)
                    if est.identidad not in (None, DESCONOCIDO) and est.identidad != antes:
                        self.registro.registrar("IDENTIFICADO", est, zona, pos, t_video, idx,
                                                f"similitud={est.similitud:.2f}")

        # 5) objetos que lleva cada persona (centro del objeto dentro de su caja)
        for o in objetos:
            centro = ((o.box[0] + o.box[2]) // 2, (o.box[1] + o.box[3]) // 2)
            for t in personas:
                if _dentro(centro, t.box):
                    self.estados[t.id].objetos.add(o.nombre)
                    break

        # 6) reglas de acceso
        alertas_por_id, no_autorizadas = {}, set()
        for t in personas:
            alertas_por_id[t.id] = evaluar_reglas(self.estados[t.id], zona, regla, self.trabajadores,
                                                  cfg["eventos"])
            if self.pose.habilitado:                                       # 6b) alertas por postura
                alertas_por_id[t.id] += evaluar_postura(self.estados[t.id], self.estados[t.id].pose, t.box,
                                                        self.fps_video, self.cfg_pose)
            if es_no_autorizada(alertas_por_id[t.id]):
                no_autorizadas.add(t.id)
                self.intrusos.add(t.id)

        # 7) privacidad -> evidencias -> dibujo
        vis = frame.copy()
        # Quien comete una infracción no se anonimiza: su rostro es la evidencia
        aplicar_privacidad(vis, [t for t in personas if t.id not in no_autorizadas], self.estados,
                           cfg["privacidad"])
        for t in personas:
            for tipo, detalle in alertas_por_id[t.id]:
                self.registro.registrar(tipo, self.estados[t.id], zona, pos, t_video, idx, detalle, vis, t.box)
            if self.estados[t.id].identidad:
                self.identidades.add(self.estados[t.id].identidad)
        dibujar_aruco(vis, self.zonas.ultimas_esquinas)
        dibujar_objetos(vis, objetos)
        dibujar_personas(vis, personas, self.estados, alertas_por_id, no_autorizadas,
                         esqueleto=self.pose.habilitado and self.cfg_pose["dibujar_esqueleto"])
        dibujar_hud(vis, self.camara, zona)

        dt = max(1e-3, time.time() - t_ini)
        self.fps = 1.0 / dt if idx == 0 else 0.9 * self.fps + 0.1 / dt
        vista = componer_panel(vis, zona, regla, pos, self.vo, self.registro.eventos, self.zonas,
                               len(personas), self.fps) if self.con_panel else vis
        if self.writer is not None:
            self.writer.write(vista)

        olvidar = cfg["eventos"]["frames_olvidar_track"]
        for tid in [k for k, e in self.estados.items() if idx - e.ultimo_frame > olvidar]:
            del self.estados[tid]

        # métricas del frame actual (para la interfaz)
        ident = [self.estados[t.id].identidad for t in personas]
        self.ultimo_resumen_frame = {
            "zona": zona,
            "restringida": bool(regla.get("restringida")),
            "personas": len(personas),
            "autorizadas": sum(1 for t in personas
                               if self.estados[t.id].identidad not in (None, DESCONOCIDO) and t.id not in no_autorizadas),
            "no_autorizadas": len(no_autorizadas),
            "sin_identificar": sum(1 for t in personas
                                   if any(tp == "SIN_IDENTIFICAR" for tp, _ in alertas_por_id[t.id])),
            "verificando": sum(1 for i in ident if i is None),
            "objetos": len(objetos),
        }
        self.idx += 1
        return vista

    def resumen(self):
        conteo = {}
        for e in self.registro.eventos:
            conteo[e["tipo"]] = conteo.get(e["tipo"], 0) + 1
        return {
            "camara": self.camara,
            "frames": self.idx,
            "duracion_video_s": round(self.idx / self.fps_video, 1),
            "fps_promedio_proceso": round(self.idx / max(1e-3, time.time() - self.t0), 2),
            "personas_distintas": len(self.personas_unicas),
            "personas_no_autorizadas": len(self.intrusos),
            "keyframes_vo": self.vo.n_keyframes,
            "eventos_por_tipo": conteo,
            "identidades": sorted(str(n) for n in self.identidades),
        }

    def finalizar(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.registro.cerrar()
        guardar_mapa_final(self.salida / "mapa_trayectoria.png", self.vo.trayectoria,
                           self.registro.eventos, self.zonas.marcas_mapa)
        convertir_h264(self.salida / "video_anotado.mp4")
        res = self.resumen()
        with open(self.salida / "resumen.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        return res
