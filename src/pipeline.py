"""Pipeline completo de um frame (ROI -> detector -> tracker -> Lucas-Kanade -> linha).

Detector: YOLO (deep learning, padrão) ou MOG2 (clássico, para comparar).
Tracker:  ByteTrack (Ultralytics, padrão; só com YOLO) ou Kalman + Hungarian (nosso).

Usado tanto pela linha de comando (main.py) quanto pela interface (interface.py),
para que os dois rodem exatamente o mesmo processamento.
"""
import csv
import time
from collections import defaultdict

import cv2
import numpy as np

from counter import LineCounter
from detector import PersonDetector, YoloDetector
from flow import FlowEstimator
from roi import ROI
from tracker import ByteTrackTracker, Tracker

LADO_TXT = {"esquerda": "<-ESQ", "direita": "DIR->", "em frente": "FRENTE"}
METHOD_TXT = {"mog2": "MOG2", "yolo": "YOLO", "kalman": "Kalman", "bytetrack": "ByteTrack"}


def build_detector_tracker(roi, cfg):
    """Cria detector e tracker conforme detector.type / tracker.type."""
    dtype = cfg["detector"].get("type", "yolo")
    ttype = cfg["tracker"].get("type", "bytetrack")
    if dtype not in ("mog2", "yolo"):
        raise ValueError("detector.type deve ser 'mog2' ou 'yolo'")
    if ttype not in ("kalman", "bytetrack"):
        raise ValueError("tracker.type deve ser 'kalman' ou 'bytetrack'")
    if ttype == "bytetrack" and dtype != "yolo":
        raise ValueError("tracker.type: bytetrack precisa de detector.type: yolo")
    if dtype == "yolo":
        detector = YoloDetector(roi, cfg["detector"], use_bytetrack=(ttype == "bytetrack"),
                                bytetrack_cfg=cfg["tracker"].get("bytetrack_cfg", "bytetrack.yaml"))
    else:
        detector = PersonDetector(roi, cfg["detector"])
    tracker = ByteTrackTracker(cfg["tracker"]) if ttype == "bytetrack" else Tracker(cfg["tracker"])
    return detector, tracker, dtype, ttype


class Pipeline:
    def __init__(self, cfg, frame_shape, fps):
        r = cfg["roi"]
        self.cfg = cfg
        self.fps = fps
        self.roi = ROI(r["x"], r["y"], r["w"], r["h"], r["scale"], frame_shape)
        self.detector, self.tracker, self.dtype, self.ttype = build_detector_tracker(self.roi, cfg)
        self.method_label = f"{METHOD_TXT[self.dtype]} + {METHOD_TXT[self.ttype]}"
        self.stages = ("1_roi_resize", f"2_detector_{self.dtype}", "3_tracker", "4_optical_flow", "5_counter")
        self.flow = FlowEstimator(self.roi, cfg["flow"])
        self.flow.box_fallback = (self.dtype == "yolo")
        self.counter = LineCounter(cfg["line"], min_flow=cfg["flow"]["min_flow"])
        self.warmup = cfg["video"]["warmup_frames"]

        self.timing = defaultdict(float)
        self.n_proc = 0
        self.start_idx = None        # 1º frame processado (o aquecimento conta a partir dele)
        self.tracks, self.dets = [], []
        self.in_warmup = True
        self.last_event_idx = -10**9

    def step(self, frame, frame_idx):
        """Processa um frame e devolve a lista de eventos novos."""
        if self.start_idx is None:
            self.start_idx = frame_idx
        t0 = time.perf_counter()
        small, gray = self.roi.prepare(frame)
        t1 = time.perf_counter()
        self.dets = self.detector.detect(small, frame)
        t2 = time.perf_counter()
        self.in_warmup = frame_idx - self.start_idx < self.warmup
        self.tracks = [] if self.in_warmup else self.tracker.update(self.dets)   # só os confirmados
        t3 = time.perf_counter()
        self.flow.update(gray, self.detector.fg_mask, self.tracks)
        t4 = time.perf_counter()
        events = []
        if not self.in_warmup:
            events = self.counter.update(self.tracker.tracks, frame_idx, self.fps,
                                         min_hits=self.tracker.min_hits)
        t5 = time.perf_counter()

        for k, a, b in zip(self.stages, (t0, t1, t2, t3, t4), (t1, t2, t3, t4, t5)):
            self.timing[k] += b - a
        self.n_proc += 1
        if events:
            self.last_event_idx = frame_idx
        self.frame_idx = frame_idx
        return events

    def finalize(self):
        """Fim do vídeo: decide o lado de quem ainda estava sendo medido."""
        return self.counter.finalize()

    @property
    def pipeline_fps(self):
        """FPS só do processamento (sem leitura do vídeo, desenho ou tela)."""
        busy = sum(self.timing.values())
        return self.n_proc / busy if busy > 0 else 0.0


# ---------------------------------------------------------------------------
# Desenho
# ---------------------------------------------------------------------------
def draw_line_guides(frame, p1, p2, in_is_neg_to_pos, color=(0, 0, 255), thickness=2):
    """Linha de contagem + setas ENTRADA (verde) e SAIDA (vermelha)."""
    p1 = tuple(int(v) for v in p1)
    p2 = tuple(int(v) for v in p2)
    cv2.line(frame, p1, p2, color, thickness)
    d = np.array(p2, float) - np.array(p1, float)
    norm = float(np.hypot(*d))
    if norm < 1:
        return
    n = np.array([-d[1], d[0]]) / norm                 # normal (lado "positivo")
    sign = 1 if in_is_neg_to_pos else -1
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    for s, txt, col in ((sign, "ENTRADA", (0, 200, 0)), (-sign, "SAIDA", (0, 0, 230))):
        tip = (int(mid[0] + s * n[0] * 45), int(mid[1] + s * n[1] * 45))
        cv2.arrowedLine(frame, mid, tip, col, 2, tipLength=0.35)
        cv2.putText(frame, txt, (tip[0] + 4, tip[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, col, 1, cv2.LINE_AA)


def draw_overlay(frame, pipe, fps_now, show_mask=False):
    roi, counter = pipe.roi, pipe.counter
    if show_mask and pipe.detector.fg_mask is not None:       # foreground do MOG2 em magenta
        m = cv2.resize(pipe.detector.fg_mask, (roi.w, roi.h), interpolation=cv2.INTER_NEAREST) > 0
        region = frame[roi.y:roi.y + roi.h, roi.x:roi.x + roi.w]
        region[m] = (0.45 * region[m] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    roi.draw(frame)
    flash = getattr(pipe, "frame_idx", 0) - pipe.last_event_idx < 6   # pisca ao contar
    draw_line_guides(frame, counter.p1, counter.p2, counter.in_is_neg_to_pos,
                     color=(0, 255, 255) if flash else (0, 0, 255), thickness=4 if flash else 2)

    for d in pipe.dets:                              # detecções cruas (cinza)
        x, y, w, h = [int(v) for v in d.bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (150, 150, 150), 1)

    for t in pipe.tracks:
        x, y, w, h = [int(v) for v in t.bbox]
        color = (0, 255, 0) if t.time_since_update == 0 else (0, 165, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"ID {t.id}" + (f" x{t.n_people}" if t.n_people > 1 else "")
        if t.id in counter.watch:                                   # medindo para onde vai
            label += " lado?"
        elif t.id in counter.last_event and counter.last_event[t.id].lateral:
            label += " " + LADO_TXT[counter.last_event[t.id].lateral]
        cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        ax, ay = counter.anchor_point(t)                            # ponto que precisa cruzar a linha
        cv2.circle(frame, (int(ax), int(ay)), 5, (0, 255, 255), -1)
        pts = np.array(t.history, np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], False, (255, 200, 0), 1)       # trajetória
        if t.flow is not None:                                      # seta do optical flow
            cx, cy = int(t.centroid[0]), int(t.centroid[1])
            cv2.arrowedLine(frame, (cx, cy),
                            (int(cx + t.flow[0] * 8), int(cy + t.flow[1] * 8)),
                            (255, 0, 255), 2, tipLength=0.4)

    # painel de métricas
    lc = counter.lateral_counts["entrada"]
    cv2.rectangle(frame, (0, 0), (250, 130), (0, 0, 0), -1)
    lines = [(f"ENTRADAS : {counter.n_in}", 0.55),
             (f"  <-ESQ {lc['esquerda']} | FRENTE {lc['em frente']} | DIR-> {lc['direita']}", 0.42),
             (f"SAIDAS   : {counter.n_out}", 0.55), (f"OCUPACAO : {counter.occupancy}", 0.55),
             ("aprendendo fundo..." if pipe.in_warmup else f"FPS      : {fps_now:.1f}", 0.55),
             (f"  {pipe.method_label}", 0.42)]
    for i, (txt, size) in enumerate(lines):
        cv2.putText(frame, txt, (8, 20 + 21 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    size, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Saídas
# ---------------------------------------------------------------------------
def save_events_csv(events, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "tempo_s", "track_id", "direcao", "pessoas",
                    "flow_confirma", "fonte", "flow_normal",
                    "lado", "angulo_lateral_graus", "deslocamento_lateral_px", "lado_fonte",
                    "n_vetores_lado"])
        for e in events:
            w.writerow([e.frame, f"{e.time_s:.2f}", e.track_id, e.direction, e.people,
                        e.flow_ok, e.source, "" if e.flow_vn is None else e.flow_vn,
                        e.lateral or "", "" if e.lateral_deg is None else e.lateral_deg,
                        "" if e.lateral_px is None else e.lateral_px,
                        e.lateral_source or "", "" if e.lateral_n is None else e.lateral_n])


def build_summary(pipe, src, frames_lidos, total_s, frame_size):
    c, roi = pipe.counter, pipe.roi
    stage_ms = {k: 1000 * v / max(1, pipe.n_proc) for k, v in sorted(pipe.timing.items())}
    return {
        "video": str(src), "frames_lidos": frames_lidos, "frames_processados": pipe.n_proc,
        "entradas": c.n_in, "saidas": c.n_out, "ocupacao_estimada": c.occupancy,
        "eventos": len(c.events),
        "lado_apos_cruzar": c.lateral_counts,
        "lado_metodo": c.lateral_method,
        "detector": pipe.dtype, "tracker": pipe.ttype,
        "bytetrack_2a_rodada": getattr(pipe.detector, "bytetrack_second_stage", None),
        "direcao_decidida_por": c.direction_source,
        "eventos_decididos_pelo_flow": sum(1 for e in c.events if e.source == "flow"),
        "eventos_confirmados_pelo_flow": sum(1 for e in c.events if e.flow_ok is True),
        "eventos_em_conflito_com_flow": sum(1 for e in c.events if e.flow_ok is False),
        "fps_processamento": round(pipe.n_proc / total_s, 2) if total_s > 0 else 0.0,
        "ms_por_frame_por_etapa": {k: round(v, 3) for k, v in stage_ms.items()},
        "roi": {"x": roi.x, "y": roi.y, "w": roi.w, "h": roi.h, "scale": roi.scale},
        "line": {"p1": [int(v) for v in c.p1], "p2": [int(v) for v in c.p2],
                 "in_direction": "neg_to_pos" if c.in_is_neg_to_pos else "pos_to_neg"},
        "frame_size": list(frame_size),
    }
