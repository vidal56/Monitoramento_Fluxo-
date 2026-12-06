"""Aplicação principal: contador de fluxo de pessoas (ROI + MOG2 + Kalman + LK flow).

Uso:
    python src/main.py --config config.yaml
    python src/main.py --video dados/meu_video.mp4 --display
    python src/main.py --video 0 --display          # webcam
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from counter import LineCounter          # noqa: E402
from detector import PersonDetector      # noqa: E402
from flow import FlowEstimator           # noqa: E402
from roi import ROI                      # noqa: E402
from tracker import Tracker              # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Contador de fluxo de pessoas")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--video", help="sobrescreve video.source (caminho ou índice da webcam)")
    ap.add_argument("--out", help="sobrescreve o vídeo de saída")
    ap.add_argument("--display", action="store_true", help="mostra janela ao vivo (q p/ sair)")
    ap.add_argument("--no-video-out", action="store_true", help="não grava vídeo (mede FPS puro)")
    ap.add_argument("--max-frames", type=int, default=0)
    return ap.parse_args()


def open_source(src):
    return cv2.VideoCapture(int(src) if str(src).isdigit() else src)


def draw_overlay(frame, roi, counter, tracks, dets, fps_now, warmup):
    roi.draw(frame)
    p1 = tuple(int(v) for v in counter.p1)
    p2 = tuple(int(v) for v in counter.p2)
    cv2.line(frame, p1, p2, (0, 0, 255), 2)

    # seta indicando o sentido de ENTRADA
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    sign = 1 if counter.in_is_neg_to_pos else -1
    tip = (int(mid[0] + sign * counter.n[0] * 45), int(mid[1] + sign * counter.n[1] * 45))
    cv2.arrowedLine(frame, mid, tip, (0, 200, 0), 2, tipLength=0.35)
    cv2.putText(frame, "ENTRADA", (tip[0] + 4, tip[1]), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 200, 0), 1, cv2.LINE_AA)

    for d in dets:                                   # detecções cruas (cinza)
        x, y, w, h = [int(v) for v in d.bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (150, 150, 150), 1)

    for t in tracks:
        x, y, w, h = [int(v) for v in t.bbox]
        color = (0, 255, 0) if t.time_since_update == 0 else (0, 165, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"ID {t.id}" + (f" x{t.n_people}" if t.n_people > 1 else "")
        cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        pts = np.array(t.history, np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], False, (255, 200, 0), 1)       # trajetória
        if t.flow is not None:                                      # seta do optical flow
            cx, cy = int(t.centroid[0]), int(t.centroid[1])
            cv2.arrowedLine(frame, (cx, cy),
                            (int(cx + t.flow[0] * 8), int(cy + t.flow[1] * 8)),
                            (255, 0, 255), 2, tipLength=0.4)

    # painel de métricas
    cv2.rectangle(frame, (0, 0), (230, 92), (0, 0, 0), -1)
    lines = [f"ENTRADAS : {counter.n_in}", f"SAIDAS   : {counter.n_out}",
             f"OCUPACAO : {counter.occupancy}", f"FPS      : {fps_now:.1f}"]
    if warmup:
        lines[3] = "aprendendo fundo..."
    for i, txt in enumerate(lines):
        cv2.putText(frame, txt, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    src = args.video if args.video is not None else cfg["video"]["source"]

    cap = open_source(src)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Não consegui abrir o vídeo: {src}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 10.0
    H, W = frame.shape[:2]

    r = cfg["roi"]
    roi = ROI(r["x"], r["y"], r["w"], r["h"], r["scale"], frame.shape)
    detector = PersonDetector(roi, cfg["detector"])
    tracker = Tracker(cfg["tracker"])
    flow = FlowEstimator(roi, cfg["flow"])
    counter = LineCounter(cfg["line"], min_flow=cfg["flow"]["min_flow"])

    out_cfg = cfg["output"]
    out_video = args.out or out_cfg["video"]
    for p in (out_video, out_cfg["events_csv"], out_cfg["summary_json"]):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    writer = None
    if not args.no_video_out:
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W, H))

    warmup = cfg["video"]["warmup_frames"]
    skip = cfg["video"]["frame_skip"]
    timing = defaultdict(float)
    n_proc, frame_idx = 0, 0
    t_start = time.perf_counter()
    fps_now = 0.0

    while ok:
        if args.max_frames and frame_idx >= args.max_frames:
            break
        if skip and frame_idx % (skip + 1) != 0:
            ok, frame = cap.read()
            frame_idx += 1
            continue

        t0 = time.perf_counter()
        small, gray = roi.prepare(frame)
        t1 = time.perf_counter()
        dets = detector.detect(small)
        t2 = time.perf_counter()
        in_warmup = frame_idx < warmup
        tracks = [] if in_warmup else tracker.update(dets)      # só os confirmados
        t3 = time.perf_counter()
        flow.update(gray, detector.fg_mask, tracks)
        t4 = time.perf_counter()
        if not in_warmup:
            counter.update(tracker.tracks, frame_idx, fps_src, min_hits=tracker.min_hits)
        t5 = time.perf_counter()

        for k, a, b in (("1_roi_resize", t0, t1), ("2_detector_mog2", t1, t2),
                        ("3_tracker", t2, t3), ("4_optical_flow", t3, t4), ("5_counter", t4, t5)):
            timing[k] += b - a
        n_proc += 1
        fps_now = n_proc / (time.perf_counter() - t_start)

        if writer or args.display:
            vis = frame.copy()
            draw_overlay(vis, roi, counter, tracks, dets, fps_now, in_warmup)
            if writer:
                writer.write(vis)
            if args.display:
                cv2.imshow("Fluxo de pessoas", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        ok, frame = cap.read()
        frame_idx += 1

    total = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ------------------ saídas ------------------
    with open(out_cfg["events_csv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "tempo_s", "track_id", "direcao", "pessoas", "flow_confirma"])
        for e in counter.events:
            w.writerow([e.frame, f"{e.time_s:.2f}", e.track_id, e.direction, e.people, e.flow_ok])

    confirmed = sum(1 for e in counter.events if e.flow_ok is True)
    conflict = sum(1 for e in counter.events if e.flow_ok is False)
    stage_ms = {k: 1000 * v / max(1, n_proc) for k, v in sorted(timing.items())}
    summary = {
        "video": str(src), "frames_lidos": frame_idx, "frames_processados": n_proc,
        "entradas": counter.n_in, "saidas": counter.n_out, "ocupacao_estimada": counter.occupancy,
        "eventos": len(counter.events),
        "eventos_confirmados_pelo_flow": confirmed, "eventos_em_conflito_com_flow": conflict,
        "fps_processamento": round(n_proc / total, 2),
        "ms_por_frame_por_etapa": {k: round(v, 3) for k, v in stage_ms.items()},
        "roi": {"x": roi.x, "y": roi.y, "w": roi.w, "h": roi.h, "scale": roi.scale},
        "frame_size": [W, H],
    }
    json.dump(summary, open(out_cfg["summary_json"], "w"), indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
