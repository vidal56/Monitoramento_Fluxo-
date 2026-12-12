"""Aplicação principal: contador de fluxo de pessoas (ROI + YOLO + ByteTrack + LK flow).

Uso:
    python src/main.py --config config.yaml
    python src/main.py --video dados/meu_video.mp4 --display
    python src/main.py --video 0 --display          # webcam
    python src/main.py --config config_people_detection.yaml --detector mog2 --tracker kalman   # clássico

Para escolher a linha com o mouse e ver a contagem ao vivo, use a interface:
    python src/interface.py
"""
import argparse
import json
import os
import sys
import time

import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Pipeline, build_summary, draw_overlay, save_events_csv   # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Contador de fluxo de pessoas")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--video", help="sobrescreve video.source (caminho ou índice da webcam)")
    ap.add_argument("--out", help="sobrescreve o vídeo de saída")
    ap.add_argument("--display", action="store_true", help="mostra janela ao vivo (q p/ sair)")
    ap.add_argument("--no-video-out", action="store_true", help="não grava vídeo (mede FPS puro)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--detector", choices=("mog2", "yolo"), help="sobrescreve detector.type")
    ap.add_argument("--tracker", choices=("kalman", "bytetrack"), help="sobrescreve tracker.type")
    return ap.parse_args()


def with_suffix(path, suffix):
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


def open_source(src):
    return cv2.VideoCapture(int(src) if str(src).isdigit() else src)


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    src = args.video if args.video is not None else cfg["video"]["source"]
    if args.detector or args.tracker:          # comparação: saídas com sufixo _<detector>_<tracker>
        cfg["detector"]["type"] = args.detector or cfg["detector"].get("type", "yolo")
        cfg["tracker"]["type"] = args.tracker or cfg["tracker"].get("type", "bytetrack")
        suffix = f"_{cfg['detector']['type']}_{cfg['tracker']['type']}"
        cfg["output"] = {k: with_suffix(v, suffix) for k, v in cfg["output"].items()}

    cap = open_source(src)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Não consegui abrir o vídeo: {src}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 10.0
    H, W = frame.shape[:2]

    pipe = Pipeline(cfg, frame.shape, fps_src)

    out_cfg = cfg["output"]
    out_video = args.out or out_cfg["video"]
    for p in (out_video, out_cfg["events_csv"], out_cfg["summary_json"]):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    writer = None
    if not args.no_video_out:
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W, H))

    skip = cfg["video"]["frame_skip"]
    frame_idx = 0
    t_start = time.perf_counter()

    while ok:
        if args.max_frames and frame_idx >= args.max_frames:
            break
        if skip and frame_idx % (skip + 1) != 0:
            ok, frame = cap.read()
            frame_idx += 1
            continue

        pipe.step(frame, frame_idx)
        fps_now = pipe.n_proc / (time.perf_counter() - t_start)

        if writer or args.display:
            vis = frame.copy()
            draw_overlay(vis, pipe, fps_now)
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
    pipe.finalize()                       # decide o lado de quem ainda estava sendo medido
    save_events_csv(pipe.counter.events, out_cfg["events_csv"])
    summary = build_summary(pipe, src, frame_idx, total, (W, H))
    with open(out_cfg["summary_json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
