"""Calibração interativa: escolhe o ROI e a linha de contagem no SEU vídeo.

Uso:
    python src/calibrar.py --video dados/porta.mp4

Passos (janela do OpenCV):
  1. Arraste um retângulo sobre a região da porta (ROI) e aperte ENTER.
  2. Clique 2 pontos para definir a linha de contagem (ela deve atravessar a porta).
  3. O script imprime o trecho para colar no config.yaml e salva resultados/calibracao.png.

Dica: o ROI deve cobrir a porta com uma folga de ~1 pessoa de cada lado da linha.
"""
import argparse
import os

import cv2

pts = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
        pts.append((x, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=0, help="índice do frame usado p/ calibrar")
    args = ap.parse_args()

    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Não consegui ler o vídeo.")

    x, y, w, h = cv2.selectROI("1) Arraste o ROI e aperte ENTER", frame, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("ROI vazio.")

    vis = frame.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
    win = "2) Clique 2 pontos da linha (q = sair)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 2:
        tmp = vis.copy()
        for p in pts:
            cv2.circle(tmp, p, 4, (0, 0, 255), -1)
        cv2.imshow(win, tmp)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            raise SystemExit("Cancelado.")
    cv2.destroyAllWindows()

    cv2.line(vis, pts[0], pts[1], (0, 0, 255), 2)
    os.makedirs("resultados", exist_ok=True)
    cv2.imwrite("resultados/calibracao.png", vis)

    print("\n# ---- cole no config.yaml ----")
    print(f"roi:\n  x: {x}\n  y: {y}\n  w: {w}\n  h: {h}\n  scale: 0.5")
    print(f"line:\n  p1: [{pts[0][0]}, {pts[0][1]}]\n  p2: [{pts[1][0]}, {pts[1][1]}]")
    print("# Depois rode o main.py e olhe a seta verde 'ENTRADA' no vídeo de saída;")
    print("# se estiver ao contrário, troque line.in_direction (pos_to_neg <-> neg_to_pos).")


if __name__ == "__main__":
    main()
