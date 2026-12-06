"""Gera um vídeo sintético com contagem EXATA conhecida (ground truth).

Serve para validar a lógica de contagem sem depender de gravação real:
pessoas (retângulo + cabeça) cruzam uma linha vertical em x=320, nos dois sentidos,
incluindo pares caminhando juntos e pessoas se cruzando em sentidos opostos.

Uso: python src/gerar_video_sintetico.py [saida.avi]
Imprime o ground truth em JSON.
"""
import json
import sys

import cv2
import numpy as np

W, H, FPS, N_FRAMES = 640, 360, 10, 330
LINE_X = 320

# (frame_inicial, sentido, y, velocidade_px_frame, n_pessoas)
# sentido: +1 = esquerda->direita, -1 = direita->esquerda
PEOPLE = [
    (10, +1, 200, 7, 1),
    (35, -1, 260, 6, 1),
    (60, +1, 150, 8, 1),
    (80, -1, 210, 7, 1),
    (80, +1, 280, 7, 1),     # cruza com a anterior em sentido oposto
    (125, +1, 240, 6, 2),    # par lado a lado
    (160, -1, 180, 7, 1),
    (185, -1, 270, 6, 2),    # par lado a lado
    (215, +1, 200, 8, 1),
    (230, -1, 230, 7, 1),
    (250, +1, 190, 6, 1),
]


def make_background(rng):
    xs = np.linspace(95, 135, W, dtype=np.float32)[None, :].repeat(H, 0)
    tex = rng.normal(0, 7, (H, W)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.5) * 2.0
    g = np.clip(xs + tex, 0, 255).astype(np.uint8)
    bg = cv2.merge([g, g, np.clip(g.astype(int) + 8, 0, 255).astype(np.uint8)])
    return bg


def draw_person(img, cx, cy, tone):
    body = (int(25 + tone), int(30 + tone), int(70 + tone))
    cv2.rectangle(img, (cx - 17, cy - 38), (cx + 17, cy + 28), body, -1)       # corpo (w/h ~0.35, como pedestres reais)
    cv2.circle(img, (cx, cy - 48), 9, (150, 125, 105), -1)                     # cabeça
    cv2.rectangle(img, (cx - 14, cy + 28), (cx + 14, cy + 40), (20, 20, 20), -1)  # pernas


def main(out_path):
    rng = np.random.default_rng(7)
    bg = make_background(rng)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    entradas = saidas = 0
    for p in PEOPLE:
        if p[1] > 0:
            entradas += p[4]      # esquerda->direita = entrada (in_direction: pos_to_neg)
        else:
            saidas += p[4]

    for f in range(N_FRAMES):
        frame = bg.copy()
        flicker = int(rng.integers(-2, 3))                    # variação leve de luz
        for i, (f0, sgn, y, v, n) in enumerate(PEOPLE):
            t = f - f0
            if t < 0:
                continue
            x0 = -30 if sgn > 0 else W + 30
            cx = int(x0 + sgn * v * t)
            if cx < -80 or cx > W + 80:
                continue
            cy = int(y + 4 * np.sin(t / 5.0 + i))             # leve balanço vertical
            for k in range(n):                                 # pares lado a lado
                draw_person(frame, cx + k * 36 - (n - 1) * 18, cy, tone=(i * 13) % 40)
        frame = np.clip(frame.astype(np.int16) + flicker, 0, 255).astype(np.uint8)
        noise = rng.normal(0, 2.0, frame.shape).astype(np.int16)  # ruído de sensor
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()
    return {"entradas": entradas, "saidas": saidas, "frames": N_FRAMES, "fps": FPS}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "dados/sintetico.avi"
    print(json.dumps(main(out)))
