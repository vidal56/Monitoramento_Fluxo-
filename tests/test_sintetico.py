"""Teste de contagem com ground truth exato (vídeo sintético).

Uso: python tests/test_sintetico.py
Gera o vídeo, roda o pipeline completo e compara entradas/saídas com o esperado.
"""
import json
import os
import subprocess
import sys

import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

gt = json.loads(subprocess.check_output([sys.executable, "src/gerar_video_sintetico.py", "dados/sintetico.avi"]))

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
cfg["video"].update(source="dados/sintetico.avi", warmup_frames=30)
cfg["roi"].update(x=0, y=0, w=640, h=360, scale=0.5)
cfg["line"].update(p1=[320, 0], p2=[320, 360], in_direction="pos_to_neg")
cfg["detector"].update(min_area=500, group_method="aspect", type="mog2")   # formas sintéticas: YOLO não vê
cfg["tracker"]["type"] = "kalman"
cfg["output"].update(video="resultados/sintetico_saida.mp4",
                     events_csv="resultados/sintetico_eventos.csv",
                     summary_json="resultados/sintetico_resumo.json")
yaml.safe_dump(cfg, open("resultados/_cfg_sintetico.yaml", "w"))

subprocess.check_call([sys.executable, "src/main.py", "--config", "resultados/_cfg_sintetico.yaml"],
                      stdout=subprocess.DEVNULL)
res = json.load(open("resultados/sintetico_resumo.json", encoding="utf-8"))

print(f"Ground truth : entradas={gt['entradas']}  saidas={gt['saidas']}")
print(f"Sistema      : entradas={res['entradas']}  saidas={res['saidas']}")
print(f"Flow confirma {res['eventos_confirmados_pelo_flow']}/{res['eventos']} eventos; "
      f"conflitos={res['eventos_em_conflito_com_flow']}; FPS={res['fps_processamento']}")
ok = (res["entradas"] == gt["entradas"]) and (res["saidas"] == gt["saidas"])
print("RESULTADO:", "PASSOU" if ok else "FALHOU")
sys.exit(0 if ok else 1)
