"""Interface gráfica do contador de fluxo de pessoas.

Abra um vídeo (ou a webcam), ARRASTE sobre a imagem para desenhar a linha que a pessoa
precisa atravessar e aperte Iniciar. O cruzamento da linha dispara o evento e o
optical flow (Lucas-Kanade) decide se a pessoa está ENTRANDO ou SAINDO.

Uso:
    python src/interface.py                                  # abre dados/people-detection.mp4
    python src/interface.py --video dados/people-detection.mp4
    python src/interface.py --video 0                       # webcam
    python src/interface.py --config config_people_detection.yaml

Atalhos: L = desenhar linha · R = desenhar ROI · I = inverter entrada ·
         Espaço = iniciar/pausar · Esc = parar
"""
import argparse
import copy
import json
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import yaml

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)
from pipeline import (Pipeline, build_summary, draw_line_guides, draw_overlay,  # noqa: E402
                      save_events_csv)

try:                                    # Pillow deixa a exibição mais rápida, mas é opcional
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

CANVAS_W, CANVAS_H = 860, 580
DEFAULT_VIDEO = os.path.join(RAIZ, "dados", "people-detection.mp4")
VIDEO_TYPES = [("Vídeos", "*.mp4 *.avi *.mov *.mkv *.mpg *.mpeg"), ("Todos", "*.*")]

DEFAULT_CFG = {
    "video": {"source": 0, "warmup_frames": 30, "frame_skip": 0},
    "roi": {"x": 0, "y": 0, "w": 10**6, "h": 10**6, "scale": 0.5},
    "line": {"p1": [0, 0], "p2": [1, 1], "deadband": 6, "in_direction": "pos_to_neg",
             "direction_source": "flow", "require_flow_agreement": False,
             "anchor": "center", "lateral_method": "direcao", "lateral_min_deg": 20,
             "lateral_back_frac": 0.25,
             "lateral_window_s": 2.0, "lateral_min_px": 40},
    "detector": {"type": "yolo", "yolo_model": "modelos/yolo26n.pt", "yolo_conf": 0.35,
                 "yolo_imgsz": 640, "yolo_device": "cpu", "history": 400, "var_threshold": 25, "learning_rate": 0.003, "min_area": 1500,
                 "group_method": "aspect", "aspect_single": 0.40, "aspect_trigger": 0.7,
                 "ref_area": 6000, "open_kernel": 3, "close_kernel": 9},
    "tracker": {"type": "bytetrack", "max_dist": 80, "max_age": 18, "min_hits": 3},
    "flow": {"max_corners": 30, "quality": 0.01, "min_distance": 3, "win_size": 15,
             "min_features": 3, "smoothing": 0.5, "min_flow": 0.3},
    "output": {"video": "resultados/saida.mp4", "events_csv": "resultados/eventos.csv",
               "summary_json": "resultados/resumo.json"},
}


def load_cfg(path):
    """Lê um YAML e completa com os valores padrão o que faltar."""
    cfg = copy.deepcopy(DEFAULT_CFG)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for sec, vals in user.items():
            if isinstance(vals, dict) and sec in cfg:
                cfg[sec].update(vals)
            else:
                cfg[sec] = vals
    return cfg


def resolve_source(src):
    s = str(src)
    if s.isdigit() or os.path.isabs(s):
        return s
    if os.path.exists(s):                       # relativo à pasta onde o comando foi rodado
        return os.path.abspath(s)
    return os.path.join(RAIZ, s)                # relativo à raiz do projeto


def portable_path(path):
    """Caminho relativo à raiz do projeto (quando possível), com barras normais."""
    s = str(path)
    if s.isdigit():
        return int(s)
    try:
        rel = os.path.relpath(s, RAIZ)
        if not rel.startswith(".."):
            return rel.replace("\\", "/")
    except ValueError:                  # outro disco no Windows
        pass
    return s.replace("\\", "/")


class App:
    def __init__(self, root):
        self.root = root
        self.base_cfg = load_cfg(os.path.join(RAIZ, "config.yaml"))
        self.base_cfg["line"].setdefault("direction_source", "flow")
        self.cur_cfg = self.base_cfg     # config de partida (parâmetros que não aparecem na tela)

        self.cap = None
        self.src = None
        self.is_cam = False
        self.fps = 25.0
        self.n_frames = 0
        self.W = self.H = 0
        self.disp = 1.0
        self.stem = "video"
        self.calib_frame = None
        self.calib_idx = 0
        self.line = None                 # ((x1, y1), (x2, y2)) em pixels do vídeo
        self.roi_rect = None             # (x, y, w, h) ou None = quadro todo
        self.in_direction = "pos_to_neg"

        self.pipe = None
        self.running = False
        self.paused = False
        self.writer = None
        self.after_id = None
        self.preview_id = None
        self.drag_start = None
        self.rubber = None
        self._photo = None
        self.ev_rows = {}                # evento -> linha da tabela (para preencher "Foi para")

        self._build_ui()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ==================================================================
    # Construção da janela
    # ==================================================================
    def _build_ui(self):
        self.root.title("Monitoramento de fluxo de pessoas")
        style = ttk.Style(self.root)
        style.configure("Big.TLabel", font=("Segoe UI", 26, "bold"))
        style.configure("Mid.TLabel", font=("Segoe UI", 18, "bold"), foreground="#6a1b9a")
        style.configure("Small.TLabel", font=("Segoe UI", 8), foreground="#555")

        # ---------- barra de ferramentas ----------
        bar = ttk.Frame(self.root, padding=(6, 6, 6, 0))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="Abrir vídeo…", command=self.ask_open_video).pack(side=tk.LEFT)
        ttk.Button(bar, text="Webcam", command=lambda: self.open_source("0")).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(bar, text="Carregar config…", command=self.ask_load_config).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(bar, text="Salvar config…", command=self.save_config).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        self.tool_var = tk.StringVar(value="line")
        self.tool_widgets = [
            ttk.Radiobutton(bar, text="Desenhar linha (L)", value="line", variable=self.tool_var,
                            style="Toolbutton", command=self.on_tool_change),
            ttk.Radiobutton(bar, text="Desenhar ROI (R)", value="roi", variable=self.tool_var,
                            style="Toolbutton", command=self.on_tool_change),
            ttk.Button(bar, text="ROI = quadro todo", command=self.clear_roi),
            ttk.Button(bar, text="Inverter entrada (I)", command=self.invert_direction),
        ]
        for w in self.tool_widgets:
            w.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        self.btn_start = ttk.Button(bar, text="▶ Iniciar (Espaço)", command=self.start_or_pause)
        self.btn_start.pack(side=tk.LEFT)
        self.btn_stop = ttk.Button(bar, text="■ Parar (Esc)", command=lambda: self.finish("interrompido"))
        self.btn_stop.pack(side=tk.LEFT, padx=(4, 0))
        self.btn_stop.state(["disabled"])

        body = ttk.Frame(self.root, padding=6)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # ---------- esquerda: vídeo ----------
        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H, bg="#1e1e1e",
                                highlightthickness=0, bd=0, cursor="crosshair")
        self.canvas.pack(side=tk.TOP, anchor=tk.NW)
        self.img_item = self.canvas.create_image(0, 0, anchor=tk.NW)
        self.hint_item = self.canvas.create_text(
            CANVAS_W // 2, CANVAS_H // 2, fill="#ddd", font=("Segoe UI", 14),
            text="Abra um vídeo (botão “Abrir vídeo…”) ou a webcam")
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        seek = ttk.Frame(left)
        seek.pack(side=tk.TOP, fill=tk.X, pady=(4, 0))
        ttk.Label(seek, text="Quadro para desenhar / início:").pack(side=tk.LEFT)
        self.slider = tk.Scale(seek, from_=0, to=0, orient=tk.HORIZONTAL, showvalue=False,
                               command=self.on_seek, length=520)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.time_var = tk.StringVar(value="—")
        ttk.Label(seek, textvariable=self.time_var, width=24).pack(side=tk.LEFT)

        ttk.Label(left, style="Small.TLabel", text=(
            "verde: pessoa rastreada · laranja: track sem detecção no quadro · cinza: detecção · "
            "magenta: optical flow · azul-claro: trajetória · amarelo: ROI")).pack(side=tk.TOP, anchor=tk.W)
        self.status_var = tk.StringVar(value="Abra um vídeo para começar.")
        ttk.Label(left, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W,
                  padding=(4, 2)).pack(side=tk.TOP, fill=tk.X, pady=(4, 0))

        # ---------- direita: painel ----------
        right = ttk.Frame(body, width=400)
        right.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))

        cnt = ttk.LabelFrame(right, text="Contagem", padding=6)
        cnt.pack(side=tk.TOP, fill=tk.X)
        self.in_var, self.out_var, self.occ_var = tk.StringVar(value="0"), tk.StringVar(value="0"), tk.StringVar(value="0")
        for col, (txt, var, color) in enumerate((("ENTRADAS", self.in_var, "#1a7f37"),
                                                  ("SAÍDAS", self.out_var, "#c62828"),
                                                  ("NO PRÉDIO", self.occ_var, "#1565c0"))):
            ttk.Label(cnt, text=txt).grid(row=0, column=col, padx=10)
            ttk.Label(cnt, textvariable=var, style="Big.TLabel", foreground=color).grid(row=1, column=col, padx=10)
        self.fps_var = tk.StringVar(value="")
        ttk.Label(cnt, textvariable=self.fps_var, style="Small.TLabel").grid(row=2, column=0, columnspan=3)

        lat = ttk.LabelFrame(right, text="Para onde foi quem ENTROU (optical flow lateral)", padding=6)
        lat.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))
        self.lat_vars = {k: tk.StringVar(value="0") for k in ("esquerda", "em frente", "direita")}
        for col, (key, txt) in enumerate((("esquerda", "← ESQUERDA"), ("em frente", "↑ EM FRENTE"),
                                          ("direita", "DIREITA →"))):
            ttk.Label(lat, text=txt).grid(row=0, column=col, padx=12)
            ttk.Label(lat, textvariable=self.lat_vars[key], style="Mid.TLabel").grid(row=1, column=col, padx=12)

        dt = ttk.LabelFrame(right, text="Quem encontra e acompanha as pessoas", padding=6)
        dt.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))
        self.det_var = tk.StringVar(value="yolo")
        self.trk_var = tk.StringVar(value="bytetrack")
        self.yolo_conf_var = tk.DoubleVar(value=0.35)
        ttk.Label(dt, text="Detector").grid(row=0, column=0, sticky=tk.W)
        det_cb = ttk.Combobox(dt, textvariable=self.det_var, values=("mog2", "yolo"), state="readonly", width=10)
        det_cb.grid(row=0, column=1, sticky=tk.W, padx=4)
        ttk.Label(dt, text="Tracker").grid(row=0, column=2, sticky=tk.W, padx=(10, 0))
        trk_cb = ttk.Combobox(dt, textvariable=self.trk_var, values=("kalman", "bytetrack"), state="readonly", width=10)
        trk_cb.grid(row=0, column=3, sticky=tk.W, padx=4)
        ttk.Label(dt, text="Confiança YOLO").grid(row=1, column=0, sticky=tk.W, pady=(3, 0))
        conf_sp = ttk.Spinbox(dt, textvariable=self.yolo_conf_var, from_=0.05, to=0.95, increment=0.05, width=8)
        conf_sp.grid(row=1, column=1, sticky=tk.W, padx=4, pady=(3, 0))
        ttk.Label(dt, style="Small.TLabel", wraplength=380, justify=tk.LEFT, text=(
            "yolo + bytetrack: padrão (deep learning, mais robusto a oclusão). mog2 + kalman: "
            "clássico, ~20x mais rápido, para comparar. bytetrack só funciona com yolo.")).grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(3, 0))
        det_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_method_change("detector"))
        trk_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_method_change("tracker"))

        src = ttk.LabelFrame(right, text="Quem decide ENTRADA ou SAÍDA", padding=6)
        src.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))
        self.dir_src_var = tk.StringVar(value="flow")
        self.param_widgets = [
            ttk.Radiobutton(src, text="Optical flow (Lucas-Kanade)", value="flow", variable=self.dir_src_var),
            ttk.Radiobutton(src, text="Geometria (lado da linha)", value="geometry", variable=self.dir_src_var),
        ]
        for w in self.param_widgets:
            w.pack(side=tk.TOP, anchor=tk.W)
        self.param_widgets += [det_cb, trk_cb, conf_sp]
        ttk.Label(src, style="Small.TLabel", wraplength=380, justify=tk.LEFT, text=(
            "A pessoa atravessar a linha dispara o evento. No modo optical flow, o sentido vem da "
            "projeção do movimento dos pixels da pessoa na normal da linha (sinal de “Flow⊥”). "
            "Sem flow suficiente, usa o lado da linha.")).pack(side=tk.TOP, anchor=tk.W, pady=(4, 0))

        par = ttk.LabelFrame(right, text="Parâmetros", padding=6)
        par.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))
        self.scale_var = tk.DoubleVar(value=0.5)
        self.min_area_var = tk.IntVar(value=1500)
        self.deadband_var = tk.IntVar(value=6)
        self.warmup_var = tk.DoubleVar(value=2.0)
        self.max_age_var = tk.DoubleVar(value=1.5)
        self.min_flow_var = tk.DoubleVar(value=0.3)
        self.group_var = tk.StringVar(value="aspect")
        self.anchor_var = tk.StringVar(value="center")
        self.lat_method_var = tk.StringVar(value="direcao")
        self.lat_deg_var = tk.DoubleVar(value=20)
        self.lat_win_var = tk.DoubleVar(value=2.0)
        self.lat_min_var = tk.DoubleVar(value=40)
        rows = [
            ("Escala do processamento", self.scale_var, 0.2, 1.0, 0.05),
            ("Área mínima da pessoa (px²)", self.min_area_var, 50, 100000, 100),
            ("Zona morta da linha (px)", self.deadband_var, 0, 60, 1),
            ("Aprender o fundo por (s)", self.warmup_var, 0, 30, 0.5),
            ("Tolerância a oclusão (s)", self.max_age_var, 0.1, 10, 0.1),
            ("Flow mínimo (px/quadro)", self.min_flow_var, 0, 10, 0.1),
            ("Ângulo mínimo p/ esq./dir. (°)", self.lat_deg_var, 0, 90, 5),
            ("[soma] Medir o lado por (s)", self.lat_win_var, 0.2, 10, 0.5),
            ("[soma] Desvio mínimo p/ esq./dir. (px)", self.lat_min_var, 0, 500, 5),
        ]
        for r, (txt, var, lo, hi, inc) in enumerate(rows):
            ttk.Label(par, text=txt).grid(row=r, column=0, sticky=tk.W, pady=1)
            sp = ttk.Spinbox(par, textvariable=var, from_=lo, to=hi, increment=inc, width=9)
            sp.grid(row=r, column=1, sticky=tk.E, pady=1)
            self.param_widgets.append(sp)
        ttk.Label(par, text="Estimar grupos no blob").grid(row=len(rows), column=0, sticky=tk.W, pady=1)
        cb = ttk.Combobox(par, textvariable=self.group_var, values=("perspective", "aspect", "area", "off"),
                          state="readonly", width=7)
        cb.grid(row=len(rows), column=1, sticky=tk.E, pady=1)
        self.param_widgets.append(cb)
        ttk.Label(par, text="Ponto que cruza a linha").grid(row=len(rows) + 3, column=0, sticky=tk.W, pady=1)
        acb = ttk.Combobox(par, textvariable=self.anchor_var, values=("center", "feet"), state="readonly", width=7)
        acb.grid(row=len(rows) + 3, column=1, sticky=tk.E, pady=1)
        self.param_widgets.append(acb)
        ttk.Label(par, style="Small.TLabel", wraplength=380, justify=tk.LEFT, text=(
            "center: centro da caixa. feet: pés (base da caixa); use quando a linha está no chão perto "
            "da câmera e a pessoa sai pela borda de baixo.")).grid(
            row=len(rows) + 4, column=0, columnspan=2, sticky=tk.W, pady=(2, 0))
        ttk.Label(par, text="Lado decidido por").grid(row=len(rows) + 1, column=0, sticky=tk.W, pady=1)
        lcb = ttk.Combobox(par, textvariable=self.lat_method_var, values=("direcao", "soma"),
                           state="readonly", width=7)
        lcb.grid(row=len(rows) + 1, column=1, sticky=tk.E, pady=1)
        self.param_widgets.append(lcb)
        ttk.Label(par, style="Small.TLabel", wraplength=380, justify=tk.LEFT, text=(
            "direcao: média das DIREÇÕES do flow (vetores unitários) até a pessoa sumir. "
            "soma: soma do deslocamento lateral (px) por uma janela fixa.")).grid(
            row=len(rows) + 2, column=0, columnspan=2, sticky=tk.W, pady=(2, 0))

        opt = ttk.Frame(right)
        opt.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))
        self.mask_var = tk.BooleanVar(value=False)
        self.fast_var = tk.BooleanVar(value=False)
        self.record_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text="Mostrar máscara do MOG2", variable=self.mask_var).pack(anchor=tk.W)
        ttk.Checkbutton(opt, text="Velocidade máxima (não esperar o tempo real)",
                        variable=self.fast_var).pack(anchor=tk.W)
        rec = ttk.Checkbutton(opt, text="Gravar vídeo de saída com o overlay", variable=self.record_var)
        rec.pack(anchor=tk.W)
        self.param_widgets.append(rec)

        evf = ttk.LabelFrame(right, text="Eventos (mais recente em cima)", padding=4)
        evf.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(6, 0))
        cols = (("t", "Tempo", 50), ("id", "ID", 30), ("dir", "Sentido", 64), ("n", "Pess.", 36),
                ("vn", "Flow⊥", 52), ("src", "Decidido por", 74), ("geo", "Geometria", 62),
                ("lado", "Foi para", 70))
        self.tree = ttk.Treeview(evf, columns=[c[0] for c in cols], show="headings", height=8)
        for key, head, width in cols:
            self.tree.heading(key, text=head)
            self.tree.column(key, width=width, anchor=tk.CENTER, stretch=False)
        self.tree.tag_configure("entrada", foreground="#1a7f37")
        self.tree.tag_configure("saida", foreground="#c62828")
        sb = ttk.Scrollbar(evf, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.LEFT, fill=tk.Y)

    def _bind_keys(self):
        def guard(fn):
            def handler(event):
                cls = event.widget.winfo_class()
                if cls in ("TEntry", "TSpinbox", "TCombobox", "Entry", "Spinbox"):
                    return None                          # digitando num campo: não é atalho
                if event.keysym == "space" and cls in ("TButton", "TCheckbutton", "TRadiobutton"):
                    return None                          # o próprio botão já trata o Espaço
                fn()
                return "break"
            return handler
        for key, fn in (("<space>", self.start_or_pause), ("<Escape>", lambda: self.finish("interrompido")),
                        ("l", lambda: self.set_tool("line")), ("L", lambda: self.set_tool("line")),
                        ("r", lambda: self.set_tool("roi")), ("R", lambda: self.set_tool("roi")),
                        ("i", self.invert_direction), ("I", self.invert_direction)):
            self.root.bind(key, guard(fn))

    # ==================================================================
    # Abrir vídeo / config
    # ==================================================================
    def ask_open_video(self):
        path = filedialog.askopenfilename(title="Escolha o vídeo", filetypes=VIDEO_TYPES,
                                          initialdir=os.path.join(RAIZ, "dados"))
        if path:
            self.open_source(path)

    def open_source(self, src, cfg=None):
        if self.running:
            self.finish("trocou de vídeo", show_dialog=False)
        self._stop_preview()
        if self.cap is not None:
            self.cap.release()

        src = resolve_source(src)
        is_cam = src.isdigit()
        cap = cv2.VideoCapture(int(src) if is_cam else src)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            self.cap = None
            messagebox.showerror("Erro", f"Não consegui abrir: {src}")
            return

        self.cap, self.src, self.is_cam = cap, src, is_cam
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 120 else (30.0 if is_cam else 25.0)
        self.n_frames = 0 if is_cam else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.H, self.W = frame.shape[:2]
        self.disp = min(CANVAS_W / self.W, CANVAS_H / self.H)
        self.canvas.config(width=int(self.W * self.disp), height=int(self.H * self.disp))
        self.canvas.itemconfig(self.hint_item, text="")
        self.calib_frame, self.calib_idx = frame, 0
        self.line, self.roi_rect, self.in_direction = None, None, "pos_to_neg"
        self.stem = "webcam" if is_cam else os.path.splitext(os.path.basename(src))[0].replace("-", "_")

        # config salva para este vídeo (config_<nome>.yaml) é carregada automaticamente
        auto = os.path.join(RAIZ, f"config_{self.stem}.yaml")
        loaded = None
        if cfg is not None:
            self.apply_cfg(cfg, with_geometry=True)
            loaded = "config carregada"
        elif os.path.exists(auto):
            self.apply_cfg(load_cfg(auto), with_geometry=True)
            loaded = os.path.basename(auto)
        else:
            self.apply_cfg(self.base_cfg, with_geometry=False)

        if is_cam:
            self.slider.config(from_=0, to=0, state=tk.DISABLED)
        else:
            self.slider.config(state=tk.NORMAL, from_=0, to=max(0, self.n_frames - 1))
            self.slider.set(0)
        self._clear_results()
        self.root.title(f"Monitoramento de fluxo de pessoas — {os.path.basename(src) if not is_cam else 'webcam'}")
        self._update_time_label(0)
        self.render_idle()
        info = f"{self.W}×{self.H}, {self.fps:.0f} FPS" + (f", {self.n_frames} quadros" if self.n_frames else "")
        if self.line:
            self.status_var.set(f"Aberto ({info}). Linha carregada de {loaded}. "
                                "Arraste para redesenhar ou aperte Iniciar.")
        else:
            self.set_tool("line")
            self.status_var.set(f"Aberto ({info}). ARRASTE sobre o vídeo para desenhar a linha "
                                "que a pessoa precisa atravessar.")
        if is_cam:
            self._start_preview()

    def apply_cfg(self, cfg, with_geometry):
        """Copia os parâmetros (e, se pedido, ROI/linha) de uma config para a interface."""
        fps = self.fps or 25.0
        self.scale_var.set(cfg["roi"]["scale"])
        self.min_area_var.set(int(cfg["detector"]["min_area"]))
        self.deadband_var.set(int(cfg["line"]["deadband"]))
        self.warmup_var.set(round(cfg["video"]["warmup_frames"] / fps, 1))
        self.max_age_var.set(round(cfg["tracker"]["max_age"] / fps, 1))
        self.min_flow_var.set(cfg["flow"]["min_flow"])
        gm = cfg["detector"].get("group_method", "aspect")
        self.group_var.set("off" if gm is False else str(gm))
        self.dir_src_var.set(cfg["line"].get("direction_source", "flow"))
        self.det_var.set(cfg["detector"].get("type", "yolo"))
        self.trk_var.set(cfg["tracker"].get("type", "bytetrack"))
        self.yolo_conf_var.set(cfg["detector"].get("yolo_conf", 0.35))
        self.anchor_var.set(cfg["line"].get("anchor", "center"))
        self.lat_method_var.set(cfg["line"].get("lateral_method", "direcao"))
        self.lat_deg_var.set(cfg["line"].get("lateral_min_deg", 20))
        self.lat_win_var.set(cfg["line"].get("lateral_window_s", 2.0))
        self.lat_min_var.set(cfg["line"].get("lateral_min_px", 40))
        self.cur_cfg = copy.deepcopy(cfg) if with_geometry else self.base_cfg
        if not with_geometry or not self.W:
            return
        r = cfg["roi"]
        x, y = max(0, int(r["x"])), max(0, int(r["y"]))
        w, h = min(int(r["w"]), self.W - x), min(int(r["h"]), self.H - y)
        self.roi_rect = None if (x, y, w, h) == (0, 0, self.W, self.H) else (x, y, w, h)
        p1, p2 = cfg["line"]["p1"], cfg["line"]["p2"]
        self.line = (self._clamp(*p1), self._clamp(*p2))
        self.in_direction = cfg["line"].get("in_direction", "pos_to_neg")

    def ask_load_config(self):
        path = filedialog.askopenfilename(title="Escolha a config", initialdir=RAIZ,
                                          filetypes=[("YAML", "*.yaml *.yml")])
        if not path:
            return
        cfg = load_cfg(path)
        if self.cap is None or self.running:
            self.open_source(cfg["video"]["source"], cfg=cfg)
        else:
            self.apply_cfg(cfg, with_geometry=True)
            self.render_idle()
            self.status_var.set(f"Config {os.path.basename(path)} aplicada ao vídeo atual.")

    def build_cfg(self, for_cli=False):
        """Monta a config a partir da interface (pode lançar tk.TclError/ValueError)."""
        cfg = copy.deepcopy(self.cur_cfg)
        scale = float(self.scale_var.get())
        if not 0.05 <= scale <= 1.0:
            raise ValueError("A escala precisa estar entre 0.05 e 1.0.")
        x, y, w, h = self.roi_rect or (0, 0, self.W, self.H)
        cfg["video"].update(source=portable_path(self.src),
                            warmup_frames=max(0, int(round(float(self.warmup_var.get()) * self.fps))),
                            frame_skip=0)
        cfg["roi"] = {"x": int(x), "y": int(y), "w": int(w), "h": int(h), "scale": scale}
        (x1, y1), (x2, y2) = self.line
        cfg["line"].update(p1=[int(x1), int(y1)], p2=[int(x2), int(y2)],
                           deadband=int(self.deadband_var.get()), in_direction=self.in_direction,
                           direction_source=self.dir_src_var.get(),
                           anchor=self.anchor_var.get(),
                           lateral_method=self.lat_method_var.get(),
                           lateral_min_deg=float(self.lat_deg_var.get()),
                           lateral_window_s=float(self.lat_win_var.get()),
                           lateral_min_px=float(self.lat_min_var.get()))
        if self.trk_var.get() == "bytetrack" and self.det_var.get() != "yolo":
            raise ValueError("O tracker ByteTrack só funciona com o detector YOLO.")
        cfg["detector"].update(min_area=int(self.min_area_var.get()), group_method=self.group_var.get(),
                               type=self.det_var.get(), yolo_conf=float(self.yolo_conf_var.get()))
        cfg["tracker"]["type"] = self.trk_var.get()
        cfg["tracker"]["max_age"] = max(1, int(round(float(self.max_age_var.get()) * self.fps)))
        cfg["flow"]["min_flow"] = float(self.min_flow_var.get())
        base = "resultados" if for_cli else os.path.join(RAIZ, "resultados")
        tag = self.stem if for_cli else f"{self.stem}_gui"
        if (self.det_var.get(), self.trk_var.get()) != ("yolo", "bytetrack"):
            tag += f"_{self.det_var.get()}_{self.trk_var.get()}"
        cfg["output"] = {"video": f"{base}/{tag}_saida.mp4",
                         "events_csv": f"{base}/{tag}_eventos.csv",
                         "summary_json": f"{base}/{tag}_resumo.json"}
        return cfg

    def save_config(self):
        if self.cap is None or self.line is None:
            messagebox.showwarning("Salvar config", "Abra um vídeo e desenhe a linha primeiro.")
            return
        try:
            cfg = self.build_cfg(for_cli=True)
        except (tk.TclError, ValueError) as e:
            messagebox.showerror("Parâmetro inválido", str(e))
            return
        path = filedialog.asksaveasfilename(title="Salvar config", initialdir=RAIZ,
                                            initialfile=f"config_{self.stem}.yaml",
                                            defaultextension=".yaml", filetypes=[("YAML", "*.yaml")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Gerado pela interface (src/interface.py). Rode também com:\n")
            f.write(f"#   python src/main.py --config {portable_path(path)}\n\n")
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        self.status_var.set(f"Config salva em {path}. Ela é carregada sozinha quando você abrir este vídeo.")

    # ==================================================================
    # Desenho da linha / ROI com o mouse
    # ==================================================================
    def set_tool(self, tool):
        if not self.running:
            self.tool_var.set(tool)
            self.on_tool_change()

    def on_tool_change(self):
        if self.tool_var.get() == "line":
            self.status_var.set("Ferramenta LINHA: arraste de uma ponta à outra, atravessando a passagem.")
        else:
            self.status_var.set("Ferramenta ROI: arraste um retângulo em volta da porta "
                                "(com folga de ~1 pessoa de cada lado da linha).")

    def _clamp(self, x, y):
        return (int(min(max(x, 0), self.W - 1)), int(min(max(y, 0), self.H - 1)))

    def _to_frame(self, ex, ey):
        return self._clamp(round(ex / self.disp), round(ey / self.disp))

    def on_press(self, ev):
        if self.cap is None:
            return
        if self.running:
            self.status_var.set("Pare a análise (Esc) para redesenhar a linha ou o ROI.")
            return
        self.drag_start = (ev.x, ev.y)
        if self.tool_var.get() == "line":
            self.rubber = self.canvas.create_line(ev.x, ev.y, ev.x, ev.y, fill="#ff3030", width=2, dash=(6, 3))
        else:
            self.rubber = self.canvas.create_rectangle(ev.x, ev.y, ev.x, ev.y, outline="#ffff00", width=2, dash=(6, 3))

    def on_motion(self, ev):
        if self.rubber is not None:
            x0, y0 = self.drag_start
            self.canvas.coords(self.rubber, x0, y0, ev.x, ev.y)

    def on_release(self, ev):
        if self.rubber is None:
            return
        self.canvas.delete(self.rubber)
        self.rubber = None
        a, b = self._to_frame(*self.drag_start), self._to_frame(ev.x, ev.y)
        if self.tool_var.get() == "line":
            if np.hypot(b[0] - a[0], b[1] - a[1]) < 15:
                self.status_var.set("Linha curta demais: arraste de uma ponta à outra.")
                return
            self.line = (a, b)
            msg = ("Linha definida. Seta VERDE = sentido de ENTRADA (aperte I para inverter). "
                   "Agora aperte Iniciar.")
            if self.roi_rect and not self._line_inside_roi():
                msg = "Atenção: a linha está fora do ROI — a pessoa nunca será vista cruzando-a."
            self.status_var.set(msg)
        else:
            x, y = min(a[0], b[0]), min(a[1], b[1])
            w, h = abs(b[0] - a[0]), abs(b[1] - a[1])
            if w < 20 or h < 20:
                self.status_var.set("ROI pequeno demais.")
                return
            self.roi_rect = (x, y, w, h)
            self.status_var.set("ROI definido: só essa região é processada (mais rápido). "
                                "Desenhe a linha dentro dele (L).")
        self.render_idle()

    def _line_inside_roi(self):
        x, y, w, h = self.roi_rect
        mx = (self.line[0][0] + self.line[1][0]) / 2
        my = (self.line[0][1] + self.line[1][1]) / 2
        return x <= mx <= x + w and y <= my <= y + h

    def clear_roi(self):
        if not self.running:
            self.roi_rect = None
            self.render_idle()
            self.status_var.set("ROI = quadro inteiro.")

    def invert_direction(self):
        if self.running:
            return
        self.in_direction = "neg_to_pos" if self.in_direction == "pos_to_neg" else "pos_to_neg"
        self.render_idle()
        self.status_var.set("Sentido invertido: confira a seta VERDE (ENTRADA).")

    # ==================================================================
    # Exibição
    # ==================================================================
    def show(self, bgr):
        dw, dh = int(self.W * self.disp), int(self.H * self.disp)
        interp = cv2.INTER_AREA if self.disp < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(bgr, (dw, dh), interpolation=interp), cv2.COLOR_BGR2RGB)
        if HAS_PIL:
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        else:
            data = f"P6 {dw} {dh} 255 ".encode() + rgb.tobytes()
            self._photo = tk.PhotoImage(width=dw, height=dh, data=data, format="PPM")
        self.canvas.itemconfig(self.img_item, image=self._photo)

    def render_idle(self):
        if self.calib_frame is None:
            return
        vis = self.calib_frame.copy()
        if self.roi_rect:
            x, y, w, h = self.roi_rect
            dim = (vis * 0.45).astype(np.uint8)            # escurece o que fica fora do ROI
            dim[y:y + h, x:x + w] = vis[y:y + h, x:x + w]
            vis = dim
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 1)
        if self.line:
            draw_line_guides(vis, self.line[0], self.line[1], self.in_direction == "neg_to_pos")
            for p in self.line:
                cv2.circle(vis, p, 4, (0, 0, 255), -1)
        self.show(vis)

    def _update_time_label(self, idx):
        if self.is_cam:
            self.time_var.set("webcam ao vivo")
        else:
            self.time_var.set(f"quadro {idx}/{max(0, self.n_frames - 1)} · {idx / self.fps:6.1f} s")

    def on_seek(self, val):
        if self.running or self.is_cam or self.cap is None:
            return
        idx = int(float(val))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if ok:
            self.calib_frame, self.calib_idx = frame, idx
            self._update_time_label(idx)
            self.render_idle()

    def _start_preview(self):
        self._stop_preview()
        self._preview_loop()

    def _stop_preview(self):
        if self.preview_id is not None:
            self.root.after_cancel(self.preview_id)
            self.preview_id = None

    def _preview_loop(self):
        self.preview_id = None
        if not self.is_cam or self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            self.calib_frame = frame
            self.render_idle()
        self.preview_id = self.root.after(33, self._preview_loop)

    # ==================================================================
    # Análise
    # ==================================================================
    def _clear_results(self):
        self.tree.delete(*self.tree.get_children())
        self.in_var.set("0")
        self.out_var.set("0")
        self.occ_var.set("0")
        self.fps_var.set("")
        for v in self.lat_vars.values():
            v.set("0")
        self.ev_rows = {}

    def _set_editing(self, enabled):
        flag = ["!disabled"] if enabled else ["disabled"]
        for w in self.tool_widgets + self.param_widgets:
            w.state(flag)
        if not self.is_cam:
            self.slider.config(state=tk.NORMAL if enabled else tk.DISABLED)
        self.btn_stop.state(["disabled"] if enabled else ["!disabled"])
        self.btn_start.config(text="▶ Iniciar (Espaço)" if enabled else "⏸ Pausar (Espaço)")

    def start_or_pause(self):
        if self.running:
            self.paused = not self.paused
            self.btn_start.config(text="▶ Continuar (Espaço)" if self.paused else "⏸ Pausar (Espaço)")
            self.status_var.set("Pausado." if self.paused else "Analisando…")
            if not self.paused:
                self._loop()
            return
        if self.cap is None:
            self.ask_open_video()
            return
        if self.line is None:
            self.set_tool("line")
            messagebox.showinfo("Falta a linha", "Arraste sobre o vídeo para desenhar a linha que a "
                                "pessoa precisa atravessar para ser contada.")
            return
        if self.roi_rect and not self._line_inside_roi():
            if not messagebox.askyesno("Linha fora do ROI", "A linha está fora do ROI e nada será "
                                       "contado. Iniciar mesmo assim?"):
                return
        try:
            cfg = self.build_cfg()
        except (tk.TclError, ValueError) as e:
            messagebox.showerror("Parâmetro inválido", str(e))
            return

        self._stop_preview()
        self.frame_idx = 0
        if not self.is_cam:
            self.frame_idx = self.calib_idx
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.calib_idx)
        self.cfg_run = cfg
        if cfg["detector"]["type"] == "yolo":
            self.status_var.set("Carregando o YOLO…")
            self.root.update_idletasks()
        try:
            self.pipe = Pipeline(cfg, (self.H, self.W, 3), self.fps)
        except Exception as e:          # ex.: ultralytics não instalado, modelo não encontrado
            messagebox.showerror("Não consegui iniciar", str(e))
            self.status_var.set("Erro ao iniciar: " + str(e))
            return
        self.writer = None
        if self.record_var.get():
            os.makedirs(os.path.dirname(cfg["output"]["video"]), exist_ok=True)
            self.writer = cv2.VideoWriter(cfg["output"]["video"], cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (self.W, self.H))
        self._clear_results()
        self.frames_read = 0
        self.running, self.paused = True, False
        self._set_editing(False)
        self.status_var.set(f"Aprendendo o fundo por {self.warmup_var.get():g} s "
                            "(a contagem começa depois)…")
        self._loop()

    def _loop(self):
        self.after_id = None
        if not self.running or self.paused:
            return
        t0 = time.perf_counter()
        ok, frame = self.cap.read()
        if not ok:
            self.finish("fim do vídeo")
            return
        was_warmup = self.pipe.in_warmup
        events = self.pipe.step(frame, self.frame_idx)
        self.frames_read += 1
        if was_warmup and not self.pipe.in_warmup:
            self.status_var.set("Analisando… cada cruzamento aparece na lista de eventos.")
        for e in events:
            self._add_event(e)
        if not self.pipe.in_warmup:                    # lados decididos neste quadro
            for e in self.pipe.counter.lateral_updates:
                self._update_lateral(e)

        vis = frame.copy()
        draw_overlay(vis, self.pipe, self.pipe.pipeline_fps, show_mask=self.mask_var.get())
        if self.writer is not None:
            self.writer.write(vis)
        self.show(vis)
        c = self.pipe.counter
        self.in_var.set(str(c.n_in))
        self.out_var.set(str(c.n_out))
        self.occ_var.set(str(c.occupancy))
        self.fps_var.set(f"pipeline: {self.pipe.pipeline_fps:.0f} FPS (sem contar a exibição)")
        if not self.is_cam:
            self.slider.set(self.frame_idx)
        self._update_time_label(self.frame_idx)
        self.frame_idx += 1

        if self.fast_var.get():
            delay = 1
        else:
            delay = max(1, int(1000 / self.fps - 1000 * (time.perf_counter() - t0)))
        self.after_id = self.root.after(delay, self._loop)

    def _add_event(self, e):
        geo = {True: "concorda", False: "discorda", None: "—"}[e.flow_ok]
        vn = "" if e.flow_vn is None else f"{e.flow_vn:+.2f}"
        self.ev_rows[id(e)] = self.tree.insert("", 0, tags=(e.direction,), values=(
            f"{e.time_s:.1f} s", e.track_id, "ENTRADA" if e.direction == "entrada" else "SAÍDA",
            e.people, vn, "flow" if e.source == "flow" else "geometria", geo, "medindo…"))
        quem = f"optical flow (Flow⊥ = {vn} px/quadro)" if e.source == "flow" else "lado da linha"
        self.status_var.set(f"t={e.time_s:.1f} s: ID {e.track_id} → "
                            f"{'ENTRADA' if e.direction == 'entrada' else 'SAÍDA'} "
                            f"x{e.people}, decidido por {quem}.")

    def _on_method_change(self, changed="detector"):
        det, trk = self.det_var.get(), self.trk_var.get()
        if trk == "bytetrack" and det != "yolo":          # combinação inválida: ajusta o outro combo
            if changed == "detector":
                self.trk_var.set("kalman")
                self.status_var.set("MOG2 não tem nota de confiança para o ByteTrack: tracker trocado para kalman.")
            else:
                self.det_var.set("yolo")
                self.status_var.set("ByteTrack precisa do YOLO: detector trocado para yolo.")
        elif det == "yolo":
            self.status_var.set("YOLO (deep learning): ~25 ms por quadro em CPU, contra ~1 ms do MOG2.")
        else:
            self.status_var.set("MOG2 + Kalman: pipeline clássico, ~1 ms por quadro.")

    def _update_lateral(self, e):
        txt = {"esquerda": "← esquerda", "direita": "direita →", "em frente": "↑ em frente"}[e.lateral]
        iid = self.ev_rows.get(id(e))
        if iid is not None:
            self.tree.set(iid, "lado", txt)
        counts = self.pipe.counter.lateral_counts["entrada"]
        for k, v in self.lat_vars.items():
            v.set(str(counts[k]))
        if e.lateral_deg is not None:
            quem = (f"direção média do flow ({e.lateral_n} vetores)" if e.lateral_source == "direcao"
                    else "direção da trajetória")
            medida = f"{e.lateral_deg:+.0f}°"
        else:
            quem = "optical flow lateral" if e.lateral_source == "flow" else "trajetória"
            medida = f"{e.lateral_px:+.0f} px"
        self.status_var.set(f"ID {e.track_id} ({'ENTRADA' if e.direction == 'entrada' else 'SAÍDA'}) "
                            f"foi para {txt.upper()} — {quem}: {medida}.")

    def finish(self, reason, show_dialog=True):
        if not self.running:
            return
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.writer is not None:
            self.writer.release()
        for e in self.pipe.finalize():                 # decide o lado de quem ainda estava sendo medido
            self._update_lateral(e)
        out = self.cfg_run["output"]
        os.makedirs(os.path.dirname(out["events_csv"]), exist_ok=True)
        save_events_csv(self.pipe.counter.events, out["events_csv"])
        busy = sum(self.pipe.timing.values())          # FPS do pipeline, sem exibição/espera
        summary = build_summary(self.pipe, portable_path(self.src), self.frames_read, busy, (self.W, self.H))
        summary["origem"] = "interface"
        with open(out["summary_json"], "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        self._set_editing(True)

        files = [out["events_csv"], out["summary_json"]] + ([out["video"]] if self.writer else [])
        self.writer = None
        self.status_var.set(f"Terminado ({reason}, {self.pipe.method_label}). "
                            f"Resultados em {os.path.relpath(out['events_csv'], RAIZ)} e afins.")
        if show_dialog:
            s = summary
            messagebox.showinfo("Resultado", (
                f"Entradas: {s['entradas']}\nSaídas: {s['saidas']}\nNo prédio: {s['ocupacao_estimada']}\n"
                f"Quem entrou foi para: esquerda {s['lado_apos_cruzar']['entrada']['esquerda']}, "
                f"em frente {s['lado_apos_cruzar']['entrada']['em frente']}, "
                f"direita {s['lado_apos_cruzar']['entrada']['direita']}\n\n"
                f"Eventos: {s['eventos']} ({s['eventos_decididos_pelo_flow']} decididos pelo optical flow, "
                f"{s['eventos_em_conflito_com_flow']} em que flow e geometria discordaram)\n"
                f"Método: {self.pipe.method_label} · pipeline: {s['fps_processamento']} FPS\n\nArquivos:\n" +
                "\n".join(os.path.relpath(p, RAIZ) for p in files)))
        if self.is_cam:
            self._start_preview()
        else:
            self.slider.set(self.calib_idx)
            self.on_seek(self.calib_idx)

    def on_close(self):
        if self.running:
            self.finish("janela fechada", show_dialog=False)
        self._stop_preview()
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="Interface do contador de fluxo de pessoas")
    ap.add_argument("--video", help="caminho do vídeo ou índice da webcam (0)")
    ap.add_argument("--config", help="YAML com linha/ROI/parâmetros (ex.: config_people_detection.yaml)")
    args = ap.parse_args()

    root = tk.Tk()
    app = App(root)
    if args.config:
        cfg = load_cfg(resolve_source(args.config))
        app.open_source(args.video or cfg["video"]["source"], cfg=cfg)
    elif args.video:
        app.open_source(args.video)
    elif os.path.exists(DEFAULT_VIDEO):
        app.open_source(DEFAULT_VIDEO)
    root.mainloop()


if __name__ == "__main__":
    main()
