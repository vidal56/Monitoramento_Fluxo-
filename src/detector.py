"""Detecção de pessoas.

PersonDetector (padrão, `detector.type: mog2`): técnica clássica, sem deep learning.
O MOG2 modela cada pixel do fundo como uma mistura de gaussianas; o que foge do
modelo é "foreground" (pessoa). Morphology + contours viram bounding boxes.

YoloDetector (`detector.type: yolo`): deep learning (Ultralytics YOLO), opção
complementar para COMPARAR com o pipeline clássico.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple          # (x, y, w, h) no frame original
    centroid: tuple      # (cx, cy) no frame original
    area: float          # px² no frame original
    n_est: int = 1       # estimativa de quantas pessoas há no blob
    track_id: object = None   # ID vindo do ByteTrack (só com detector YOLO + tracker bytetrack)


class PersonDetector:
    def __init__(self, roi, cfg):
        self.roi = roi
        self.learning_rate = cfg["learning_rate"]
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=cfg["history"],
            varThreshold=cfg["var_threshold"],
            detectShadows=True,          # sombra vira 127, removida no threshold
        )
        ko, kc = cfg["open_kernel"], cfg["close_kernel"]
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))
        self.min_area = cfg["min_area"]
        self.ref_area = float(cfg["ref_area"])   # área de 1 pessoa (adaptativa)
        self.group_method = cfg.get("group_method", "aspect")   # "aspect" | "area" | "off"
        self.aspect_single = cfg.get("aspect_single", 0.45)     # largura/altura de 1 pessoa
        self.aspect_trigger = cfg.get("aspect_trigger", 0.7)    # acima disso, suspeita de grupo
        # "perspective": largura esperada de 1 pessoa em função da altura dos pés na imagem,
        # aprendida ao vivo por mínimos quadrados (com esquecimento) sobre pessoas isoladas
        self.width_trigger = cfg.get("width_trigger", 1.5)      # blob >= 1,5x a largura esperada = grupo
        self.persp_min_samples = cfg.get("persp_min_samples", 30)
        self._ls = np.zeros(5)          # somas ponderadas: [n, Σy, Σy², Σw, Σy·w]
        self.fg_mask = None                      # máscara (escala reduzida) p/ o flow

    def detect(self, small_bgr, frame=None):
        s = self.roi.scale
        blur = cv2.GaussianBlur(small_bgr, (5, 5), 0)
        fg = self.mog.apply(blur, learningRate=self.learning_rate)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)   # tira sombras (127)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)    # remove ruído
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)  # une partes da pessoa
        self.fg_mask = fg

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        H, W = fg.shape
        for c in contours:
            area = cv2.contourArea(c) / (s * s)          # volta p/ px² do frame original
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            fx, fy = self.roi.small_to_frame(x, y)
            fw, fh = w / s, h / s
            on_border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1   # pessoa cortada pela borda
            dets.append(Detection(
                bbox=(fx, fy, fw, fh),
                centroid=(fx + fw / 2, fy + fh / 2),
                area=area,
                n_est=self._estimate_people(area, fw, fh, fy + fh, on_border),
            ))
        return dets

    def _estimate_people(self, area, w, h, y_feet=0.0, on_border=False):
        """Estima nº de pessoas em um blob (blobs de pessoas coladas viram 1 só).

        group_method:
          "perspective": compara a LARGURA do blob com a largura esperada de uma
                    pessoa na mesma altura da imagem (quem está perto da câmera é
                    mais largo). A relação largura x altura dos pés é aprendida ao
                    vivo com as pessoas isoladas. Não se engana quando o MOG2 perde
                    parte do corpo (ex.: camisa da cor da parede): a altura do blob
                    encolhe, mas a largura não. Até juntar amostras, usa "aspect".
          "aspect": usa largura/altura da bbox. Não depende da escala, então
                    funciona com perspectiva (câmera oblíqua). Pessoas lado a
                    lado deixam o blob mais largo que alto.
          "area":   usa a área relativa a 1 pessoa. Boa para câmera vertical sobre
                    a porta, onde a distância câmera-pessoa é ~constante.
          "off":    sempre 1.
        """
        if self.group_method == "off":
            return 1
        if self.group_method == "perspective":
            ratio_wh = w / max(h, 1.0)
            if not on_border and 0.25 < ratio_wh < 0.6:      # parece 1 pessoa inteira: aprende
                self._learn_width(y_feet, w)
            w_exp = self.expected_width(y_feet)
            if w_exp is not None:
                ratio = w / w_exp
                return 1 if ratio < self.width_trigger else max(2, int(round(ratio)))
            # ainda sem amostras suficientes: cai para "aspect"
        if self.group_method in ("aspect", "perspective"):
            ratio = w / max(h, 1.0)
            if ratio < self.aspect_trigger:
                return 1
            return max(2, int(round(ratio / self.aspect_single)))
        return self._estimate_by_area(area)

    def _learn_width(self, y, w, decay=0.998):
        self._ls = decay * self._ls + np.array([1.0, y, y * y, w, y * w])

    def expected_width(self, y_feet):
        """Largura (px) esperada de 1 pessoa com os pés em `y_feet`, ou None se ainda não aprendeu."""
        n, sy, syy, sw, syw = self._ls
        if n < self.persp_min_samples * 0.5:   # (somas com esquecimento: n efetivo)
            return None
        den = n * syy - sy * sy
        if abs(den) < 1e-6:
            return None
        a = (n * syw - sy * sw) / den
        b = (sw - a * sy) / n
        w = a * y_feet + b
        return w if w > 5 else None

    def _estimate_by_area(self, area):
        """Área de referência adaptativa (EMA) e n = round(area / ref)."""
        if 0.6 * self.ref_area < area < 1.4 * self.ref_area:
            self.ref_area = 0.98 * self.ref_area + 0.02 * area
            return 1
        if area >= 1.6 * self.ref_area:
            return max(2, int(round(area / self.ref_area)))
        return 1


# ---------------------------------------------------------------------------
# Deep learning (opcional, para comparação)
# ---------------------------------------------------------------------------
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _install_bytetrack_paper():
    """Registra no Ultralytics um ByteTrack cuja 2ª associação segue o artigo original.

    No Ultralytics, com `fuse_score: True` (padrão), a 2ª rodada também multiplica o IoU pela
    confiança da detecção: custo = 1 - IoU x confiança, com limiar 0,5. Como a 2ª rodada só recebe
    caixas com confiança < 0,25, o custo nunca fica abaixo de 0,5 e ela NUNCA associa nada.
    No artigo (Zhang et al., ECCV 2022) a 2ª rodada usa só o IoU (custo = 1 - IoU <= 0,5), e é ela
    que mantém o ID de quem está parcialmente escondido. A 1ª rodada continua igual.
    """
    from ultralytics.trackers import track as ul_track
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils import matching

    if getattr(ul_track.TRACKER_MAP["bytetrack"], "paper_second_stage", False):
        return

    class ByteTrackPaper(BYTETracker):
        paper_second_stage = True

        def __init__(self, args):
            super().__init__(args)
            self.n_second_stage = 0          # quantas associações a 2ª rodada fez (vai para o resumo)

        def _second_association(self, strack_pool, u_track, detections_second, activated, refind, lost):
            r_tracked = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
            if r_tracked and detections_second:
                dists = matching.iou_distance(r_tracked, detections_second)      # só IoU, como no artigo
                matches, u_track, _ = matching.linear_assignment(dists, thresh=0.5)
                self._apply_matches(matches, r_tracked, detections_second, activated, refind)
                self.n_second_stage += len(matches)
            else:
                u_track = list(range(len(r_tracked)))
            for it in u_track:
                track = r_tracked[it]
                if track.state != TrackState.Lost:
                    track.mark_lost()
                    lost.append(track)

    ul_track.TRACKER_MAP["bytetrack"] = ByteTrackPaper


class YoloDetector:
    """Detecção de pessoas com YOLO (Ultralytics). Opção para comparar com o MOG2.

    O YOLO diz ONDE há pessoas (caixas, classe 0 = person do COCO). O MOG2 continua
    rodando só para gerar a máscara de movimento usada pelo optical flow (pontos sobre
    a pessoa, não sobre o fundo dentro da caixa).
    Com `tracker.type: bytetrack` o rastreamento é feito pelo próprio Ultralytics
    (model.track) e cada detecção já sai com o ID em `Detection.track_id`.
    """

    def __init__(self, roi, cfg, use_bytetrack=False, bytetrack_cfg="bytetrack.yaml"):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("Para usar detector.type: yolo instale:  "
                               "pip install ultralytics lap") from e
        self.roi = roi
        self.motion = PersonDetector(roi, cfg)          # só para a máscara do optical flow
        path = cfg.get("yolo_model", "modelos/yolo26n.pt")
        if not os.path.isabs(path) and not os.path.exists(path):
            path = os.path.join(RAIZ, path)             # relativo à raiz do projeto
        self.model = YOLO(path)                         # baixa sozinho se for um modelo oficial
        self.conf = float(cfg.get("yolo_conf", 0.35))
        # Com ByteTrack o YOLO precisa entregar também as caixas fracas (0,1-0,25): a 2ª rodada de
        # associação do ByteTrack usa justamente elas para não perder quem está meio escondido.
        # Quem filtra por confiança passa a ser o próprio ByteTrack (track_high/low/new_track_thresh).
        self.track_conf = float(cfg.get("yolo_track_conf", 0.1))
        self.imgsz = int(cfg.get("yolo_imgsz", 640))
        self.device = cfg.get("yolo_device", "cpu")
        self.min_area = cfg.get("min_area", 0)
        self.use_bytetrack = use_bytetrack
        self.bytetrack_cfg = bytetrack_cfg
        if use_bytetrack and cfg.get("bytetrack_paper", True):
            _install_bytetrack_paper()
        self.fg_mask = None

    @property
    def bytetrack_second_stage(self):
        """Nº de associações feitas pela 2ª rodada do ByteTrack (None se não houver ByteTrack)."""
        trackers = getattr(getattr(self.model, "predictor", None), "trackers", None)
        return getattr(trackers[0], "n_second_stage", None) if trackers else None

    def detect(self, small_bgr, frame=None):
        self.motion.detect(small_bgr)
        self.fg_mask = self.motion.fg_mask
        r = self.roi
        crop = frame[r.y:r.y + r.h, r.x:r.x + r.w]      # resolução cheia: o YOLO enxerga melhor
        kw = dict(classes=[0], conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)
        if self.use_bytetrack:
            kw["conf"] = self.track_conf
            res = self.model.track(crop, persist=True, tracker=self.bytetrack_cfg, **kw)[0]
            if res.boxes.id is None:                    # ByteTrack ainda não confirmou ninguém
                return []
            ids = res.boxes.id.int().tolist()
        else:
            res = self.model.predict(crop, **kw)[0]
            ids = [None] * len(res.boxes)
        dets = []
        for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.tolist(), ids):
            fx, fy, fw, fh = x1 + r.x, y1 + r.y, x2 - x1, y2 - y1
            if fw * fh < self.min_area:
                continue
            dets.append(Detection(bbox=(fx, fy, fw, fh), centroid=(fx + fw / 2, fy + fh / 2),
                                  area=fw * fh, n_est=1, track_id=tid))   # YOLO separa as pessoas
        return dets
