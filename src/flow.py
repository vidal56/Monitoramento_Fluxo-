"""Optical flow esparso (Lucas-Kanade piramidal) para estimar o sentido do movimento.

Para cada track:
  1. escolhe pontos Shi-Tomasi dentro da bbox, só onde há foreground (a pessoa,
     não o fundo parado, que teria flow ~0);
  2. segue esses pontos do frame anterior ao atual com Lucas-Kanade;
  3. usa a MEDIANA dos vetores (robusta a outliers) como movimento da pessoa.

Esparso é bem mais barato que dense (Farnebäck): custo proporcional ao nº de
pessoas, não ao tamanho da imagem. Ideal para embarcado.
"""
import cv2
import numpy as np


class FlowEstimator:
    def __init__(self, roi, cfg):
        self.roi = roi
        self.cfg = cfg
        self.prev_gray = None
        self.prev_fg = None
        self.box_fallback = False   # True com YOLO: sem pontos na máscara, usa a caixa inteira
        w = cfg["win_size"]
        self.lk_params = dict(
            winSize=(w, w), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def update(self, gray_small, fg_mask_small, tracks):
        """Atualiza track.flow (px/frame no frame original) para cada track."""
        if self.prev_gray is not None:
            for t in tracks:
                self._track_flow(t, gray_small)
        self.prev_gray = gray_small
        self.prev_fg = fg_mask_small

    # --------------------------------------------------------------
    def _features(self, mask):
        c = self.cfg
        return cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=c["max_corners"],
                                       qualityLevel=c["quality"], minDistance=c["min_distance"],
                                       mask=mask)

    def _track_flow(self, track, gray):
        if track.time_since_update > 0:          # sem detecção neste frame
            return
        s, c = self.roi.scale, self.cfg
        x, y, w, h = track.bbox
        x0, y0 = self.roi.frame_to_small(x, y)
        x1, y1 = self.roi.frame_to_small(x + w, y + h)
        H, W = gray.shape
        x0, y0 = int(max(0, x0)), int(max(0, y0))
        x1, y1 = int(min(W, x1)), int(min(H, y1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return

        box = np.zeros_like(gray)
        box[y0:y1, x0:x1] = 255
        mask = box
        if self.prev_fg is not None:
            mask = cv2.bitwise_and(box, self.prev_fg)    # só pontos sobre a pessoa

        p0 = self._features(mask)
        if (p0 is None or len(p0) < c["min_features"]) and self.box_fallback and mask is not box:
            p0 = self._features(box)                     # YOLO viu a pessoa, mas o MOG2 não
        if p0 is None or len(p0) < c["min_features"]:
            return

        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk_params)
        if p1 is None:
            return
        ok = st.reshape(-1) == 1
        if ok.sum() < c["min_features"]:
            return

        v = (p1[ok] - p0[ok]).reshape(-1, 2) / s         # volta p/ px do frame original
        med = np.median(v, axis=0)
        if track.flow is None:
            track.flow = (float(med[0]), float(med[1]))
        else:                                            # EMA
            a = c["smoothing"]
            track.flow = (a * med[0] + (1 - a) * track.flow[0],
                          a * med[1] + (1 - a) * track.flow[1])
        track.flow_hist.append(track.flow)
