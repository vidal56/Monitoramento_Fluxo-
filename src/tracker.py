"""Tracking: Kalman filter (constant velocity) + Hungarian algorithm.

(`tracker.type: kalman`, padrão.) Há também o ByteTrackTracker, que só adapta os IDs
do ByteTrack do Ultralytics (`tracker.type: bytetrack`, exige detector YOLO).

Cada pessoa vira um Track com ID persistente. A cada frame:
  1. o Kalman prevê onde cada track estará;
  2. o Hungarian algorithm associa previsões <-> detecções (menor custo total);
  3. detecções sem track viram tracks novos; tracks sem detecção "envelhecem".
"""
from collections import deque

import cv2
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:      # embarcado sem scipy: usa matching guloso
    HAS_SCIPY = False


def _make_kalman(cx, cy):
    kf = cv2.KalmanFilter(4, 2)                       # estado [x, y, vx, vy]
    kf.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.diag([1, 1, 4, 4]).astype(np.float32)
    kf.measurementNoiseCov = np.diag([6, 6]).astype(np.float32)
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 10
    kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
    return kf


class Track:
    def __init__(self, track_id, det):
        self.id = track_id
        self.kf = _make_kalman(*det.centroid)
        self.bbox = det.bbox
        self.centroid = tuple(det.centroid)
        self.hits = 1
        self.time_since_update = 0
        self.history = deque(maxlen=60)               # trajetória (centroides)
        self.history.append(self.centroid)
        self.n_hist = deque([det.n_est], maxlen=15)   # estimativas de nº de pessoas
        self.flow = None                              # (vx, vy) px/frame (optical flow)
        self.flow_hist = deque(maxlen=10)

    # --------------------------------------------------------------
    def predict(self):
        p = self.kf.predict()
        self.centroid = (float(p[0, 0]), float(p[1, 0]))
        self.time_since_update += 1
        return self.centroid

    def update(self, det):
        self.kf.correct(np.array([[det.centroid[0]], [det.centroid[1]]], np.float32))
        st = self.kf.statePost
        self.centroid = (float(st[0, 0]), float(st[1, 0]))
        # suaviza a bbox para o overlay não tremer
        self.bbox = tuple(0.6 * np.array(det.bbox) + 0.4 * np.array(self.bbox))
        self.n_hist.append(det.n_est)
        self.hits += 1
        self.time_since_update = 0
        self.history.append(self.centroid)

    @property
    def velocity_kf(self):
        st = self.kf.statePost
        return float(st[2, 0]), float(st[3, 0])

    @property
    def n_people(self):
        return max(1, int(round(float(np.median(self.n_hist)))))


class Tracker:
    def __init__(self, cfg):
        self.max_dist = cfg["max_dist"]
        self.max_age = cfg["max_age"]
        self.min_hits = cfg["min_hits"]
        self.tracks = []
        self._next_id = 1

    def update(self, detections):
        for t in self.tracks:
            t.predict()

        matches, unmatched_t, unmatched_d = self._associate(detections)

        for ti, di in matches:
            self.tracks[ti].update(detections[di])
        for di in unmatched_d:
            self.tracks.append(Track(self._next_id, detections[di]))
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return self.confirmed()

    def confirmed(self):
        return [t for t in self.tracks if t.hits >= self.min_hits]

    # --------------------------------------------------------------
    def _associate(self, dets):
        T, D = len(self.tracks), len(dets)
        if T == 0 or D == 0:
            return [], list(range(T)), list(range(D))

        cost = np.full((T, D), 1e6, np.float32)
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(dets):
                dist = np.hypot(t.centroid[0] - d.centroid[0], t.centroid[1] - d.centroid[1])
                if dist <= self.max_dist:
                    cost[i, j] = dist / self.max_dist + 0.3 * (1 - _iou(t.bbox, d.bbox))

        if HAS_SCIPY:
            rows, cols = linear_sum_assignment(cost)
            pairs = list(zip(rows, cols))
        else:                                          # fallback guloso
            pairs, used_r, used_c = [], set(), set()
            for flat in np.argsort(cost, axis=None):
                r, c = divmod(int(flat), D)
                if cost[r, c] >= 1e6:
                    break
                if r in used_r or c in used_c:
                    continue
                pairs.append((r, c)); used_r.add(r); used_c.add(c)

        matches = [(r, c) for r, c in pairs if cost[r, c] < 1e6]
        m_t = {r for r, _ in matches}
        m_d = {c for _, c in matches}
        return (matches,
                [i for i in range(T) if i not in m_t],
                [j for j in range(D) if j not in m_d])


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# ByteTrack (Ultralytics): o ID vem pronto do detector YOLO; aqui só adaptamos
# para a mesma interface que o optical flow, o contador e o overlay usam.
# ---------------------------------------------------------------------------
class ExternalTrack:
    """Track cujo ID vem de fora (ByteTrack). Mesmos atributos do Track."""

    def __init__(self, track_id, det):
        self.id = track_id
        self.bbox = det.bbox
        self.centroid = tuple(det.centroid)
        self.hits = 1
        self.time_since_update = 0
        self.history = deque([self.centroid], maxlen=60)
        self.n_hist = deque([det.n_est], maxlen=15)
        self.flow = None
        self.flow_hist = deque(maxlen=10)
        self._meas = self.centroid          # última posição medida
        self._vel = (0.0, 0.0)              # px/quadro, para seguir quando não há detecção

    def predict(self):
        self.centroid = (self.centroid[0] + self._vel[0], self.centroid[1] + self._vel[1])
        self.time_since_update += 1
        return self.centroid

    def update(self, det):
        c = tuple(det.centroid)
        k = max(1, self.time_since_update)  # quadros desde a última medida
        self._vel = ((c[0] - self._meas[0]) / k, (c[1] - self._meas[1]) / k)
        self._meas = self.centroid = c
        self.bbox = det.bbox
        self.n_hist.append(det.n_est)
        self.hits += 1
        self.time_since_update = 0
        self.history.append(c)

    @property
    def n_people(self):
        return max(1, int(round(float(np.median(self.n_hist)))))


class ByteTrackTracker:
    def __init__(self, cfg):
        self.max_age = cfg["max_age"]
        self.min_hits = cfg["min_hits"]
        self.tracks = []

    def update(self, detections):
        for t in self.tracks:
            t.predict()
        by_id = {t.id: t for t in self.tracks}
        for d in detections:
            if d.track_id is None:
                continue
            t = by_id.get(d.track_id)
            if t is None:
                t = ExternalTrack(d.track_id, d)
                self.tracks.append(t)
                by_id[d.track_id] = t
            else:
                t.update(d)
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return self.confirmed()

    def confirmed(self):
        return [t for t in self.tracks if t.hits >= self.min_hits]
