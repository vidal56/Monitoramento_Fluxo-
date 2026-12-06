"""Contagem por linha virtual + ocupação (pessoas no prédio).

Um evento é registrado quando o centroide de um track troca de lado da linha.
O sentido geométrico (neg->pos ou pos->neg) define ENTRADA ou SAÍDA.
O optical flow serve de confirmação independente: se o vetor de movimento
concorda com o sentido do cruzamento, o evento é marcado como confirmado.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Event:
    frame: int
    time_s: float
    track_id: int
    direction: str       # "entrada" | "saida"
    people: int          # nº de pessoas contadas (>1 se blob de grupo)
    flow_ok: object      # True / False / None (sem flow suficiente)


class LineCounter:
    def __init__(self, cfg, min_flow=0.3):
        p1, p2 = np.array(cfg["p1"], float), np.array(cfg["p2"], float)
        self.p1 = p1
        d = p2 - p1
        self.length = float(np.hypot(*d))
        self.u = d / self.length                           # direção da linha
        self.n = np.array([-self.u[1], self.u[0]])         # normal (lado "positivo")
        self.deadband = cfg["deadband"]
        self.in_is_neg_to_pos = (cfg["in_direction"] == "neg_to_pos")
        self.require_flow = cfg.get("require_flow_agreement", False)
        self.min_flow = min_flow
        self.p2 = p2

        self.side = {}               # track_id -> último lado (+1/-1)
        self.origin = {}             # track_id -> lado de origem
        self.pending = {}            # track_id -> cruzamento aguardando confirmação do track
        self.n_in = 0
        self.n_out = 0
        self.events = []

    # --------------------------------------------------------------
    def signed_dist(self, pt):
        return float(np.dot(np.array(pt) - self.p1, self.n))

    def update(self, tracks, frame_idx, fps, min_hits=1):
        """`tracks` = TODOS os tracks vivos (inclusive os ainda não confirmados).

        O lado da linha é observado desde o 1º frame do track. Se o cruzamento
        ocorrer antes da confirmação (hits < min_hits), o evento fica pendente e
        só é emitido quando o track for confirmado. Assim, um track que nasce
        perto da linha (ex.: após uma oclusão) não perde o cruzamento.
        """
        new_events = []
        for t in tracks:
            if t.time_since_update > 0:
                continue
            confirmed = t.hits >= min_hits
            if confirmed and t.id in self.pending:
                neg_to_pos = self.pending.pop(t.id)
                new_events.append(self._emit(t, neg_to_pos, frame_idx, fps))
            d = self.signed_dist(t.centroid)
            # dentro do segmento da linha (com folga)?
            along = float(np.dot(np.array(t.centroid) - self.p1, self.u)) / self.length
            if not (-0.1 <= along <= 1.1):
                continue

            s = 1 if d > self.deadband else (-1 if d < -self.deadband else 0)
            if s == 0:
                continue                                    # zona morta: ignora
            prev = self.side.get(t.id)
            if prev is None:
                self.side[t.id] = s
                self.origin[t.id] = s
                continue
            if s == prev:
                continue

            # --- cruzamento ---
            neg_to_pos = (prev < 0 and s > 0)
            self.side[t.id] = s
            if confirmed:
                ev = self._emit(t, neg_to_pos, frame_idx, fps)
                if ev:
                    new_events.append(ev)
            else:
                self.pending[t.id] = neg_to_pos
        return [e for e in new_events if e]

    def _emit(self, t, neg_to_pos, frame_idx, fps):
        flow_ok = self._flow_agrees(t, neg_to_pos)
        if self.require_flow and flow_ok is False:
            return None
        is_in = (neg_to_pos == self.in_is_neg_to_pos)
        people = t.n_people
        if is_in:
            self.n_in += people
        else:
            self.n_out += people
        ev = Event(frame_idx, frame_idx / fps, t.id,
                   "entrada" if is_in else "saida", people, flow_ok)
        self.events.append(ev)
        return ev

    def _flow_agrees(self, track, neg_to_pos):
        """Compara o vetor de flow médio com o sentido do cruzamento."""
        if len(track.flow_hist) == 0:
            return None
        v = np.mean(list(track.flow_hist)[-8:], axis=0)
        vn = float(np.dot(v, self.n))
        if abs(vn) < self.min_flow:
            return None
        return (vn > 0) == neg_to_pos

    @property
    def occupancy(self):
        return max(0, self.n_in - self.n_out)
