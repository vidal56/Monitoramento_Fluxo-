"""Contagem por linha virtual + ocupação (pessoas no prédio) + para que lado a pessoa foi.

O cruzamento é detectado quando o PONTO DE REFERÊNCIA de um track troca de lado da linha
(com zona morta). `line.anchor` escolhe o ponto: "center" (padrão), o centro da caixa; ou
"feet", o meio da base da caixa (onde a pessoa pisa), melhor quando a linha é desenhada no
chão perto da câmera e a caixa da pessoa é cortada pela borda da imagem ao sair. O SENTIDO do evento (entrada ou saída) pode vir de duas fontes,
escolhidas em `line.direction_source`:

  "flow"      (padrão) o optical flow decide: a projeção do vetor de movimento
              (Lucas-Kanade, mediana dos pontos sobre a pessoa) na normal da linha
              diz para que lado a pessoa está indo. Como o flow é medido nos pixels
              da própria pessoa, ele não depende de o tracker ter mantido o ID certo.
              Sem flow suficiente, cai para a geometria (coluna `fonte` = geometria).
  "geometry"  o sentido vem só do lado de origem/destino do centroide; o flow
              serve apenas de confirmação.

Nos dois modos, `flow_confirma` diz se flow e geometria concordam
(True / False / None = sem flow suficiente), e cada track conta no máximo uma
vez por sentido (evita contar a tremida de quem fica parado sobre a linha).

PARA ONDE FOI (esquerda / direita / em frente)
O eixo esquerda-direita é o DE QUEM ESTÁ ANDANDO: a "frente" é o sentido do cruzamento e
a direita é a frente girada 90°. Para quem se afasta da câmera, a esquerda da pessoa é a
esquerda da imagem; para quem vem na direção da câmera, é o contrário. Se num quadro o
track não foi detectado (oclusão, blob fragmentado), usa-se o flow do track detectado
mais próximo, dentro de um raio do tamanho da própria pessoa. Dois métodos
(`line.lateral_method`):

  "direcao" (padrão) só a DIREÇÃO do movimento importa, não a intensidade. A cada quadro
            após o cruzamento, o vetor de flow vira um vetor unitário (v / |v|; vetores
            com |v| < min_flow são ignorados, pois a direção de quem está parado é ruído).
            Os unitários são acumulados ATÉ A PESSOA SUMIR (o tracker desistir do track).
            Se antes disso ela VOLTAR em direção à linha (perder mais de `lateral_back_frac`
            = 25% da maior distância que chegou a ter da linha), a decisão usa a média do
            momento em que ela esteve mais longe, sem o trecho de volta.
            Aí calcula-se a direção média (média dos unitários) e o seu ângulo em
            relação à frente:  ângulo > +lateral_min_deg -> "direita";
            < -lateral_min_deg -> "esquerda"; senão "em frente".
  "soma"    soma a componente lateral do flow (px), com intensidade, do histórico de
            aproximação até `lateral_window_s` segundos depois do cruzamento:
            soma > +lateral_min_px -> "direita"; < -lateral_min_px -> "esquerda".

Sem flow suficiente (menos de 3 vetores), usa o deslocamento do centroide
(coluna `lado_fonte` = trajetoria).
"""
from dataclasses import dataclass

import numpy as np

LADOS = ("esquerda", "em frente", "direita")


@dataclass
class Event:
    frame: int
    time_s: float
    track_id: int
    direction: str       # "entrada" | "saida"
    people: int          # nº de pessoas contadas (>1 se blob de grupo)
    flow_ok: object      # True / False / None: flow e geometria concordam?
    source: str = "geometria"   # quem decidiu o sentido: "flow" | "geometria"
    flow_vn: object = None      # componente do flow na normal da linha (px/frame)
    lateral: object = None      # "esquerda" | "direita" | "em frente" | None (ainda medindo)
    lateral_px: object = None   # método "soma": deslocamento lateral (px; + = direita)
    lateral_source: object = None   # "direcao" | "flow" (soma) | "trajetoria"
    lateral_deg: object = None  # método "direcao": ângulo da direção média (graus; + = direita)
    lateral_n: object = None    # nº de vetores usados na decisão do lado


class LineCounter:
    def __init__(self, cfg, min_flow=0.3):
        p1, p2 = np.array(cfg["p1"], float), np.array(cfg["p2"], float)
        self.p1 = p1
        self.p2 = p2
        d = p2 - p1
        self.length = float(np.hypot(*d))
        self.u = d / self.length                           # direção da linha
        self.n = np.array([-self.u[1], self.u[0]])         # normal (lado "positivo")
        self.deadband = cfg["deadband"]
        self.in_is_neg_to_pos = (cfg["in_direction"] == "neg_to_pos")
        self.direction_source = cfg.get("direction_source", "flow")
        if self.direction_source not in ("flow", "geometry"):
            raise ValueError("line.direction_source deve ser 'flow' ou 'geometry'")
        self.require_flow = cfg.get("require_flow_agreement", False)
        self.min_flow = min_flow
        self.lateral_method = cfg.get("lateral_method", "direcao")
        if self.lateral_method not in ("direcao", "soma"):
            raise ValueError("line.lateral_method deve ser 'direcao' ou 'soma'")
        self.lateral_window_s = float(cfg.get("lateral_window_s", 2.0))   # só no método "soma"
        self.lateral_min_px = float(cfg.get("lateral_min_px", 40))        # só no método "soma"
        self.lateral_min_deg = float(cfg.get("lateral_min_deg", 20))      # só no método "direcao"
        self.lateral_back_frac = float(cfg.get("lateral_back_frac", 0.25))  # só no método "direcao"
        self.anchor = cfg.get("anchor", "center")
        if self.anchor not in ("feet", "center"):
            raise ValueError("line.anchor deve ser 'feet' ou 'center'")

        self.side = {}               # track_id -> último lado (+1/-1)
        self.pending = {}            # track_id -> cruzamento aguardando confirmação do track
        self.counted = {}            # track_id -> sentidos já contados ({"entrada", "saida"})
        self.watch = {}              # track_id -> medição lateral em andamento
        self.last_event = {}         # track_id -> último evento (para o overlay)
        self.lateral_updates = []    # eventos cujo lado foi decidido no último update
        self.lateral_counts = {d: {lado: 0 for lado in LADOS} for d in ("entrada", "saida")}
        self.n_in = 0
        self.n_out = 0
        self.events = []

    # --------------------------------------------------------------
    def signed_dist(self, pt):
        return float(np.dot(np.array(pt) - self.p1, self.n))

    def anchor_point(self, t):
        """Ponto do track que precisa atravessar a linha: centro da caixa ou pés (base da caixa)."""
        if self.anchor == "center":
            return t.centroid
        x, y, w, h = t.bbox
        return (t.centroid[0], y + h)

    def update(self, tracks, frame_idx, fps, min_hits=1):
        """`tracks` = TODOS os tracks vivos (inclusive os ainda não confirmados).

        O lado da linha é observado desde o 1º frame do track. Se o cruzamento
        ocorrer antes da confirmação (hits < min_hits), o evento fica pendente e
        só é emitido quando o track for confirmado. Assim, um track que nasce
        perto da linha (ex.: após uma oclusão) não perde o cruzamento.
        """
        self.lateral_updates = []
        self._watch_lateral(tracks, fps)

        new_events = []
        for t in tracks:
            if t.time_since_update > 0:
                continue
            confirmed = t.hits >= min_hits
            if confirmed and t.id in self.pending:
                neg_to_pos = self.pending.pop(t.id)
                new_events.append(self._emit(t, neg_to_pos, frame_idx, fps))
            pt = self.anchor_point(t)
            d = self.signed_dist(pt)
            # dentro do segmento da linha (com folga)?
            along = float(np.dot(np.array(pt) - self.p1, self.u)) / self.length
            if not (-0.1 <= along <= 1.1):
                continue

            s = 1 if d > self.deadband else (-1 if d < -self.deadband else 0)
            if s == 0:
                continue                                    # zona morta: ignora
            prev = self.side.get(t.id)
            if prev is None:
                self.side[t.id] = s
                continue
            if s == prev:
                continue

            # --- cruzamento ---
            neg_to_pos = (prev < 0 and s > 0)
            self.side[t.id] = s
            if confirmed:
                new_events.append(self._emit(t, neg_to_pos, frame_idx, fps))
            else:
                self.pending[t.id] = neg_to_pos
        return [e for e in new_events if e]

    def finalize(self):
        """Fim do vídeo: decide o lado de quem ainda estava sendo medido."""
        self.lateral_updates = []
        for tid in list(self.watch):
            self._decide_lateral(tid)
        return self.lateral_updates

    # --------------------------------------------------------------
    def _emit(self, t, neg_to_pos_geom, frame_idx, fps):
        vn = self._flow_normal(t)
        flow_dir = None if vn is None or abs(vn) < self.min_flow else (vn > 0)
        flow_ok = None if flow_dir is None else (flow_dir == neg_to_pos_geom)

        if self.direction_source == "flow" and flow_dir is not None:
            neg_to_pos, source = flow_dir, "flow"
        else:
            if self.require_flow and flow_ok is False:
                return None
            neg_to_pos, source = neg_to_pos_geom, "geometria"

        is_in = (neg_to_pos == self.in_is_neg_to_pos)
        direction = "entrada" if is_in else "saida"
        done = self.counted.setdefault(t.id, set())
        if direction in done:                 # este track já contou neste sentido
            return None
        done.add(direction)

        people = t.n_people
        if is_in:
            self.n_in += people
        else:
            self.n_out += people
        ev = Event(frame_idx, frame_idx / fps, t.id, direction, people, flow_ok,
                   source, None if vn is None else round(vn, 3))
        self.events.append(ev)
        self.last_event[t.id] = ev

        # começa a medir para que lado a pessoa vai depois de cruzar
        if t.id in self.watch:
            self._decide_lateral(t.id)
        heading = self.n if neg_to_pos else -self.n             # sentido em que a pessoa anda
        right = np.array([-heading[1], heading[0]])             # direita de quem anda (y da imagem p/ baixo)
        w = {"event": ev, "heading": heading, "right": right, "frames": 0,
             "start": tuple(t.centroid), "last": tuple(t.centroid)}
        if self.lateral_method == "soma":
            pre = [float(np.dot(v, right)) for v in t.flow_hist]   # movimento lateral na aproximação
            w.update(acc=sum(pre), n_flow=len(pre))
        else:                                                    # "direcao": começa no cruzamento
            w.update(sum_u=np.zeros(2), n_flow=0, side=(1 if neg_to_pos else -1),
                     dmax=0.0, snap_u=np.zeros(2), snap_n=0, returned=False)
        self.watch[t.id] = w
        return ev

    def _watch_lateral(self, tracks, fps):
        alive = {t.id: t for t in tracks}
        window = max(1, int(round(self.lateral_window_s * fps)))
        for tid in list(self.watch):
            w = self.watch[tid]
            t = alive.get(tid)
            if t is None:                                       # track sumiu: decide com o que tem
                self._decide_lateral(tid)
                continue
            src = t if t.time_since_update == 0 else self._nearest_detected(t, tracks)
            if src is not None:
                w["frames"] += 1
                w["last"] = tuple(src.centroid)
                if src.flow is not None:
                    if self.lateral_method == "soma":
                        w["acc"] += float(np.dot(src.flow, w["right"]))   # px/quadro somados = px
                        w["n_flow"] += 1
                    else:
                        v = np.asarray(src.flow, float)
                        mag = float(np.hypot(*v))
                        if mag >= self.min_flow:                      # parado: direção é ruído
                            w["sum_u"] += v / mag                     # só a direção (vetor unitário)
                            w["n_flow"] += 1
            if self.lateral_method == "direcao":
                depth = w["side"] * self.signed_dist(self.anchor_point(t))   # quão longe da linha, do lado de dentro
                if depth >= w["dmax"]:                                # mais longe até agora: guarda a média
                    w["dmax"], w["snap_u"], w["snap_n"] = depth, w["sum_u"].copy(), w["n_flow"]
                elif w["dmax"] > 4 * self.deadband and depth < (1 - self.lateral_back_frac) * w["dmax"]:
                    w["returned"] = True                              # voltou em direção à linha
                    self._decide_lateral(tid)
                    continue
            # "soma" decide ao fim da janela; "direcao" só quando o track some (ou no fim do vídeo)
            if self.lateral_method == "soma" and w["frames"] >= window:
                self._decide_lateral(tid)

    def _nearest_detected(self, t, tracks):
        """Track detectado neste quadro mais perto da posição prevista de `t` (raio = tamanho da pessoa)."""
        radius = max(t.bbox[2], t.bbox[3])
        best, best_d = None, radius
        for o in tracks:
            if o.id == t.id or o.time_since_update > 0 or o.id in self.watch:
                continue
            d = float(np.hypot(o.centroid[0] - t.centroid[0], o.centroid[1] - t.centroid[1]))
            if d <= best_d:
                best, best_d = o, d
        return best

    def _decide_lateral(self, tid):
        w = self.watch.pop(tid)
        ev = w["event"]
        disp = np.subtract(w["last"], w["start"])               # deslocamento do centroide
        if self.lateral_method == "soma":
            if w["n_flow"] >= 3:
                px, src = w["acc"], "flow"
            else:                                               # sem flow: usa a trajetória
                px, src = float(np.dot(disp, w["right"])), "trajetoria"
            lado = "em frente" if abs(px) < self.lateral_min_px else ("direita" if px > 0 else "esquerda")
            ev.lateral_px = round(px, 1)
        else:
            if w.get("returned"):                               # voltou: usa a média do ponto mais longe
                w["sum_u"], w["n_flow"] = w["snap_u"], w["snap_n"]
            if w["n_flow"] >= 3:
                d, src = w["sum_u"] / w["n_flow"], "direcao"    # direção média (média dos unitários)
            else:                                               # sem flow: direção da trajetória
                d, src = disp, "trajetoria"
            if float(np.hypot(*d)) < 1e-6:
                ang = 0.0
            else:                                               # ângulo em relação à frente de quem anda
                ang = float(np.degrees(np.arctan2(np.dot(d, w["right"]), np.dot(d, w["heading"]))))
            lado = "em frente" if abs(ang) < self.lateral_min_deg else ("direita" if ang > 0 else "esquerda")
            ev.lateral_deg = round(ang, 1)
        ev.lateral, ev.lateral_source, ev.lateral_n = lado, src, w["n_flow"]
        self.lateral_counts[ev.direction][lado] += ev.people
        self.lateral_updates.append(ev)

    def _flow_normal(self, track):
        """Componente do flow médio recente na normal da linha (px/frame), ou None."""
        if len(track.flow_hist) == 0:
            return None
        v = np.mean(list(track.flow_hist)[-8:], axis=0)
        return float(np.dot(v, self.n))

    @property
    def occupancy(self):
        return max(0, self.n_in - self.n_out)
