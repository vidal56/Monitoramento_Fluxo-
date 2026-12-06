"""Detecção de pessoas por background subtraction (MOG2) + morphology + contours.

Técnica clássica, sem deep learning: o MOG2 modela cada pixel do fundo como
uma mistura de gaussianas; o que foge do modelo é "foreground" (pessoa).
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple          # (x, y, w, h) no frame original
    centroid: tuple      # (cx, cy) no frame original
    area: float          # px² no frame original
    n_est: int = 1       # estimativa de quantas pessoas há no blob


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
        self.fg_mask = None                      # máscara (escala reduzida) p/ o flow

    def detect(self, small_bgr):
        s = self.roi.scale
        blur = cv2.GaussianBlur(small_bgr, (5, 5), 0)
        fg = self.mog.apply(blur, learningRate=self.learning_rate)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)   # tira sombras (127)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)    # remove ruído
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)  # une partes da pessoa
        self.fg_mask = fg

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            area = cv2.contourArea(c) / (s * s)          # volta p/ px² do frame original
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            fx, fy = self.roi.small_to_frame(x, y)
            fw, fh = w / s, h / s
            dets.append(Detection(
                bbox=(fx, fy, fw, fh),
                centroid=(fx + fw / 2, fy + fh / 2),
                area=area,
                n_est=self._estimate_people(area, fw, fh),
            ))
        return dets

    def _estimate_people(self, area, w, h):
        """Estima nº de pessoas em um blob (blobs de pessoas coladas viram 1 só).

        group_method:
          "aspect": usa largura/altura da bbox. Não depende da escala, então
                    funciona com perspectiva (câmera oblíqua). Pessoas lado a
                    lado deixam o blob mais largo que alto.
          "area":   usa a área relativa a 1 pessoa. Boa para câmera vertical sobre
                    a porta, onde a distância câmera-pessoa é ~constante.
          "off":    sempre 1.
        """
        if self.group_method == "off":
            return 1
        if self.group_method == "aspect":
            ratio = w / max(h, 1.0)
            if ratio < self.aspect_trigger:
                return 1
            return max(2, int(round(ratio / self.aspect_single)))
        return self._estimate_by_area(area)

    def _estimate_by_area(self, area):
        """Área de referência adaptativa (EMA) e n = round(area / ref)."""
        if 0.6 * self.ref_area < area < 1.4 * self.ref_area:
            self.ref_area = 0.98 * self.ref_area + 0.02 * area
            return 1
        if area >= 1.6 * self.ref_area:
            return max(2, int(round(area / self.ref_area)))
        return 1
