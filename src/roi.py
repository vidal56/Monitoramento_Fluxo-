"""ROI: recorta e reduz o frame antes de qualquer processamento.

Em um embarcado, processar só a região da porta (e em resolução menor)
é a otimização mais barata e eficaz: o custo cai com a área processada.
"""
import cv2


class ROI:
    def __init__(self, x, y, w, h, scale, frame_shape):
        H, W = frame_shape[:2]
        # garante que o ROI cabe dentro do frame
        self.x = max(0, int(x))
        self.y = max(0, int(y))
        self.w = min(int(w), W - self.x)
        self.h = min(int(h), H - self.y)
        self.scale = float(scale)
        self.size_small = (int(self.w * self.scale), int(self.h * self.scale))

    def prepare(self, frame):
        """Retorna (small_bgr, small_gray) do ROI já reduzido."""
        crop = frame[self.y:self.y + self.h, self.x:self.x + self.w]
        small = cv2.resize(crop, self.size_small, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small, gray

    # conversões de coordenadas -------------------------------------------
    def small_to_frame(self, px, py):
        return px / self.scale + self.x, py / self.scale + self.y

    def frame_to_small(self, px, py):
        return (px - self.x) * self.scale, (py - self.y) * self.scale

    def draw(self, img, color=(0, 255, 255)):
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), color, 1)
