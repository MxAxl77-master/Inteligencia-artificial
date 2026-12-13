from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Formato:
    lado: int
    sigma: float = 0
    ruido: float = 8
    suavizado: float = 0
    suavizado_final: float = 0

    def __str__(self):
        return str(self.lado)


def entrada(cara, formato):
    if isinstance(formato, int):
        formato = Formato(formato)
    if formato.sigma:

        x = cara.astype(np.float32)
        if formato.suavizado:
            x = cv.GaussianBlur(x, (5, 5), formato.suavizado)
        alto = x - cv.GaussianBlur(x, (0, 0), formato.sigma)
        varianza = cv.GaussianBlur(alto * alto, (0, 0), formato.sigma)
        normal = alto / np.sqrt(varianza + formato.ruido**2)
        cara = np.clip(normal * 55 + 128, 0, 255).astype(np.uint8)
    if formato.suavizado_final:
        cara = cv.GaussianBlur(cara, (5, 5), formato.suavizado_final)
    lado = formato.lado
    if cara.shape == (lado, lado):
        return cara
    return cv.resize(cara, (lado, lado), interpolation=cv.INTER_AREA)
