import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np


NOMBRE = "face_detection_yunet_2023mar.onnx"
URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + NOMBRE
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

GUIA = np.array([[31, 36], [69, 36], [50, 56], [35, 76], [65, 76]], dtype=np.float64)


def modelo_local(carpeta: Path):
    ruta = carpeta / NOMBRE
    if ruta.exists():
        datos = ruta.read_bytes()
    else:
        print("Descargando el detector YuNet de OpenCV por primera vez...", flush=True)
        with urlopen(URL, timeout=30) as resp:
            datos = resp.read(300000)
    if hashlib.sha256(datos).hexdigest() != SHA256:
        raise ValueError(f"No se pudo verificar el detector YuNet. Revisa {ruta}.")
    if not ruta.exists():
        carpeta.mkdir(exist_ok=True, parents=True)
        ruta.write_bytes(datos)
    return ruta


def alinear(frame, puntos):

    centro = puntos.mean(axis=0)
    base = puntos - centro
    destino = GUIA - GUIA.mean(axis=0)
    norma = np.sum(base * base)
    if norma < 1:
        raise ValueError("Puntos de referencia degenerados.")
    a = np.sum(base * destino) / norma
    b = (base[:, 0] @ destino[:, 1] - base[:, 1] @ destino[:, 0]) / norma
    rotacion = np.array([[a, -b], [b, a]])
    transformacion = np.column_stack((rotacion, GUIA.mean(axis=0) - rotacion @ centro))
    cara = cv.warpAffine(frame, transformacion, (100, 100), borderMode=cv.BORDER_REPLICATE)
    return cv.equalizeHist(cv.cvtColor(cara, cv.COLOR_BGR2GRAY))


class YuNet:
    def __init__(self, carpeta):
        ruta = modelo_local(carpeta)
        self.red = cv.FaceDetectorYN.create(str(ruta), "", (640, 360), 0.8, 0.3, 5000)

    def detectar(self, frame, *, max_lado=640, minimo=.15):
        alto, ancho = frame.shape[:2]
        factor = min(1., max_lado / max(alto, ancho))
        tam = (round(ancho * factor), round(alto * factor))
        imagen = cv.resize(frame, tam) if factor < 1 else frame
        self.red.setInputSize(tam)
        _, caras = self.red.detect(imagen)
        if caras is None:
            return
        for cara in caras:

            if cara[3] < minimo * min(tam):
                continue
            xy = cara[:14].reshape(-1, 2) * (ancho / tam[0], alto / tam[1])
            (x, y), (w, h) = xy[:2]
            caja = (max(0, round(x)), max(0, round(y)), round(w), round(h))
            yield caja, xy[2:]

    def regiones(self, frame, *, max_lado=640, minimo=.15):
        for caja, puntos in self.detectar(frame, max_lado=max_lado, minimo=minimo):
            yield caja, alinear(frame, puntos)
