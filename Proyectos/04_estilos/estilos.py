import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np

URL = "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/style_transfer/fast_neural_style/model/"
MODELOS = {
    "Mosaico": ("mosaic-9.onnx", "fa646dedade881243f8d5a2ceb7de2b93675b21fc24f7482894ac4851a9a0a47"),
    "Candy": ("candy-9.onnx", "9d11a3529d1e547da6ae07201d93484dbab2ec0a3614535752c8f40f0fe2968a"),
}


def carpeta_pesos():

    if os.getenv("ESTILOS_CACHE"):
        return Path(os.environ["ESTILOS_CACHE"])
    local = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    return local / "salidas" / "modelos"


def cargar_red(estilo):
    archivo, huella = MODELOS[estilo]
    ruta = carpeta_pesos() / archivo
    datos = ruta.read_bytes() if ruta.is_file() else b""
    if hashlib.sha256(datos).hexdigest() != huella:
        try:
            with urlopen(URL + archivo, timeout=60) as respuesta:
                datos = respuesta.read(6_728_030)
        except OSError as error:
            raise ValueError("Falta el modelo. Revisa Internet y vuelve a generar.") from error
        if hashlib.sha256(datos).hexdigest() != huella:
            raise ValueError("El modelo descargado no coincide con la fuente. Reintenta.")
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(datos)
    return cv.dnn.readNetFromONNX(np.frombuffer(datos, dtype=np.uint8))


def leer(datos):
    imagen = cv.imdecode(np.frombuffer(datos, np.uint8), cv.IMREAD_COLOR)
    if imagen is None:
        raise ValueError("Elige una foto válida en formato JPG, PNG o WEBP.")
    return imagen


def ajustar(imagen, lado=640):

    alto, ancho = imagen.shape[:2]
    escala = min(1., lado / max(alto, ancho))
    tam = (round(ancho*escala), round(alto*escala))
    if min(tam) < 32:
        raise ValueError("Elige una foto de al menos 32 píxeles por lado y menos alargada.")
    return cv.resize(imagen, tam, interpolation=cv.INTER_AREA) if escala < 1 else imagen


def transformar(imagen, estilo):
    imagen = ajustar(imagen)
    alto, ancho = imagen.shape[:2]
    borde = cv.copyMakeBorder(imagen, 0, -alto % 4, 0, -ancho % 4, cv.BORDER_REFLECT_101)
    red = cargar_red(estilo)

    red.setInput(cv.dnn.blobFromImage(borde, swapRB=True))
    salida = red.forward()[0].transpose(1, 2, 0)[:alto, :ancho]
    if salida.shape != imagen.shape or not np.isfinite(salida).all():
        raise ValueError("La red produjo una salida inválida.")
    return cv.cvtColor(np.clip(salida, 0, 255).astype(np.uint8), cv.COLOR_RGB2BGR)
