import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from preparacion import Formato, entrada
from yunet import YuNet, alinear


RESULTADO = Path(__file__).resolve().parent / "resultado"
ARCHIVOS = {
    "Eigenfaces": ("eigen.yml.gz", cv.face.EigenFaceRecognizer_create),
    "Fisherfaces": ("fisher.yml.gz", cv.face.FisherFaceRecognizer_create),
    "LBPH": ("rostros.yml.gz", cv.face.LBPHFaceRecognizer_create),
}


def carpeta_actual(completo=False):
    return RESULTADO / ("completo_cinco" if completo else "mejora_cinco")


def con_rechazo_estricto(modelos, carpeta):
    informe = json.loads((carpeta / "informe.json").read_text(encoding="utf-8"))
    salida = {}
    for titulo, clave in (("Eigenfaces", "eigen"), ("Fisherfaces", "fisher"), ("LBPH", "lbph")):
        obj, lado, limite = modelos[titulo]
        corte = informe["modelos"][clave].get("umbral_estricto")
        if corte is None or not 0 < corte <= limite + 1e-8:
            raise ValueError("Esta comparación no incluye umbrales estrictos válidos.")
        salida[titulo] = (obj, lado, corte)
    return salida


def cargar(carpeta):
    modelos = {}
    informe = carpeta / "informe.json"
    config = json.loads(informe.read_text(encoding="utf-8"))["modelos"] if informe.exists() else {}
    claves = {"Eigenfaces": "eigen", "Fisherfaces": "fisher", "LBPH": "lbph"}
    for nombre, (archivo, crear) in ARCHIVOS.items():
        ruta = carpeta / archivo
        if not ruta.is_file():
            raise ValueError(f"Falta {ruta}. Revisa la carpeta de modelos.")
        modelo = crear()
        modelo.read(str(ruta))
        lado = 100 if nombre == "LBPH" else math.isqrt(modelo.getMean().size)
        parametros = config.get(claves[nombre], {}).get("formato")
        formato = Formato(**parametros) if parametros else Formato(lado)
        if formato.lado != lado:
            raise ValueError(f"Tamaño incompatible en {nombre}. Revisa el informe.")
        modelos[nombre] = modelo, formato, modelo.getThreshold()

        modelo.setThreshold(np.finfo(np.float64).max)
    return modelos


def predecir(recorte, modelos):
    resultados = []
    for metodo, (modelo, formato, umbral) in modelos.items():
        etiqueta, distancia = modelo.predict(entrada(recorte, formato))
        nombre = modelo.getLabelInfo(etiqueta) if etiqueta >= 0 and distancia < umbral else "Desconocido"
        resultados.append((metodo, nombre, float(distancia), umbral))
    return resultados


def analizar(imagen, detector, modelos, *, reintentar=True):
    caras = list(detector.detectar(imagen))
    if not caras and reintentar:

        caras = list(detector.detectar(imagen, max_lado=1280, minimo=.075))
    resultados = []
    for caja, puntos in caras:
        preds = predecir(alinear(imagen, puntos), modelos)
        resultados.append((caja, preds))
    return resultados
