import math
import csv
import hashlib
import re
from pathlib import Path

import cv2 as cv
import numpy as np


BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset"
SALIDA = BASE / "resultado"
MODELO = "rostros.yml.gz"
UMBRALES = {"eigen": 2800., "fisher": 500., "lbph": 70.}
TITULOS = {"eigen": "Eigenfaces", "fisher": "Fisherfaces", "lbph": "LBPH"}
ARCHIVOS = {"eigen": "eigen.yml.gz", "fisher": "fisher.yml.gz", "lbph": MODELO}
CUPO = {"entrenamiento": 800, "prueba": 200}
DESCONOCIDO = "Desconocido"


def personas():
    if not DATASET.exists():
        return []
    return sorted(d.name for d in DATASET.iterdir() if d.is_dir())


def imagenes(nombre, grupo):
    return sorted((DATASET / nombre / grupo).glob("*.png"))


def estado():
    nombres = personas()
    print(f"Personas: {len(nombres)}/5")
    for nombre in nombres:
        print(nombre, " | ".join(f"{g}: {len(imagenes(nombre, g))}/{n}" for g, n in CUPO.items()))


def validar_nombre(nombre):
    if (not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", nombre)
            or nombre == DESCONOCIDO.lower()
            or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", nombre)):
        raise ValueError("Usa un alias como persona_1, en minúsculas y sin espacios.")
    if nombre not in personas() and len(personas()) >= 5:
        raise ValueError("Ya hay cinco alias en el dataset. Comprueba el nombre.")


def huella_video(video):
    sha = hashlib.sha256()
    with video.open("rb") as f:
        for bloque in iter(lambda: f.read(1048576), b""):
            sha.update(bloque)
    return sha.hexdigest()


def asociar_video(video, destino):
    huella = huella_video(video)
    archivo = DATASET / f"video_{huella}.txt"
    etiqueta = destino.relative_to(DATASET).as_posix()
    if archivo.exists() and archivo.read_text(encoding="utf-8") != etiqueta:
        raise ValueError("Este video ya pertenece a otra persona o grupo. Usa una grabación independiente.")
    archivo.write_text(etiqueta, encoding="utf-8")

def leer(archivo):
    roi = cv.imdecode(np.fromfile(archivo, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
    if roi is None or roi.shape != (100, 100):
        raise ValueError(f"Recorte inválido: {archivo}")
    return roi


def clasico(metodo, limite):
    if metodo == "eigen":
        return cv.face.EigenFaceRecognizer_create(0, limite)
    if metodo == "fisher":
        return cv.face.FisherFaceRecognizer_create(0, limite)
    if metodo == "lbph":
        return cv.face.LBPHFaceRecognizer_create(threshold=limite)
    raise ValueError(f"Método inválido: {metodo}")


def cargar(metodo, carpeta=None):
    ruta = (carpeta or SALIDA) / ARCHIVOS[metodo]
    if not ruta.is_file():
        raise ValueError(f"Falta {TITULOS[metodo]}. Ejecuta comparar.py.")
    modelo = clasico(metodo, UMBRALES[metodo])
    modelo.read(str(ruta))
    lado = 100 if metodo == "lbph" else math.isqrt(modelo.getMean().size)
    limite = modelo.getThreshold()

    modelo.setThreshold(np.finfo(np.float64).max)
    return modelo, lado, limite


def leer_lotes(alias):
    carpeta = DATASET / alias
    with (carpeta / "origen.csv").open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    lotes = {}
    vistos = set()
    for grupo, cantidad in CUPO.items():
        registros = [x for x in filas if x["grupo"] == grupo]
        existentes = {p.name for p in imagenes(alias, grupo)}
        if len(registros) != cantidad or {x["archivo"] for x in registros} != existentes:
            raise ValueError(f"Los archivos de {grupo} no coinciden con origen.csv.")
        recortes = []
        for x in registros:
            roi = leer(carpeta / grupo / x["archivo"])
            clave = hashlib.sha256(roi.tobytes()).hexdigest()
            if clave in vistos or x["archivo"] != clave + ".png":
                raise ValueError("Hay imágenes repetidas o modificadas. Revisa origen.csv.")
            vistos.add(clave)
            recortes.append(roi)
        lotes[grupo] = registros, recortes
    train, caras = lotes["entrenamiento"]
    test, prueba = lotes["prueba"]
    for campo in ("sesion", "video"):
        if {x[campo] for x in train} & {x[campo] for x in test}:
            raise ValueError("Hay material de prueba en entrenamiento.")
    sesiones = np.array([x["sesion"] for x in train])
    if len(np.unique(sesiones)) < 2:
        raise ValueError("La calibración requiere al menos dos sesiones de entrenamiento.")

    return caras, sesiones, prueba, test, train
