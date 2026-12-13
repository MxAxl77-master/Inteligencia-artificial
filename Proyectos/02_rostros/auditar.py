import csv
import hashlib
import json
from collections import Counter

import cv2 as cv
import numpy as np

from foto import cargar, carpeta_actual, predecir
from rostros import leer_lotes


def verificar():
    carpeta = carpeta_actual()
    print("Comprobando", carpeta)
    informe = json.loads((carpeta / "informe.json").read_text(encoding="utf-8"))
    nombres = informe["personas"]
    if len(nombres) != 5 or len(set(nombres)) != len(nombres):
        raise ValueError("Identidades inválidas en el informe.")
    modelos = cargar(carpeta)
    registros = []
    metodos = dict(zip(("Eigenfaces", "Fisherfaces", "LBPH"), ("eigen", "fisher", "lbph")))
    print("Abriendo modelos ya entrenados. No se llama a train().")
    for metodo, (modelo, lado, limite) in modelos.items():
        etiquetas = modelo.getLabels().ravel()
        conteo = Counter(modelo.getLabelInfo(int(i)) for i in etiquetas)
        print(metodo, f"{lado}x{lado}", dict(conteo), f"límite {limite:.4f}")
        if conteo != {nombre: 800 for nombre in nombres}:
            raise ValueError(f"{metodo} tiene etiquetas inconsistentes.")
    matrices = {m: np.zeros((len(nombres), len(nombres)+1), int) for m in modelos}
    vistos, archivos = set(), set()
    for indice, alias in enumerate(nombres):
        train, _, prueba, test, origen = leer_lotes(alias)
        registros.extend((alias, x) for x in test)
        fuentes = {x["video"] for x in origen + test}
        if archivos & fuentes:
            raise ValueError("Un archivo de origen está registrado en dos personas.")
        archivos.update(fuentes)
        for imagen in train + prueba:
            clave = hashlib.sha256(imagen.tobytes()).digest()
            if clave in vistos:
                raise ValueError("Se encontró una imagen repetida.")
            vistos.add(clave)
        print(f"{alias} | {len(train)} de entrenamiento y {len(prueba)} de prueba", flush=True)
        for imagen in prueba:

            for metodo, resultado, _, _ in predecir(imagen, modelos):
                columna = nombres.index(resultado) if resultado != "Desconocido" else -1
                matrices[metodo][indice, columna] += 1
    print(f"{len(vistos)} recortes únicos de {len(archivos)} archivos de video.")
    for metodo, matriz in matrices.items():
        if matriz.tolist() != informe["modelos"][metodos[metodo]]["matriz"]:
            raise ValueError(f"{metodo} difiere del informe. Comprueba el dataset y los modelos.")
        print(f"{metodo} | {matriz.trace()}/{matriz.sum()} aciertos | {matriz[:, -1].sum()} rechazos")
    print("Las matrices recalculadas coinciden con el informe.")


if __name__ == "__main__":
    cv.setNumThreads(4)
    try:
        verificar()
    except (OSError, ValueError, KeyError, cv.error) as error:
        raise SystemExit(str(error))
