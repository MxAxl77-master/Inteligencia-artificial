import json
import time
from collections import Counter

import cv2 as cv
import numpy as np

import comparar as c
import rostros as r
from preparacion import Formato, entrada


def completar():
    inicio = time.perf_counter()
    base = json.loads((c.MEJORA / "informe.json").read_text(encoding="utf-8"))
    caras, y, _, reservadas, reales, filas = c.preparar()
    if (base["personas"] != list(c.NOMBRES) or base["entrenamiento"] != len(y)
            or base["prueba"] != len(filas)):
        raise ValueError("Primero mide este grupo con comparar.py.")
    etiquetas = np.r_[y, reales]
    destino = r.SALIDA / "completo_cinco"
    destino.mkdir(exist_ok=True)
    informe = dict(personas=c.NOMBRES, entrenamiento=len(etiquetas), prueba=0, modelos={},
                   referencia=dict(entrenamiento=len(y), prueba=len(filas), carpeta=c.MEJORA.name))
    for metodo in c.FORMATOS:
        cfg = base["modelos"][metodo]
        formato = Formato(**cfg["formato"])
        entradas = [entrada(x, formato) for x in caras + reservadas]
        modelo = c.ajustar(metodo, entradas, etiquetas, cfg.get("textura"))
        modelo.setThreshold(cfg["umbral"])
        tmp = destino / (metodo + ".tmp.yml.gz")
        modelo.write(str(tmp))
        tmp.replace(destino / r.ARCHIVOS[metodo])
        del modelo
        leido, lado, corte = r.cargar(metodo, destino)
        if (lado != formato.lado or not np.isclose(corte, cfg["umbral"])
                or Counter(leido.getLabels().ravel()) != Counter(etiquetas)
                or any(leido.getLabelInfo(i) != alias for i, alias in enumerate(c.NOMBRES))):
            raise ValueError("El modelo guardado no coincide con los datos.")
        del leido
        informe["modelos"][metodo] = {k: cfg[k] for k in ("formato", "textura", "umbral", "umbral_estricto")}
        print(metodo, "ajustado y verificado", dict(Counter(map(int, etiquetas))), flush=True)
    informe["segundos"] = round(time.perf_counter() - inicio, 3)
    (destino / "informe.json").write_text(json.dumps(informe, indent=2), encoding="utf-8")
    print("Ajuste final sin reutilizar los ejemplos para medir aciertos.", destino, informe["segundos"])


if __name__ == "__main__":
    cv.setNumThreads(2)
    completar()
