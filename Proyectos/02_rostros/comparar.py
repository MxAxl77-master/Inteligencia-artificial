import csv
import json
import time
from collections import Counter
from dataclasses import asdict

import cv2 as cv
import numpy as np
from sklearn.metrics import confusion_matrix

import rostros as r
from rostros import leer_lotes
from preparacion import Formato, entrada


NOMBRES = tuple(r.personas())
MEJORA = r.SALIDA / "mejora_cinco"
FORMATOS = {
    "eigen": Formato(24, sigma=8),
    "fisher": Formato(20, sigma=4, suavizado=1),
    "lbph": Formato(100, sigma=6, suavizado_final=1),
}
TEXTURA = dict(radius=3, neighbors=5, grid_x=10, grid_y=10)
SIN_CORTE = np.finfo(np.float64).max


def preparar():
    caras, etiquetas, grupos, prueba, reales, filas = [], [], [], [], [], []
    vistos, fuentes = set(), set()
    for i, nombre in enumerate(NOMBRES):
        lote, sesiones, test, registros, origen = leer_lotes(nombre)
        archivos = {x["archivo"] for x in origen + registros}
        videos = {x["video"] for x in origen + registros}
        if archivos & vistos or videos & fuentes:
            raise ValueError("Hay recortes o videos compartidos por los dos alias.")
        vistos.update(archivos)
        fuentes.update(videos)

        orden = [s for s, _ in Counter(sesiones).most_common()]
        grupos.extend(orden.index(s) % 3 for s in sesiones)
        caras.extend(lote)
        etiquetas.extend([i] * len(lote))
        prueba.extend(test)
        reales.extend([i] * len(test))
        filas.extend(dict(real=nombre, video=x["video"], segundo=x["segundo"],
                          fotograma=x["fotograma"], archivo=x["archivo"]) for x in registros)
    return (caras, np.asarray(etiquetas, np.int32), np.asarray(grupos),
            prueba, np.asarray(reales, np.int32), filas)


def ajustar(metodo, caras, etiquetas, textura=None):
    modelo = (cv.face.LBPHFaceRecognizer_create(**textura, threshold=SIN_CORTE)
              if textura else r.clasico(metodo, SIN_CORTE))
    modelo.train(caras, etiquetas)
    for i, nombre in enumerate(NOMBRES):
        modelo.setLabelInfo(i, nombre)
    return modelo


def calibrar(metodo, caras, etiquetas, grupos, textura=None):

    correctas, otras = [], []
    for g in np.unique(grupos):
        dentro = grupos != g
        modelo = ajustar(metodo, [caras[j] for j in np.flatnonzero(dentro)], etiquetas[dentro], textura)
        for j in np.flatnonzero(~dentro):
            colector = cv.face.StandardCollector_create()
            modelo.predict_collect(caras[j], colector)
            clase, distancia = colector.getMinLabel(), colector.getMinDist()
            otras.append(min(d for k, d in colector.getResults() if k != etiquetas[j]))
            if clase == etiquetas[j]:
                correctas.append(distancia)
    if not correctas:
        raise ValueError(f"No hubo aciertos para calibrar {metodo}.")
    limite = float(np.percentile(correctas, 95))
    if not np.isfinite(limite) or limite <= 0:
        raise ValueError(f"Distancia de calibración inválida en {metodo}.")


    buenas = np.sort(correctas)
    malas = np.sort(otras)
    candidatos = np.unique(np.minimum(np.nextafter(buenas, np.inf), limite))
    separacion = (np.searchsorted(buenas, candidatos) / len(buenas)
                  - np.searchsorted(malas, candidatos) / len(malas))
    estricto = float(candidatos[np.argmax(separacion)])
    return limite, len(correctas), estricto


def entrenar():
    if len(NOMBRES) != 5:
        raise ValueError("La comparación necesita cinco personas con inventarios.")
    inicio = time.perf_counter()
    caras, etiquetas, grupos, prueba, reales, filas = preparar()
    destino = MEJORA
    destino.mkdir(parents=True, exist_ok=True)
    ids = list(range(len(NOMBRES)))
    informe = dict(personas=NOMBRES, entrenamiento=len(caras), prueba=len(prueba),
                   columnas=[*NOMBRES, r.DESCONOCIDO], modelos={}, opencv=cv.__version__,
                   lectura_s=round(time.perf_counter()-inicio, 3))
    print("Personas:", NOMBRES, "| entrenamiento:", len(caras), "| prueba:", len(prueba), flush=True)
    for metodo in FORMATOS:
        formato = FORMATOS[metodo]
        lado = formato.lado
        textura = TEXTURA if metodo == "lbph" else None
        t0 = time.perf_counter()
        print(f"Calibrando {r.TITULOS[metodo]} por sesión...", flush=True)
        entradas = [entrada(roi, formato) for roi in caras]
        limite, buenos, estricto = calibrar(metodo, entradas, etiquetas, grupos, textura)
        print(f"Entrenando con {len(caras)} recortes. Umbral {limite:.4f}", flush=True)
        t1 = time.perf_counter()
        modelo = ajustar(metodo, entradas, etiquetas, textura)
        t2 = time.perf_counter()
        modelo.setThreshold(limite)
        tmp = destino / (metodo + ".tmp.yml.gz")
        modelo.write(str(tmp))
        tmp.replace(destino / r.ARCHIVOS[metodo])
        guardado, tam, corte = r.cargar(metodo, destino)
        if (tam != lado or not np.isclose(limite, corte)
                or any(guardado.getLabelInfo(i) != n for i, n in enumerate(NOMBRES))):
            raise ValueError(f"No se pudo verificar el modelo {metodo}.")
        t3 = time.perf_counter()

        cerrado, predichos, estrictos = [], [], []
        for fila, roi in zip(filas, prueba):
            idx, d = guardado.predict(entrada(roi, formato))
            pred = idx if d < corte else -1
            cerrado.append(idx)
            predichos.append(pred)
            estrictos.append(idx if d < estricto else -1)
            fila[metodo] = NOMBRES[pred] if pred >= 0 else r.DESCONOCIDO
            fila[metodo + "_estricto"] = NOMBRES[idx] if d < estricto else r.DESCONOCIDO
            fila[metodo + "_sin_rechazo"] = NOMBRES[idx]
            fila[metodo + "_distancia"] = round(d, 6)
        matriz = confusion_matrix(reales, predichos, labels=ids + [-1])[:-1]
        forzada = confusion_matrix(reales, cerrado, labels=ids)
        matriz_estricta = confusion_matrix(reales, estrictos, labels=ids + [-1])[:-1]
        aciertos = int(np.trace(matriz))
        rechazos = int(matriz[:, -1].sum())
        informe["modelos"][metodo] = dict(
            formato=asdict(formato), textura=textura,
            segundos=dict(preparar_y_calibrar=round(t1-t0, 3), ajuste_final=round(t2-t1, 3),
                          guardar_y_cargar=round(t3-t2, 3), evaluar=round(time.perf_counter()-t3, 3)),
            lado=lado, umbral=corte, aciertos_validacion=buenos, matriz=matriz.tolist(),
            umbral_estricto=estricto, matriz_estricta=matriz_estricta.tolist(),
            aciertos=aciertos, rechazos=rechazos, confusiones=len(filas)-aciertos-rechazos,
            exactitud=aciertos/len(filas), matriz_sin_rechazo=forzada.tolist(),
            exactitud_sin_rechazo=float(np.trace(forzada)/len(filas)))
        print(r.TITULOS[metodo], informe["modelos"][metodo], flush=True)
    with (destino / "pruebas.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    informe["total_s"] = round(time.perf_counter()-inicio, 3)
    (destino / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Tiempo total con lectura y evaluación: {informe['total_s']:.2f} segundos")
    print(f"Modelos e informe en {destino}")


if __name__ == "__main__":
    cv.setNumThreads(2)
    entrenar()
