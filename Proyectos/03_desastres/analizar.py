from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from redes import BASE, CLASES, METODOS, Predictor, iniciar, leer

IMAGENES = (".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff")
VENTANA = "IA 03 | Clasificacion visual"
TINTA = (56,39,24)
VERDE = (168,219,66)
BLANCO = (250,249,243)
UMBRAL = .75


def decidir(probs, umbral):

    idx = int(probs.argmax())
    return CLASES[idx] if float(probs[idx]) >= umbral else "incierto"


def dibujar(cuadro, probs, metodo, umbral, segundo):
    lienzo = np.full((540,1000,3), TINTA, np.uint8)
    alto, ancho = cuadro.shape[:2]
    escala = min(664/ancho, 448/alto)
    w,h = max(1,int(ancho*escala)),max(1,int(alto*escala))
    x,y = 14+(664-w)//2, 55+(448-h)//2
    lienzo[y:y+h,x:x+w] = cv.resize(cuadro,(w,h),interpolation=cv.INTER_AREA)
    def escribir(texto,x,y,escala=.55,color=BLANCO,grosor=1):
        cv.putText(lienzo,texto,(x,y),cv.FONT_HERSHEY_SIMPLEX,escala,color,grosor,cv.LINE_AA)
    escribir("Desastres naturales",18,34,.64,VERDE,2)
    escribir(METODOS[metodo],708,34,.6,BLANCO,2)
    etiqueta = decidir(probs, umbral)
    escribir(etiqueta.upper(),707,105,.88,VERDE,2)
    for i,valor in enumerate(probs):
        yy = 174 + 56*i
        escribir(CLASES[i].capitalize(),708,yy)
        escribir(f"{valor:5.1%}",902,yy,.5)
        cv.rectangle(lienzo,(709,yy+10),(969,yy+17),(96,76,52),-1)
        if valor > 0:
            cv.rectangle(lienzo,(709,yy+10),(709+int(260*valor),yy+17),VERDE,-1)
    filtro = f"Umbral {umbral:.0%}" if umbral else "Sin filtro"
    escribir(f"{filtro}   /   {segundo:.1f} s",708,472,.5)
    return lienzo, etiqueta


class Comparador:


    def __init__(self, carpeta=BASE / "modelos", umbral=UMBRAL,
                 salidas=BASE / "salidas"):
        self.carpeta, self.metodo = Path(carpeta), "resnet"
        self.salidas, self.umbral = Path(salidas), umbral
        self.cap = self.video = self.registro = None
        self.recientes = deque(maxlen=5)

    def cargar(self):
        iniciar()
        if not 0 <= self.umbral <= 1:
            raise ValueError("El umbral debe estar entre 0 y 1.")
        self.red = Predictor(self.carpeta)
        info = json.loads((self.carpeta / "resnet.json").read_text(encoding="utf8"))
        if tuple(info["clases"]) != CLASES:
            raise ValueError("Las clases del informe no coinciden.")
        return {self.metodo: info["exactitud"]}

    def cerrar(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.video is not None:
            self.video.release()
            self.video = None
        if self.registro is not None:
            self.registro.close()
            self.registro = None

    def abrir(self, origen, guardar=False):
        self.cerrar()
        self.recientes.clear()
        self.anterior = None
        self.desplazamientos = deque(maxlen=12)
        self.oscilacion = False
        camara = isinstance(origen, int)
        if not camara:
            origen = Path(origen)
            if not origen.is_file():
                raise ValueError("No se encuentra el archivo seleccionado.")
        self.tipo = "camara" if camara else ("foto" if origen.suffix.lower() in IMAGENES else "video")
        self.n, self.paso, self.fps, self.duracion = 0, 1, 1, 0
        try:
            if self.tipo != "foto":
                self.cap = cv.VideoCapture(origen if camara else str(origen))
                if not self.cap.isOpened():
                    raise ValueError("Revisa la cámara y su número." if camara else "Video ilegible.")
                if camara:
                    self.cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
                else:
                    fps = self.cap.get(cv.CAP_PROP_FPS)
                    self.fps = fps if 1 <= fps <= 240 else 25
                    self.paso = max(1, round(self.fps / 10))
                    total = self.cap.get(cv.CAP_PROP_FRAME_COUNT)
                    self.duracion = total / self.fps if total > 0 and np.isfinite(total) else 0
            else:
                imagen = leer(origen)

            if not camara:
                self.destino = self.salidas / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                self.destino.mkdir(parents=True)
                self.registro = (self.destino / "predicciones.csv").open("w", newline="", encoding="utf-8")
                self.csv = csv.writer(self.registro)
                self.csv.writerow(["segundo", "fotograma", "metodo", "clase_maxima", "confianza",
                                   *CLASES, "metodo_final", "umbral", "decision", "oscilacion"])
                if self.tipo == "video" and guardar:
                    self.video = cv.VideoWriter(str(self.destino / "anotado.mp4"),
                                                cv.VideoWriter_fourcc(*"mp4v"), self.fps / self.paso,
                                                (1000, 540))
                    if not self.video.isOpened():
                        raise ValueError("No se pudo escribir el video anotado.")
            self.inicio = time.monotonic()
            if self.tipo == "foto":
                resultado = self.procesar(imagen, 0.)
                self.cerrar()
                return resultado
            return self.leer()
        except Exception:
            self.cerrar()
            raise

    def leer(self):
        try:
            if self.n:
                for _ in range(self.paso - 1):
                    if not self.cap.grab():
                        self.cerrar()
                        return None
            ok, cuadro = self.cap.read()
            if not ok:
                self.cerrar()
                if self.tipo == "camara" or self.n == 0:
                    raise ValueError("Sin señal de la cámara." if self.tipo == "camara" else "Video sin imagen.")
                return None
            segundo = self.n / self.fps if self.tipo == "video" else time.monotonic() - self.inicio
            resultado = self.procesar(cuadro, segundo)
            self.n += self.paso
            return resultado
        except Exception:
            self.cerrar()
            raise

    def procesar(self, cuadro, segundo):
        gris = cv.resize(cv.cvtColor(cuadro, cv.COLOR_BGR2GRAY), (320,180)).astype(np.float32)
        if self.anterior is not None:
            if np.abs(gris - self.anterior).mean() > 38:
                self.recientes.clear()
                self.desplazamientos.clear()
            else:
                cambio, calidad = cv.phaseCorrelate(self.anterior, gris)
                self.desplazamientos.append(cambio if calidad > .35 else (0.,0.))
        self.anterior = gris
        pasos = np.asarray(self.desplazamientos)
        if len(pasos) > 2:
            giros = (pasos[1:] * pasos[:-1]).sum(axis=1) < -.35
            self.oscilacion = bool(giros.sum() >= 3)
        else:
            self.oscilacion = False
        self.recientes.append(self.red.clasificar(cuadro))
        referencia = np.mean(self.recientes, axis=0)
        resultados = {self.metodo: referencia}
        decision = decidir(referencia, self.umbral)
        if self.registro is not None:
            for m, p in resultados.items():
                self.csv.writerow([round(segundo, 3), self.n, m, CLASES[int(p.argmax())],
                                   float(p.max()), *p.tolist(), self.metodo, self.umbral, decision, int(self.oscilacion)])
            if self.tipo == "foto" or self.video is not None:
                panel, _ = dibujar(cuadro, referencia, self.metodo, self.umbral, segundo)
                if self.tipo == "foto":
                    (self.destino / "resultado.jpg").write_bytes(cv.imencode(".jpg", panel)[1].tobytes())
                else:
                    self.video.write(panel)
        intervalo = self.paso / self.fps if self.tipo == "video" else 0
        return cuadro, resultados, decision, segundo, self.duracion, intervalo
