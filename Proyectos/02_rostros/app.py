from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import json
import time
import tkinter as tk
from tkinter import filedialog, ttk

import cv2 as cv
import numpy as np

import foto

FONDO, TARJETA, TINTA = "#10161e", "#1b2531", "#f1f5fa"
GRIS, MENTA, AMBAR = "#afbed0", "#66dcbb", "#ffcc80"
IMAGENES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class Motor:

    def __init__(self, evaluado=False):
        self.evaluado = evaluado
        self.porcentajes = {}
        self.cap = None
        self.modo = ""
        self.intervalo = 0

    def cargar(self):
        cv.setNumThreads(4)
        carpeta = foto.carpeta_actual(completo=not self.evaluado)
        self.detector = foto.YuNet(foto.RESULTADO)
        self.modelos = foto.cargar(carpeta)
        informe = json.loads((carpeta / "informe.json").read_text(encoding="utf-8"))
        nombres = informe["personas"]
        self.cantidad = informe["entrenamiento"]
        referencia = informe.get("referencia")
        fuente = carpeta
        if referencia:
            fuente = foto.RESULTADO / referencia["carpeta"]
            informe_prueba = json.loads((fuente / "informe.json").read_text(encoding="utf-8"))
        else:
            informe_prueba = informe
        if nombres != informe_prueba["personas"]:
            raise ValueError("Las personas del informe de prueba no coinciden.")
        n = informe_prueba["prueba"]
        self.leyenda = f"Aciertos · prueba de {n:,} imágenes"
        if referencia:
            self.leyenda = f"Prueba previa · {referencia['entrenamiento']:,} + {n:,}"
        for modelo, clave in zip(foto.ARCHIVOS, ("eigen", "fisher", "lbph")):
            m = informe_prueba["modelos"][clave]
            self.porcentajes[modelo] = (m["aciertos"]/n, np.trace(m.get("matriz_estricta", m["matriz"]))/n)
        if any(obj.getLabelInfo(i) != n for obj, _, _ in self.modelos.values()
               for i, n in enumerate(nombres)):
            raise ValueError("Los modelos y las etiquetas no coinciden con el informe.")
        limites = {}
        if all("umbral_estricto" in x for x in informe["modelos"].values()):
            limites = {k: x[2] for k, x in foto.con_rechazo_estricto(self.modelos, carpeta).items()}
        return nombres, limites

    def cerrar(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def abrir(self, origen):
        self.cerrar()
        self.intervalo = 0
        if isinstance(origen, int):
            self.modo = "camara"
            self.cap = cv.VideoCapture(origen)
            if not self.cap.isOpened():
                self.cerrar()
                raise ValueError("No se pudo abrir la cámara. Prueba otro número y revisa los permisos.")
            self.cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        elif origen.suffix.lower() in IMAGENES:
            self.modo = "foto"
            img = cv.imdecode(np.fromfile(origen, dtype=np.uint8), cv.IMREAD_COLOR)
            if img is None:
                raise ValueError("No se pudo leer la imagen. Prueba un JPG o PNG.")
            return img, foto.analizar(img, self.detector, self.modelos)
        else:
            self.modo = "video"
            self.cap = cv.VideoCapture(str(origen))
            if not self.cap.isOpened():
                self.cerrar()
                raise ValueError("No se pudo leer el video.")
            fps = self.cap.get(cv.CAP_PROP_FPS)
            if not 1 <= fps <= 240:
                fps = 30
            self.paso = max(1, round(fps / 10))
            self.intervalo = self.paso / fps
        return self.leer(primero=True)

    def leer(self, primero=False):
        if self.cap is None:
            return None
        if self.modo == "video" and not primero:
            for _ in range(self.paso-1):
                if not self.cap.grab():
                    break
        ok, img = self.cap.read()
        if not ok:
            self.cerrar()
            if self.modo == "camara":
                raise ValueError("La cámara dejó de responder. Revisa la conexión y vuelve a abrirla.")
            if primero:
                raise ValueError("El video no contiene fotogramas legibles.")
            return None
        caras = foto.analizar(img, self.detector, self.modelos, reintentar=False)
        return img, caras


def pronosticos(resultados, limites):

    for metodo, alias, valor, corte in resultados:
        umbral = limites.get(metodo, corte)
        aceptado = valor < umbral
        yield metodo, alias if aceptado else "Desconocido", valor, umbral


class Visor:
    def __init__(self, raiz, evaluado=False):
        self.raiz = raiz
        self.motor = Motor(evaluado)
        self.hilo = ThreadPoolExecutor(max_workers=1)
        self.imagen, self.caras, self.limites = None, [], {}
        self.archivos, self.posicion = [], 0
        self.activo = self.pausa = self.listo = False
        self.generacion, self.redibujo = 0, None
        self.estricto = tk.BooleanVar(value=False)
        raiz.title("Rostros · Inteligencia artificial")
        raiz.configure(bg=FONDO)
        raiz.geometry(f"{min(1120, raiz.winfo_screenwidth()-40)}x{min(714, raiz.winfo_screenheight()-85)}")
        raiz.minsize(850, 575)
        raiz.protocol("WM_DELETE_WINDOW", self.salir)
        self.interfaz()
        raiz.bind("<Escape>", lambda _: self.detener())
        raiz.bind("<Left>", lambda _: self.cambiar(-1))
        raiz.bind("<Right>", lambda _: self.cambiar(1))
        raiz.bind("<space>", lambda _: self.alternar())
        self.pendiente = self.hilo.submit(self.motor.cargar)
        self.etapa, self.turno = "iniciar", 0
        self.raiz.after(35, self.revisar)

    @staticmethod
    def etiqueta(padre, texto, tam=10, color=TINTA, negrita=False, **kw):
        return tk.Label(padre, text=texto, fg=color, bg=padre.cget("bg"),
                        font=("Segoe UI", tam, "bold" if negrita else "normal"), **kw)

    @staticmethod
    def boton(padre, texto, comando, principal=False):
        return tk.Button(padre, text=texto, command=comando, relief="flat", bd=0,
                         bg=MENTA if principal else "#2b394b", fg=FONDO if principal else TINTA,
                         activebackground="#94ead1", activeforeground=FONDO, cursor="hand2",
                         disabledforeground="#70839a", font=("Segoe UI", 10, "bold"), padx=13, pady=7)

    def interfaz(self):
        r = self.raiz
        arriba = tk.Frame(r, bg=FONDO)
        arriba.pack(fill="x", padx=24, pady=(16, 12))
        self.etiqueta(arriba, "Rostros", 18, TINTA, True).pack(side="left")
        self.info = self.etiqueta(arriba, "Cargando modelos…", 10, MENTA, True)
        self.info.pack(side="right")
        barra = tk.Frame(r, bg=FONDO)
        barra.pack(fill="x", padx=24, pady=(0, 14))
        self.abrir = self.boton(barra, "Abrir archivo", self.elegir, True)
        self.abrir.pack(side="left")
        self.etiqueta(barra, "Cámara", 10, GRIS).pack(side="left", padx=(19, 6))
        self.numero = ttk.Combobox(barra, values=tuple(range(10)), width=3, state="readonly")
        self.numero.current(0)
        self.numero.pack(side="left")
        self.camara = self.boton(barra, "Abrir cámara", self.iniciar_camara)
        self.camara.pack(side="left", padx=8)
        self.parar = self.boton(barra, "Detener", self.detener)
        self.parar.pack(side="right")
        self.play = self.boton(barra, "Pausar", self.alternar)
        self.play.pack(side="right", padx=8)
        pie = tk.Frame(r, bg=FONDO)
        pie.pack(side="bottom", fill="x", padx=24, pady=14)
        self.siguiente = self.boton(pie, "Siguiente", lambda: self.cambiar(1))
        self.siguiente.pack(side="right")
        self.anterior = self.boton(pie, "Anterior", lambda: self.cambiar(-1))
        self.anterior.pack(side="right", padx=8)
        self.estado = self.etiqueta(pie, "Preparando el detector y los modelos…", 10, GRIS, anchor="w")
        self.estado.pack(side="left", fill="x", expand=True)
        cuerpo = tk.Frame(r, bg=FONDO)
        cuerpo.pack(expand=True, fill="both", padx=24)
        lado = tk.Frame(cuerpo, bg=TARJETA, width=327)
        lado.pack(side="right", fill="y", padx=(16, 0))
        lado.pack_propagate(False)
        cab = tk.Frame(lado, bg=TARJETA)
        cab.pack(fill="x", padx=17, pady=(15, 8))
        self.etiqueta(cab, "Resultados", 14, TINTA, True).pack(side="left")
        self.selector = ttk.Combobox(cab, width=9, state="readonly")
        self.selector.pack(side="right")
        self.selector.bind("<<ComboboxSelected>>", lambda _: self.dibujar())
        self.leyenda = self.etiqueta(lado, "", 10, GRIS)
        self.leyenda.pack(anchor="w", padx=18, pady=(0, 6))
        self.tarjetas = {}
        for titulo in foto.ARCHIVOS:
            tarjeta = tk.Frame(lado, bg="#243242")
            tarjeta.pack(fill="x", padx=17, pady=3)
            linea = tk.Frame(tarjeta, bg=tarjeta.cget("bg"))
            linea.pack(fill="x", padx=10, pady=(4, 0))
            self.etiqueta(linea, titulo, 11, GRIS, True).pack(side="left")
            pred = self.etiqueta(linea, "—", 12, TINTA, True)
            pred.pack(side="right")
            detalle = self.etiqueta(tarjeta, "—", 10, GRIS)
            detalle.pack(anchor="w", padx=10, pady=(1, 5))
            self.tarjetas[titulo] = pred, detalle
        self.check = tk.Checkbutton(lado, text="Rechazo estricto", variable=self.estricto,
                                    command=self.actualizar, font=("Segoe UI", 10, "bold"),
                                    bg=TARJETA, fg=TINTA, activebackground=TARJETA,
                                    activeforeground=MENTA, selectcolor=FONDO, state="disabled")
        self.check.pack(anchor="w", padx=14, pady=(9, 0))
        self.lienzo = tk.Canvas(cuerpo, bg="#0a0f15", highlightthickness=0, width=400, height=310)
        self.lienzo.pack(fill="both", expand=True)
        self.lienzo.bind("<Configure>", self.redimensionar)
        self.controles()

    def controles(self):
        for boton, visible in ((self.abrir, self.listo), (self.camara, self.listo),
                              (self.parar, self.activo or self.imagen is not None),
                              (self.play, self.activo and self.motor.modo == "video"),
                              (self.anterior, self.posicion > 0),
                              (self.siguiente, self.posicion+1 < len(self.archivos))):
            boton.config(state="normal" if visible else "disabled")
        self.play.config(text="Continuar" if self.pausa else "Pausar")

    def elegir(self):
        rutas = filedialog.askopenfilenames(parent=self.raiz, title="Selecciona fotos o videos",
            filetypes=[("Fotos y videos", "*.jpg *.jpeg *.png *.webp *.bmp *.mp4 *.mov *.avi *.mkv *.webm"),
                       ("Todos los archivos", "*.*")])
        if rutas:
            self.archivos = [Path(x) for x in rutas]
            self.posicion = 0
            self.iniciar(self.archivos[0])

    def cambiar(self, paso):
        if 0 <= self.posicion+paso < len(self.archivos):
            self.posicion += paso
            self.iniciar(self.archivos[self.posicion])

    def iniciar_camara(self):
        self.archivos, self.posicion = [], 0
        self.iniciar(int(self.numero.get()))

    def iniciar(self, origen):
        self.generacion += 1
        self.activo = True
        self.pausa = False
        self.imagen, self.caras = None, []
        self.selector.set("")
        self.nombre = (f"Cámara {origen}" if isinstance(origen, int)
                       else f"{self.posicion+1}/{len(self.archivos)}  ·  {origen.name[:48]}")
        self.estado.config(text="Abriendo…")
        self.dibujar()
        self.controles()
        self.enviar(self.motor.abrir, origen)

    def enviar(self, tarea, *args):
        self.turno, self.etapa = self.generacion, "lectura"
        self.inicio = time.monotonic()
        self.pendiente = self.hilo.submit(tarea, *args)

    def revisar(self):
        futuro = self.pendiente
        if futuro and futuro.done():
            self.pendiente = None
            try:
                dato = futuro.result()
                if self.etapa == "iniciar":
                    nombres, self.limites = dato
                    self.info.config(text=f"{len(nombres)} personas  ·  {self.motor.cantidad:,} imágenes")
                    self.leyenda.config(text=self.motor.leyenda)
                    self.listo = True
                    if self.limites:
                        self.check.config(state="normal")
                    self.estado.config(text="Listo")
                    self.dibujar()
                elif self.turno == self.generacion:
                    if dato is None:
                        self.activo = False
                        self.estado.config(text="Video terminado  ·  " + self.nombre)
                    else:
                        self.imagen, self.caras = dato
                        self.activo = self.motor.modo != "foto"
                        self.estado.config(text=self.nombre if self.caras else "Sin rostro detectado  ·  "+self.nombre)
                        self.dibujar()
            except Exception as error:
                self.activo = False
                self.hilo.submit(self.motor.cerrar)
                self.estado.config(text=str(error)[:85])
                if not self.listo:
                    self.info.config(text="Error al cargar", fg=AMBAR)
                    self.dibujar()
            self.controles()
        if (self.activo and not self.pausa and not self.pendiente
                and time.monotonic()-self.inicio >= self.motor.intervalo):
            self.enviar(self.motor.leer)
        self.raiz.after(20, self.revisar)

    def redimensionar(self, evento=None):
        if self.redibujo:
            self.raiz.after_cancel(self.redibujo)
        self.redibujo = self.raiz.after(65, self.dibujar)

    def actualizar(self):
        indice = max(0, self.selector.current())
        datos = self.caras[indice][1] if self.caras and indice < len(self.caras) else []
        limites = self.limites if self.estricto.get() else {}
        nombres = {m: a for m, a, _, _ in pronosticos(datos, limites)}
        for metodo, (pred, detalle) in self.tarjetas.items():
            alias = nombres.get(metodo, "—")
            pred.config(text=alias.capitalize(), fg=AMBAR if alias=="Desconocido" else MENTA)
            if self.listo:
                valor = self.motor.porcentajes[metodo][int(self.estricto.get())]
                detalle.config(text=f"{valor:.1%}")

    def dibujar(self):
        opciones = tuple(f"Cara {i+1}" for i in range(len(self.caras)))
        if self.selector.cget("values") != opciones:
            self.selector.configure(values=opciones)
        if not opciones:
            self.selector.set("")
        elif self.selector.current() not in range(len(opciones)):
            self.selector.current(0)
        self.actualizar()
        c = self.lienzo
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        if self.imagen is None:
            c.create_text(w/2, h/2, text="Vista previa", fill=GRIS, font=("Segoe UI", 14))
            return
        alto, ancho = self.imagen.shape[:2]
        escala = min(w/ancho, h/alto)
        img = cv.resize(self.imagen, (max(1,round(ancho*escala)), max(1,round(alto*escala))))
        self.bitmap = tk.PhotoImage(data=cv.imencode(".png", img, [cv.IMWRITE_PNG_COMPRESSION,1])[1].tobytes())
        xx, yy = (w-img.shape[1])//2, (h-img.shape[0])//2
        c.create_image(xx, yy, anchor="nw", image=self.bitmap)
        for i, (caja, _) in enumerate(self.caras):
            x, y, a, b = (round(v*escala) for v in caja)
            x += xx
            y += yy
            color = MENTA if i == self.selector.current() else "#ffffff"
            c.create_rectangle(x, y, min(x+a,w-1), min(y+b,h-1), outline=color, width=2)
            c.create_rectangle(x, y, x+25, y+24, fill=color, outline="")
            c.create_text(x+12, y+12, text=str(i+1), fill=FONDO, font=("Segoe UI",10,"bold"))

    def alternar(self):
        if self.activo and self.motor.modo == "video":
            self.pausa = not self.pausa
            self.controles()

    def detener(self):
        if not self.listo:
            return
        self.generacion += 1
        self.activo = self.pausa = False
        self.hilo.submit(self.motor.cerrar)
        self.imagen, self.caras, self.archivos, self.posicion = None, [], [], 0
        self.bitmap = None
        self.estado.config(text="Vista detenida.")
        self.controles()
        self.dibujar()

    def salir(self):
        self.activo = False
        self.hilo.submit(self.motor.cerrar)
        self.hilo.shutdown(wait=False)
        self.raiz.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluado", action="store_true", help="Abrir los modelos de la prueba independiente")
    args = parser.parse_args()
    ventana = tk.Tk()
    Visor(ventana, args.evaluado)
    ventana.mainloop()
