import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, ttk
import webbrowser

import cv2 as cv

from analizar import Comparador, UMBRAL
from redes import BASE, CLASES, METODOS

FONDO, PANEL, FILA = "#10161e", "#1b2531", "#243242"
BLANCO, GRIS, MENTA, AMBAR = "#f1f5fa", "#afbed0", "#66dcbb", "#ffcc80"


def nombre(clase):
    return "Inundación" if clase == "inundacion" else clase.capitalize()


def tiempo(segundos):
    m, s = divmod(int(segundos), 60)
    return f"{m:02}:{s:02}"


def texto(padre, valor, tam=10, color=BLANCO, negrita=False, **kw):
    return tk.Label(padre, text=valor, bg=padre.cget("bg"), fg=color,
                    font=("Segoe UI", tam, "bold" if negrita else "normal"), **kw)


def boton(padre, titulo, accion, principal=False):
    return tk.Button(padre, text=titulo, command=accion, relief="flat", bd=0, cursor="hand2",
                     bg=MENTA if principal else "#2b394b", fg=FONDO if principal else BLANCO,
                     activebackground="#94ead1", activeforeground=FONDO, disabledforeground="#71859a",
                     font=("Segoe UI", 10, "bold"), padx=12, pady=7)


class Visor:
    def __init__(self, raiz, motor):
        self.raiz, self.motor = raiz, motor
        self.hilo = ThreadPoolExecutor(max_workers=1)
        self.listo = self.activo = self.pausa = False
        self.imagen = self.bitmap = self.redibujo = None
        self.pendiente = None
        self.guardar = tk.BooleanVar(value=False)
        self.etiquetas = {}
        raiz.title("Proyecto 3 · Desastres naturales")
        raiz.configure(bg=FONDO)
        raiz.geometry(f"{min(1140, raiz.winfo_screenwidth()-42)}x{min(700, raiz.winfo_screenheight()-85)}")
        raiz.minsize(850, 555)
        raiz.protocol("WM_DELETE_WINDOW", self.salir)
        raiz.bind("<Escape>", lambda _: self.detener())
        raiz.bind("<space>", self.espacio)
        self.interfaz()
        self.controles()
        self.enviar(motor.cargar)
        self.raiz.after(20, self.revisar)

    def interfaz(self):
        barra = tk.Frame(self.raiz, bg=FONDO)
        barra.pack(fill="x", padx=22, pady=(17, 15))
        texto(barra, "Desastres naturales", 16, BLANCO, True).pack(side="left", padx=(0, 18))
        self.abrir = boton(barra, "Abrir archivo", self.elegir, True)
        self.abrir.pack(side="left")
        self.numero = ttk.Combobox(barra, values=tuple(range(10)), width=3, state="readonly")
        self.numero.current(0)
        self.numero.pack(side="left", padx=(9, 7))
        self.camara = boton(barra, "Abrir cámara", lambda: self.iniciar(int(self.numero.get())))
        self.camara.pack(side="left")
        self.mas = boton(barra, "Más", self.opciones)
        self.mas.pack(side="right")
        self.menu = tk.Menu(self.raiz, tearoff=False)
        self.menu.add_checkbutton(label="Guardar video anotado", variable=self.guardar)
        self.menu.add_separator()
        self.menu.add_command(label="Abrir resultados", command=self.resultados)
        self.menu.add_command(label="Ver evaluación", command=self.evaluacion)

        pie = tk.Frame(self.raiz, bg=FONDO)
        pie.pack(side="bottom", fill="x", padx=22, pady=14)
        self.parar = boton(pie, "Detener", self.detener)
        self.parar.pack(side="right")
        self.play = boton(pie, "Pausar", self.alternar)
        self.play.pack(side="right", padx=8)
        self.reloj = texto(pie, "", 10, GRIS)
        self.reloj.pack(side="right", padx=12)
        self.estado = texto(pie, "Cargando modelos…", 10, GRIS, anchor="w")
        self.estado.pack(side="left", fill="x", expand=True)

        cuerpo = tk.Frame(self.raiz, bg=FONDO)
        cuerpo.pack(fill="both", expand=True, padx=22)
        lado = tk.Frame(cuerpo, bg=PANEL, width=310)
        lado.pack(side="right", fill="y", padx=(15, 0))
        lado.pack_propagate(False)
        final = tk.Frame(lado, bg="#163b39")
        final.pack(fill="x", padx=13, pady=(13, 6))
        texto(final, "Decisión · " + METODOS[self.motor.metodo], 10, MENTA, True).pack(
            anchor="w", padx=12, pady=(7, 0))
        self.decision = texto(final, "—", 18, BLANCO, True)
        self.decision.pack(anchor="w", padx=12)
        texto(final, f"Umbral {self.motor.umbral:.0%}", 9, GRIS).pack(anchor="w", padx=12, pady=(0, 8))
        self.lado = lado
        self.lienzo = tk.Canvas(cuerpo, bg="#090f16", highlightthickness=0, width=400, height=280)
        self.lienzo.pack(fill="both", expand=True)
        self.lienzo.bind("<Configure>", self.redimensionar)

    def tarjetas(self, aciertos):
        for m, valor in aciertos.items():
            fila = tk.Frame(self.lado, bg=FILA)
            fila.pack(fill="x", padx=13, pady=4)
            fila.columnconfigure(0, weight=1)
            texto(fila, METODOS[m], 10, BLANCO, True).grid(row=0, column=0, sticky="w", padx=10, pady=(7, 0))
            prueba = "Prueba —" if valor is None else f"Prueba {valor:.1%}"
            texto(fila, prueba, 9, GRIS).grid(row=0, column=1, sticky="e", padx=10, pady=(7, 0))
            clase = texto(fila, "—", 12, BLANCO, True)
            clase.grid(row=1, column=0, sticky="w", padx=10, pady=3)
            puntaje = texto(fila, "—", 12, MENTA, True)
            puntaje.grid(row=1, column=1, sticky="e", padx=10)
            carril = tk.Frame(fila, bg="#394959", height=4)
            carril.grid(row=2, column=0, columnspan=2, padx=12, pady=(1, 10), sticky="ew")
            barra = tk.Frame(carril, bg=MENTA)
            self.etiquetas[m] = clase, puntaje, barra

    def actualizar(self, predicciones, decision=""):
        self.decision.config(text=nombre(decision) if decision else "—",
                             fg=AMBAR if decision == "incierto" else BLANCO)
        for m, (clase, puntaje, barra) in self.etiquetas.items():
            p = predicciones.get(m)
            valor = float(p.max()) if p is not None else 0
            clase.config(text=nombre(CLASES[int(p.argmax())]) if p is not None else "—")
            puntaje.config(text=f"{valor:.1%}" if p is not None else "—")
            barra.place(x=0, y=0, relwidth=valor, relheight=1)

    def opciones(self):
        self.menu.entryconfigure(0, state="disabled" if self.activo else "normal")
        self.menu.tk_popup(self.mas.winfo_rootx(), self.mas.winfo_rooty()+self.mas.winfo_height())

    def resultados(self):
        carpeta = self.motor.salidas
        carpeta.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(carpeta)
        else:
            webbrowser.open(carpeta.resolve().as_uri())

    def evaluacion(self):
        ruta = self.motor.carpeta / "informe.html"
        if ruta.is_file():
            webbrowser.open(ruta.resolve().as_uri())
        else:
            self.estado.config(text="Falta informe.html.", fg=AMBAR)

    def elegir(self):
        ruta = filedialog.askopenfilename(parent=self.raiz, title="Abrir foto o video", filetypes=[
            ("Fotos y videos", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.mp4 *.mov *.avi *.mkv *.webm"),
            ("Todos", "*.*")])
        if ruta:
            self.iniciar(Path(ruta))

    def controles(self):
        for control in (self.abrir, self.camara):
            control.config(state="normal" if self.listo else "disabled")
        video = self.activo and self.imagen is not None and self.motor.tipo == "video"
        self.play.config(state="normal" if video else "disabled", text="Continuar" if self.pausa else "Pausar")
        self.parar.config(state="normal" if self.activo or self.imagen is not None else "disabled")

    def iniciar(self, origen):
        self.activo, self.pausa = True, False
        self.limpiar()
        self.archivo = f"Cámara {origen}" if isinstance(origen, int) else origen.name
        self.estado.config(text="Abriendo…", fg=GRIS)
        self.controles()
        self.enviar(self.motor.abrir, origen, self.guardar.get())

    def enviar(self, tarea, *args):

        if self.pendiente:
            self.pendiente.cancel()
        self.inicio = time.monotonic()
        self.pendiente = self.hilo.submit(tarea, *args)

    def revisar(self):
        if self.pendiente and self.pendiente.done():
            futuro, self.pendiente = self.pendiente, None
            try:
                dato = futuro.result()
                if not self.listo:
                    self.tarjetas(dato)
                    self.listo = True
                    self.estado.config(text="Listo")
                elif dato is None:
                    self.activo = self.pausa = False
                    self.estado.config(text="Fin · " + self.archivo)
                else:
                    self.imagen, probs, decision, segundo, duracion, self.intervalo = dato
                    self.activo = self.motor.tipo != "foto"
                    self.estado.config(text="Movimiento oscilante" if self.motor.oscilacion else self.archivo)
                    reloj = tiempo(segundo) if self.activo else ""
                    if duracion:
                        reloj += " / " + tiempo(duracion)
                    self.reloj.config(text=reloj)
                    self.actualizar(probs, decision)
                    self.dibujar()
            except Exception as error:
                self.activo = self.pausa = False
                self.hilo.submit(self.motor.cerrar)
                self.estado.config(text=str(error)[:78], fg=AMBAR)
            self.controles()
        if (self.activo and not self.pendiente and not self.pausa
                and time.monotonic() - self.inicio >= self.intervalo):
            self.enviar(self.motor.leer)
        self.raiz.after(15, self.revisar)

    def redimensionar(self, evento):
        if self.redibujo is not None:
            self.raiz.after_cancel(self.redibujo)
        self.redibujo = self.raiz.after(60, self.dibujar)

    def dibujar(self):
        c = self.lienzo
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if self.imagen is None:
            c.create_text(w/2, h/2, text="Vista previa", fill=GRIS, font=("Segoe UI", 15, "bold"))
            return
        alto, ancho = self.imagen.shape[:2]
        escala = min(w / ancho, h / alto)
        tam = (max(1, round(ancho*escala)), max(1, round(alto*escala)))
        img = cv.resize(self.imagen, tam, interpolation=cv.INTER_AREA if escala < 1 else cv.INTER_LINEAR)
        png = cv.imencode(".png", img, [cv.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        self.bitmap = tk.PhotoImage(data=png)
        c.create_image(w/2, h/2, image=self.bitmap)

    def espacio(self, evento):
        self.alternar()
        return "break"

    def alternar(self):
        if self.activo and self.imagen is not None and self.motor.tipo == "video":
            self.pausa = not self.pausa
            self.controles()

    def limpiar(self):
        self.imagen = self.bitmap = None
        self.reloj.config(text="")
        self.actualizar({})
        self.dibujar()

    def detener(self):
        if not self.listo:
            return
        self.activo = self.pausa = False
        if self.pendiente:
            self.pendiente.cancel()
            self.pendiente = None
        self.hilo.submit(self.motor.cerrar)
        self.limpiar()
        self.estado.config(text="Listo", fg=GRIS)
        self.controles()

    def salir(self):
        self.activo = False
        if self.pendiente:
            self.pendiente.cancel()
        self.hilo.submit(self.motor.cerrar)
        self.hilo.shutdown(wait=False)
        self.raiz.destroy()


def interfaz():
    p = argparse.ArgumentParser()
    p.add_argument("--modelos", type=Path, default=BASE / "modelos")
    p.add_argument("--umbral", type=float, default=UMBRAL)
    args = p.parse_args()
    if not 0 <= args.umbral <= 1:
        p.error("El umbral debe estar entre 0 y 1.")
    raiz = tk.Tk()
    Visor(raiz, Comparador(args.modelos, args.umbral))
    raiz.mainloop()


if __name__ == "__main__":
    interfaz()
