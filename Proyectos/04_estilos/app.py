from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import cv2 as cv
from estilos import MODELOS, ajustar, leer, transformar


class Ventana:
    def __init__(self, raiz):
        self.raiz = raiz
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.entrada = self.resultado = None
        self.version = 0
        raiz.title("Estilos · Proyecto 4")
        raiz.geometry("990x590")
        raiz.minsize(720, 440)
        raiz.configure(bg="#111622")
        barra = tk.Frame(raiz, bg="#111622")
        barra.pack(fill="x", padx=22, pady=18)
        self.abrir = tk.Button(barra, text="Abrir imagen", command=self.elegir,
                              font=("Segoe UI", 11, "bold"), bg="#cfc3ff", bd=0, padx=15, pady=7)
        self.abrir.pack(side="left")
        self.estilo = ttk.Combobox(barra, state="readonly", values=list(MODELOS), width=13, font=("Segoe UI", 11))
        self.estilo.current(0)
        self.estilo.pack(side="left", padx=12)
        self.estilo.bind("<<ComboboxSelected>>", self.generar)
        self.guardar = tk.Button(barra, text="Guardar PNG", command=self.exportar, state="disabled",
                                 font=("Segoe UI", 11), bg="#d8e2ef", bd=0, padx=15, pady=7)
        self.guardar.pack(side="right")
        self.aviso = tk.Label(raiz, text="", anchor="w", fg="#f3cd92", bg="#111622", font=("Segoe UI", 10))
        self.aviso.pack(side="bottom", fill="x", padx=22, pady=8)
        resto = tk.Frame(raiz, bg="#111622")
        resto.pack(fill="both", expand=True, padx=18)
        self.paneles = []
        for i, titulo in enumerate(("Original", "Resultado")):
            panel = tk.Label(resto, text=titulo, font=("Segoe UI", 14), bg="#202b3b", fg="#cfdaed", width=1, height=1)
            panel.pack(side="left", expand=True, fill="both", padx=4)
            panel.bind("<Configure>", lambda e, k=i: self.dibujar(k))
            self.paneles.append(panel)
        raiz.protocol("WM_DELETE_WINDOW", self.cerrar)

    def dibujar(self, i):
        img = (self.entrada, self.resultado)[i]
        p = self.paneles[i]
        if img is None:
            p.configure(image="")
            return
        h, w = img.shape[:2]
        factor = max(.01, min((p.winfo_width()-10)/w, (p.winfo_height()-10)/h))
        vista = cv.resize(img, (max(1,round(w*factor)), max(1,round(h*factor))))
        p.foto = tk.PhotoImage(data=cv.imencode(".png", vista)[1].tobytes())
        p.configure(image=p.foto)

    def elegir(self):
        ruta = filedialog.askopenfilename(filetypes=[("Imágenes","*.jpg *.jpeg *.webp *.png *.bmp")])
        if ruta:
            try:
                self.entrada = ajustar(leer(Path(ruta).read_bytes()))
                self.dibujar(0)
                self.generar()
            except (ValueError, OSError, cv.error) as e:
                self.aviso.configure(text=str(e)[:95])

    def generar(self, evento=None):
        if self.entrada is None:
            return
        self.version += 1
        self.guardar.configure(state="disabled")
        self.resultado = None
        self.dibujar(1)
        self.aviso.configure(text="Procesando…")
        self.futuro = self.pool.submit(transformar, self.entrada, self.estilo.get())
        self.revisar(self.version)

    def revisar(self, version):
        if version != self.version:
            return
        if not self.futuro.done():
            self.raiz.after(75, self.revisar, version)
            return
        try:
            self.resultado = self.futuro.result()
            self.dibujar(1)
            self.guardar.configure(state="normal")
            self.aviso.configure(text="")
        except Exception as e:
            self.aviso.configure(text=str(e)[:95])

    def exportar(self):
        ruta = filedialog.asksaveasfilename(defaultextension=".png", initialfile=self.estilo.get()+".png",
                                            filetypes=[("PNG","*.png")])
        if ruta:
            try:
                Path(ruta).write_bytes(cv.imencode(".png", self.resultado)[1].tobytes())
                self.aviso.configure(text="Guardado")
            except OSError as exc:
                self.aviso.configure(text=str(exc)[:95])

    def cerrar(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.raiz.destroy()


if __name__ == "__main__":
    cv.setNumThreads(2)
    raiz = tk.Tk()
    Ventana(raiz)
    raiz.mainloop()
