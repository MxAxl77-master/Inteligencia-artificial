# Inteligencia artificial · prácticas

| Proyecto | Qué se aprende | Punto de entrada |
|---|---|---|
| [Juego](01_juego/) | Imitación de decisiones del teclado | juego.py |
| [Rostros](02_rostros/) | Comparación de tres reconocedores de OpenCV | app.py |
| [Desastres](03_desastres/) | Clasificación de escenas mediante transferencia | app.py |
| [Estilos](04_estilos/) | Transferencia de estilo y ajuste de dos adaptadores | app.py y cuadernos de Colab |

## Entrega y reproducción

Git contiene el código, los informes de evaluación, el inventario de desastres, sus pesos, los dibujos de entrenamiento, los cuadernos y las comparaciones LoRA. Las carpetas de datos personales, videos y pesos de reconocimiento se conservan en privado. Los datos asociados a terceros requieren revisar permisos antes de distribuirlos.

Para una presentación completa en Ubuntu extrae el paquete privado Entrega_completa.zip y abre Entrega_IA en VS Code. Desde esa carpeta, con conexión para la primera instalación, ejecuta

~~~bash
sudo apt update
sudo apt install python3 python3-venv python3-tk libgl1 libglib2.0-0 unzip
bash Proyectos/ubuntu.sh instalar
bash Proyectos/ubuntu.sh verificar
~~~

Se recomienda Python 3.12 o 3.14 en Ubuntu x86-64. El instalador crea .venv-ubuntu y usa PyTorch para CPU. En VS Code selecciona .venv-ubuntu/bin/python. Cierra cada ventana antes del siguiente comando.

~~~bash
bash Proyectos/ubuntu.sh 1
bash Proyectos/ubuntu.sh evaluado
bash Proyectos/ubuntu.sh auditar
bash Proyectos/ubuntu.sh 2
bash Proyectos/ubuntu.sh 3
bash Proyectos/ubuntu.sh 4
~~~

Si trabajas desde un clon, copia desde el paquete al mismo nivel dentro de cada proyecto las carpetas indicadas en la tabla. Hazlo antes de verificar. El verificador comprueba los recursos de la presentación completa. Un clon por sí solo permite consultar los resultados, ejecutar desastres sobre archivos propios y abrir los cuadernos.

| Carpeta añadida localmente | Función |
|---|---|
| 02_rostros/fuentes, dataset y resultado | 25 clips, recortes, informes y pesos de las dos versiones |
| 03_desastres/dataset_6000 y videos | Repetir el entrenamiento y probar el video de clase |
| 04_estilos/salidas/modelos | Dos filtros ONNX sin descarga |
| Colab, al lado de Proyectos | Exportaciones originales y resultados con la imagen personal |

Para Windows, desde la raíz con Python 3.14, crea el entorno con `py -3.14 -m venv .venv` e instala con `.venv/Scripts/python.exe -m pip install -r Proyectos/requirements.txt`. En cada guía local, usa el Python de ese entorno. Para los experimentos que escriben pesos usa una copia del proyecto.
