# Estilos de imagen

## Una fotografía y dos filtros

Ejecuta `bash Proyectos/ubuntu.sh 4` desde la raíz o abre [Dos_estilos.ipynb](Dos_estilos.ipynb) en Google Colab con CPU. Selecciona una imagen, elige Mosaico o Candy, genera y guarda. Repite con el otro estilo. app.py administra la ventana y estilos.py verifica y ejecuta los modelos [ONNX Fast Neural Style](https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style). Son redes ya entrenadas. La imagen personal de la práctica se conserva fuera de Git.

## Dos entrenamientos LoRA en Colab

| Estilo | Cuaderno ejecutado | Datos | Evidencias |
|---|---|---|---|
| Papel recortado | [Papel](Papel_LoRA.ipynb) | [18 dibujos](dataset/) | [Resultados](evidencia/papel/) |
| Tinta | [Tinta](Tinta_LoRA.ipynb) | [18 dibujos](dataset_tinta/) | [Resultados](evidencia/tinta/) |

1. Abre [Colab](https://colab.research.google.com/), sube el cuaderno y selecciona GPU en Entorno de ejecución. Trabaja en una sesión nueva por estilo.
2. Ejecuta en orden con el triángulo de cada bloque de código. Instala las dependencias. Si se solicita reinicio, continúa desde la comprobación de CUDA. Comprueba que hay una GPU.
3. Las celdas %%writefile crean scripts en la sesión. La siguiente celda de cada sección los ejecuta. Verifica la ilustración y su descripción. El cuaderno reconstruye el conjunto de dibujos.
4. Ejecuta entrenar.py desde el cuaderno y espera a que alcance 300 pasos. Se congeló [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) y se entrenaron 797,184 parámetros por adaptador de rango 4. Cada corrida usó una T4 y 18 dibujos a 512 × 512.
5. Ejecuta generar.py con el mismo texto y semilla para A (base) y B (con LoRA). Inspecciona texto, capas y cambio. La entrada de cambio es una generación previa del modelo base. La fuerza 0.82 permite modificar incluso la composición.
6. Escribe las observaciones, ejecuta la descarga, guarda también el cuaderno con las salidas y abre el ZIP antes de cerrar la sesión.

En cada carpeta de evidencia hay capturas, entrenamiento.json, perdida.csv, evaluacion.md, comparaciones y modelo_lora con los pesos del adaptador. Para usar esos pesos hace falta el modelo base. Los archivos del repositorio reproducen los experimentos con el código en las propias celdas. Las exportaciones originales sin limpieza de comentarios se conservan en el paquete privado.

Los dos ajustes muestran cambios de trazos, colores y composición. También aparecen artefactos como círculos duplicados y cambios de escala. La comparación es cualitativa. [Apuntes de la práctica](https://ealcaraz85.github.io/IA.io/#orgac57a54).
