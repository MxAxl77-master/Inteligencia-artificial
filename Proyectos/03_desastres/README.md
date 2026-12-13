# Clasificación de cinco desastres naturales

Desde la raíz ejecuta `bash Proyectos/ubuntu.sh 3`. Selecciona una foto, video o cámara. Con el paquete privado puedes elegir videos/sin nombre.mp4. En Más puedes consultar la evaluación. El programa clasifica la escena completa. No dibuja la ubicación del desastre ni emite alertas de seguridad.

## Entrenamiento y resultados

Se implementó una CNN basada en ResNet-50 con [pesos de PyTorch](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) preentrenados en ImageNet. modelos/base.pt conserva el extractor sin la capa original, almacenado en media precisión y cargado en precisión simple. modelos/resnet.pt contiene la capa aprendida de cinco salidas. Es una aplicación de [redes convolucionales](https://ealcaraz85.github.io/IA.io/#org9888a8f) mediante transferencia. La arquitectura fue una elección de implementación.

El [inventario](fuentes_6000.csv) identifica 1,200 archivos por clase, 5,033 para ajuste, 429 para validación y 538 para prueba. Hay 5,056 imágenes de colecciones, 611 vistas aéreas, 248 fotogramas y 85 variantes de entrenamiento. Hay escenas relacionadas y etiquetas de consecuencias del evento. Se eligió por pérdida de validación la época 5 con peso relativo 0.025 para las fuentes adicionales antes de equilibrar clases.

| Clase | Aciertos / prueba |
|---|---|
| Tornado | 95 / 125 |
| Tsunami | 87 / 103 |
| Incendio | 112 / 125 |
| Terremoto | 48 / 60 |
| Inundación | 78 / 125 |

La clasificación directa obtuvo 420/538 (78.07 %). El experimento anterior con MobileNet logró 402/538. La mejora global incluye un retroceso en inundación de 85 a 78. Consulta [métricas](modelos/resnet.json), [predicciones](modelos/prueba.csv) e [informe](modelos/informe.html).

En video se promedian hasta cinco predicciones, reiniciando el promedio ante cambios fuertes. Por debajo de 0.75 se indica incierto. El porcentaje es una puntuación de la red. El aviso de oscilación mide cambios de dirección del movimiento global, que también pueden venir de la cámara. No altera la clase. El [registro del video](evidencia/video.csv) conserva las cinco puntuaciones. El video se usó para diagnóstico, sin etiquetas temporales verificadas. Persisten confusiones entre agua, escombros y escenas urbanas.

## Reproducir con el entorno activo desde esta carpeta

~~~bash
python app.py --umbral 0.60
python dataset_ampliado.py
python entrenar.py --salida salidas/nuevo
python app.py --modelos salidas/nuevo
~~~

El primer comando permite comparar un criterio más permisivo. El segundo revisa los JPEG y SHA-256. El tercero requiere el dataset privado y una carpeta de salida vacía. Puede tardar en CPU. dataset_ampliado.py admite --exportar datos.zip e --importar datos.zip para el formato específico del dataset. El paquete completo de Ubuntu se descomprime por separado.

redes.py define los bloques, el preprocesamiento y la predicción. entrenar.py ajusta una capa con AdamW y genera los resultados con informe.py. analizar.py administra entradas, tiempo, movimiento, CSV y salida anotada. app.py dibuja el visor y maneja los controles.

## Fuentes y créditos


- Chen, Liu, Fadillah, Lai y Liu (2026). [XWOD](https://arxiv.org/abs/2605.11521), [colección original](https://www.kaggle.com/datasets/kuantinglai/exwod) y [versión empleada](https://www.kaggle.com/datasets/huseyincavus/xwod-extreme-weather-chen2026). Las imágenes XWOD adaptadas para esta práctica conservan [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Uso no comercial. La selección, reducción, conversión y muestra temporal son cambios de esta práctica.
- NOAA National Centers for Environmental Information. [Natural Hazards Image Database](https://doi.org/10.7289/V5154F01). Consulta del 12 de diciembre de 2026. Los créditos de autores y organismos cuando figuran en la colección se conservan en fuentes_6000.csv. Consulta las condiciones de cada foto antes de distribuirla.
- [Natural Disaster Image Dataset de Alex1994](https://www.kaggle.com/datasets/alex1994/natural-disaster-image-dataset). Se adaptó tamaño y formato de imágenes de entrenamiento.
- [Geospatial Information Authority of Japan](https://maps.gsi.go.jp/). Ortofotos de 2011 y selección geográfica de zonas inundadas. [Wikimedia Commons](https://commons.wikimedia.org/). Los enlaces, autores y créditos están en fuentes_6000.csv. Comprueba las condiciones de cada fuente antes de redistribuir el material.
