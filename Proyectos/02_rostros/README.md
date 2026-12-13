# Reconocimiento facial

Los tres métodos de los [apuntes](https://ealcaraz85.github.io/IA.io/) reciben el mismo rostro alineado. YuNet localiza la región y cinco puntos de referencia. Cada reconocedor decide por separado. Puede responder Desconocido. Una cara ajena todavía puede pasar el filtro.

## Presentación desde la raíz

~~~bash
bash Proyectos/ubuntu.sh evaluado
bash Proyectos/ubuntu.sh auditar
bash Proyectos/ubuntu.sh 2
~~~

Prueba una foto nueva o un video y usa la opción de cámara. Las fotos de fuentes/ejemplos sirven para comprobar el flujo. Las capturas antiguas en fuentes/evidencia_inicial son históricas.

| Método | Entrada | Aciertos con rechazo normal sobre 1,000 pruebas |
|---|---|---|
| Eigenfaces, componentes principales | 24 × 24 | 624 |
| Fisherfaces, discriminación por clase | 20 × 20 | 804 |
| LBPH, histogramas de textura local | 100 × 100 | 847 |

[mejora_cinco](evidencia/mejora_cinco/informe.json) usó 800 recortes por persona para ajustar y reservó 200 de otro video para medir. [completo_cinco](evidencia/completo_cinco/informe.json) incorporó después los 5,000 y conserva esos umbrales. El porcentaje de referencia pertenece a la evaluación previa. Las distancias tienen escalas distintas. El corte normal usa el percentil 95 de los aciertos de calibración por sesiones. Rechazo estricto reduce el límite, con riesgo de descartar rostros conocidos.

## Cómo se construye

En una copia privada con la estructura dataset/alias/{entrenamiento,prueba} y origen.csv, activa el entorno y entra en esta carpeta.

~~~bash
python comparar.py
python auditar.py
python completar.py
python app.py
~~~

comparar.py recalcula las tres calibraciones y sobrescribe resultado/mejora_cinco. auditar.py permite contrastar las predicciones con los recortes. completar.py vuelve a entrenar en resultado/completo_cinco. Los JSON públicos son una copia de la evaluación entregada.

Para una colección nueva, usa cinco videos por alias dentro de fuentes, por ejemplo ana_1.mp4 a ana_4.mp4 y ana_prueba.mp4. Ejecuta `python registrar_videos.py ana`, revisa las cinco hojas de resultado/revision_ana_1 y solo si son correctas ejecuta `python registrar_videos.py ana --incorporar`. Para omitir un intervalo puedes generar otra propuesta con `--revision 2 --omitir 1 10 15` y luego usar la misma revisión al incorporar. Repite con los demás alias antes de comparar. El registro uniforme elige 200 por clip. Los lotes históricos tuvieron selección manual y cupos distintos para Germán y Luisito. Su registro exacto está en origen.csv, con german_2 reservado.

## Mapa

- registrar_videos.py selecciona y registra los recortes. rostros.py controla grupos, huellas y modelos.
- yunet.py descarga o verifica el detector de [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) y alinea. preparacion.py normaliza la iluminación y el tamaño.
- foto.py carga el formato de cada método y aplica el límite individual. app.py coordina las entradas y la ventana. Las etiquetas del archivo nunca deciden la identidad.
