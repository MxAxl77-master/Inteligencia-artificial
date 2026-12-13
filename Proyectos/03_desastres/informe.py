from pathlib import Path
import json
from redes import METODOS


def curva(filas, clave, titulo):
    maximo = 1 if clave == "exactitud" else max(f[k] for f in filas for k in (clave,clave+"_val"))*1.05
    svg = [f'<svg viewBox="0 0 460 240" role="img" aria-label="{titulo}">']
    for i in range(5):
        y = 193 - 40*i
        svg.append(f'<path d="M55 {y} H443" stroke="#d9e4e9"/><text x="6" y="{y+4}">{maximo*i/4:.2f}</text>')
    for k, color in [(clave,"#00766d"),(clave+"_val","#cb5725")]:
        puntos = " ".join(f"{55+388*i/max(1,len(filas)-1):.1f},{193-160*f[k]/maximo:.1f}"
                          for i,f in enumerate(filas))
        svg.append(f'<polyline points="{puntos}" fill="none" stroke="{color}" stroke-width="3"/>')
    svg.append(f'<text x="53" y="215">1</text><text x="220" y="215">Época</text><text x="430" y="215">{len(filas)}</text></svg>')
    return f'<div><strong>{titulo}</strong>{"".join(svg)}</div>'


def tabla(titulos, filas):
    cuerpo = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in fila)+"</tr>" for fila in filas)
    return "<table><thead><tr>"+"".join(f"<th>{s}</th>" for s in titulos)+"</tr></thead><tbody>"+cuerpo+"</tbody></table>"


def generar(resultados, salida):
    html = """<!DOCTYPE html><html lang="es"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Evaluación de desastres</title>
<style>
body{background:#f1f5f6;color:#162e43;font:16px/1.5 system-ui;margin:4% auto;width:min(96%,1000px)}
article,header{background:white;padding:3%;margin:2% 0;border-radius:14px;overflow:auto}
h1,h2{line-height:1.15}h2,b{color:#00766d}strong{color:#193d53}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.42em;border-bottom:1px solid #dae3e6}
th{background:#e5f3f1}td:first-child,th:first-child{text-align:left}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px}
svg{width:100%;font-size:13px;fill:#335269}small{color:#435c6a}
@media print{body{width:100%;font-size:12px}article{break-before:page}}
</style><header><small>IA &nbsp; / &nbsp; PROYECTO 03</small><h1>Clasificación visual de desastres</h1>
<p>ResNet-50 con una capa final de cinco clases. Cada imagen recibe una de cinco etiquetas.
La demostración puede abstenerse por baja confianza. Esta evaluación cuenta todas las predicciones, sin umbral.</p>"""
    clases = resultados[0]["clases"]
    html += tabla(["Partición",*clases,"Total"],[[g,*v,sum(v)] for g,v in resultados[0]["cantidades"].items()])
    html += """<p>El mejor punto de cada red se elige por la menor pérdida de validación. Las versiones sucesivas se compararon sobre las mismas fotos de prueba. Para una evaluación nueva conviene reservar otros eventos.</p>
<p>Las etiquetas corresponden a escenas asociadas con cada evento. Los daños de tsunamis y terremotos pueden parecerse.
Una sola imagen no confirma el origen de un desastre. Esta práctica carece de uso operativo.</p></header>"""
    for r in resultados:
        titulo = METODOS[r["metodo"]]
        html += f'<article><h2>{titulo}</h2><p>Exactitud en prueba <b>{r["exactitud"]:.2%}</b> · Época elegida {r["epoca_elegida"]} · F1 macro {r["reporte"]["macro avg"]["f1-score"]:.3f}</p>'
        if "peso_fuentes_adicionales" in r:
            html += f'<p>Peso relativo de NDI, GSI y Commons en el ajuste de la capa final: {r["peso_fuentes_adicionales"]:g}. Se equilibra el peso total por clase.</p>'
        html += '<p><b>Entrenamiento</b> &nbsp; <b style="color:#cb5725">Validación</b></p><section>'
        html += curva(r["historial"],"exactitud","Exactitud")+curva(r["historial"],"perdida","Pérdida")+"</section>"
        html += tabla(["Clase","Precisión","Sensibilidad","F1","Ejemplos"],
                      [[c,*[f'{r["reporte"][c][k]:.2%}' for k in ("precision","recall","f1-score")],
                        int(r["reporte"][c]["support"])] for c in clases])
        html += "<p>La precisión pregunta cuántas predicciones de esa clase eran correctas. La sensibilidad indica cuántos ejemplos reales de la clase se recuperaron. F1 combina las dos.</p>"
        html += "<h3>Matriz de confusión</h3><p>Cada fila es la clase real y cada columna la predicción. La diagonal cuenta aciertos.</p>"
        html += tabla(["Real / predicha",*clases],[[c,*v] for c,v in zip(clases,r["matriz"])])+"</article>"
    (salida / "informe.html").write_text(html+"</html>",encoding="utf-8")


if __name__ == "__main__":
    ruta = Path(__file__).resolve().parent / "modelos"
    generar([json.loads((ruta / (m+".json")).read_text(encoding="utf-8")) for m in METODOS],ruta)
