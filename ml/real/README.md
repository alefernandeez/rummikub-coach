# Afinado con vídeos reales del juego de casa (26-dic-2026)

Supervisión débil: se escriben a mano los sets de la mesa y el atril **una sola vez por vídeo**
(`GT` y `RACK` en `label_video.py`). En cada fotograma, cada grupo de detecciones se empareja con el
set conocido más probable (escaleras: tramo contiguo en cualquier sentido; grupos: asignación húngara
de colores). Lo que queda lejos de toda ficha conocida en la mitad cercana del fotograma se usa como
ejemplo de "no es ficha" (el estampado del mantel daba muchos falsos positivos).

`fused.py` reconstruye las redes en PyTorch a partir de los ONNX (BatchNorm ya fusionada), así se
puede seguir afinando aunque se pierdan los `.pt`.

| Prueba | Original (solo sintético) | Afinado |
|---|---|---|
| Atril, 2.º vídeo (no visto) | 53 % | 81 % |
| Falsos positivos en el mantel | 70/195 | 9/195 |
| Foto 19-nov, mesa | 39/53 | 37/53 |
| Foto 26-dic, atril | 5/8 | 4/8 |

Problema conocido: con luz cálida, el naranja se confunde con el amarillo (6 naranja → amarillo).

## Ronda 2: tres vídeos (26-dic-2026)

Vídeos 1 y 3: mesa + atril; vídeo 2: solo atril. Se aparta el final de cada vídeo para medir.
Las etiquetas apartadas salen del detector anterior (sesgo a su favor), por eso se comprueba también con
fotos etiquetadas a mano y con el atril del vídeo 2 comparado con sus 7 fichas reales.

| Prueba | Original | Ronda 1 | Ronda 2 (subida) |
|---|---|---|---|
| Vídeo 1 apartado | 77 % | 97 % | 89 % |
| Vídeo 2 apartado | 64 % | 92 % | 97 % |
| Vídeo 3 apartado (18 sets) | 73 % | 87 % | 98 % |
| Mantel: falsos positivos | 37/100 | 4/100 | 0/100 |
| Foto 19-nov, mesa (fichas inventadas) | 39/53 (4) | 37/53 (1) | 39/53 (0) |
| Atril vídeo 2, fichas reales (20 fotogramas) | 32 | — | 46 |

Arreglo de lógica: una ficha casi simétrica (11) hacía dudar al detector de giro; se giraba por una
milésima y el filtro de crema la descartaba. Ahora solo se gira si la lectura girada es claramente mejor (+0,05).
