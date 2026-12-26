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
