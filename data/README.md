# Datos de entrenamiento

## `data/seed/` (va en el repo, ~2,1 MB)

| Fichero | Qué es | Licencia |
|---|---|---|
| `quijote.txt` | *El ingenioso hidalgo don Quijote de la Mancha*, Miguel de Cervantes (1605/1615), sin la cabecera de Project Gutenberg | Dominio público (texto de [Project Gutenberg #2000](https://www.gutenberg.org/ebooks/2000)) |
| `moderno.txt` | Texto propio, escrito para este proyecto: frases cortas y repetitivas en español moderno que le dan voz al modelo y sirven de ejemplo de "material nuevo" | MIT, igual que el repo |

`quijote.txt` se regenera con `python data/download.py --force`.
No se redistribuye el eBook de Gutenberg, solo el texto de Cervantes, que está
en dominio público.

## Añadir tu propio corpus

Cualquier carpeta con `.txt` o `.md` vale:

```bash
python -m gravity train --data mis-libros/ --steps 8000
python -m gravity learn --data mis-notas/ --weights weights/gravity-0.6m.npz
```

Consejos para un modelo de 0,6 M de parámetros:

- 1–5 MB de texto ya dan resultados legibles; más datos no arreglan un modelo
  demasiado pequeño, solo lo saturan.
- Mejor texto repetitivo y de estilo uniforme que una mezcla de veinte estilos.
- Los ficheros se concatenan con una línea en blanco entre ellos: el modelo ve
  el corpus como un único flujo de bytes.
