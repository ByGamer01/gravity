# Datos de entrenamiento

## `data/seed/` (va en el repo, ~2,1 MB)

| Fichero | Qué es | Licencia |
|---|---|---|
| `quijote.txt` | *El ingenioso hidalgo don Quijote de la Mancha*, Miguel de Cervantes (1605/1615), sin la cabecera de Project Gutenberg | Dominio público (texto de [Project Gutenberg #2000](https://www.gutenberg.org/ebooks/2000)) |
| `moderno.txt` | Texto propio, escrito para este proyecto: frases cortas y repetitivas en español moderno que le dan voz al modelo y sirven de ejemplo de "material nuevo" | MIT, igual que el repo |

## `data/chat/` (31 kB, para el modelo conversacional)

118 pares de pregunta y respuesta en español, con marcas de turno:

```text
<usuario> hola
<gravity> hola. soy gravity, una ia pequeña y local. ¿qué necesitas?
```

Van veinte copias con el orden rotado (209 kB) porque con menos peso el
modelo aprende las marcas `<usuario>` y `<gravity>` pero no la asociación
pregunta → respuesta: se midió y salía Quijote. El checkpoint
`gravity-chat.npz` es el modelo base continuado **solo** con esta carpeta
(1.200 pasos, 0,08 bits/byte: se lo sabe de memoria) y por eso responde.
Fuera de los 118 pares improvisa con lo que aprendió antes, y a veces se nota.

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
