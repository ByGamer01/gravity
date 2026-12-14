# Gravity — ficha del modelo

Un modelo de lenguaje diminuto en español, entrenado desde cero con [`gravity`](../README.md). **El modelo se llama Gravity**; los sufijos de los ficheros (`-chat`, `-moe`, `-kda`) dicen qué se le hizo a ese checkpoint, no son modelos distintos.

| | |
|---|---|
| Parámetros | **644.224** |
| Arquitectura | Transformer decodificador (GPT), pre-norm, GELU, cabeza atada a los embeddings |
| Capas / cabezas | 3 / 4 |
| `d_model` / `d_ff` | 128 / 512 |
| Contexto | 1024 bytes, sin posiciones aprendidas (NoPE); el anterior, de 128 con posiciones, queda como `gravity-pos128.npz` |
| Vocabulario | 256 (bytes, sin tokenizer) |
| Pesos | `gravity.npz`, int8 con escala por tensor, **588 kB** |
| Entrenamiento | 15.000 pasos × 24 secuencias × 128 bytes = **46,1 M tokens** (21 pasadas sobre 2,1 MB de texto) |
| Tiempo de entrenamiento | **29,8 min** en un MacBook Pro (CPU, NumPy) |
| Pérdida de validación | 1,195 → **1,725 bits/byte** |
| Perplejidad por byte | ≈ 3,3 |
| RAM en inferencia | **≈ 54 MB** de pico |
| Velocidad | ≈ 2.600 bytes/s en CPU del portátil, máquina sola (≈ 0,4 ms por byte) |

## Datos

- `data/seed/quijote.txt`: *Don Quijote de la Mancha*, Cervantes (dominio público), 2,1 MB.
- `data/seed/moderno.txt`: 3,9 kB de texto propio en español moderno, escrito para darle voz al modelo.

Validación: los últimos 131.072 bytes del corpus, que el modelo nunca vio en entrenamiento.

## Para qué sirve

Escribir español con la voz de esos dos textos, y servir de banco de pruebas reproducible: entrenar, evaluar, aprender texto nuevo y medir. No responde preguntas ni conoce hechos del mundo.

## Cómo cargarlo

```bash
python -m gravity "En un lugar de la Mancha" --weights weights/gravity.npz --max-tokens 200
```

```python
from gravity.io import load
from gravity import model as M
from gravity.tokenizer import encode, decode

params, cfg, meta = load("weights/gravity.npz")
texto = decode(M.sample(params, cfg, encode("Hola"), max_new_tokens=120, seed=1)[0])
```

## El mismo Gravity, conversando

`gravity-chat.npz` es el mismo modelo continuado solo con `data/chat` (118 pares
pregunta/respuesta, 1.200 pasos, 0,08 bits/byte). Responde de memoria a esos
pares y no generaliza fuera de ellos. Se usa con `--chat`:

```bash
python -m gravity --chat "quién eres" --weights weights/gravity-chat.npz
```

## El mismo Gravity, con mezcla de expertos

`gravity-moe.npz` es la misma red con la mezcla de expertos latente inspirada en Kimi K3 (8 expertos, top-2, latente 48, experto compartido a 256):

| | densa | MoE |
|---|---|---|
| Parámetros | 644.224 | 711.952 |
| Peso en disco | 519 kB | 640 kB |
| Validación | **1,725 bits/byte** | 1,743 bits/byte |
| Generación (Mac, CPU) | **932 bytes/s** | 716 bytes/s |

Con 15.000 pasos cada uno, la versión densa es mejor y más pequeña. El MoE se queda en el repo como banco de pruebas de la idea, no como recomendación.

## El mismo Gravity, con la atención de Kimi K3 (KDA)

`gravity-kda.npz` es Gravity con el bloque de KDA y el MoE latente con SiTU-GLU: estado recurrente fijo en vez de atención con softmax, sin caché KV. `gravity-kda-chat.npz` es ese mismo modelo continuado con `data/chat`, y `gravity-kda-chat-v2.npz` sale de pasarle `evolve`.

| | densa | KDA (K3) |
|---|---|---|
| Parámetros | 644.224 | 660.712 |
| Peso en disco | 519 kB | 590 kB |
| Validación (18,4 M bytes de presupuesto) | 1,789 bits/byte | **1,781 bits/byte** |
| Entrenar esos 18,4 M bytes | 7,5 min | 27,9 min |
| Generación (Mac, CPU) | ≈ 2.600 bytes/s | ≈ 650–780 bytes/s |

A este tamaño el medio por ciento de validación no paga el coste; lo que KDA aporta es contexto largo con estado constante, y el contexto de Gravity hoy son 128 bytes. Los detalles, en el [README principal](../README.md#kimi-k3-pieza-a-pieza).

## Licencia

MIT, igual que el código. Puedes usarlo, copiarlo, modificarlo y volver a entrenarlo; se agradece mención a Shacortes y ByGamer01.
