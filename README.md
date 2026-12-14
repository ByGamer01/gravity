# Gravity

**Una IA local diminuta.** 660.712 parámetros, **590 kB** de pesos, **41 MB de RAM**, cero dependencias más allá de NumPy, corriendo en un portátil, un Linux viejo o una Raspberry Pi. **Un solo modelo**: la atención es KDA y el MLP es un MoE latente con SiTU-GLU, el bloque de Kimi K3.

Sin PyTorch, sin CUDA, sin tokenizer, sin nube. El fichero que genera el texto son 300 líneas de NumPy con la forward y la backward escritas a mano.

**Autores:** [Shacortes](https://github.com/Shacortes) y [ByGamer01](https://github.com/ByGamer01) · **Licencia:** MIT (código y pesos) · **Pesos abiertos:** [`weights/gravity.npz`](weights/) — un único fichero, 590 kB, sin variantes: escribe y conversa con el mismo modelo

```console
$ python3 -m pip install numpy
$ python3 -m gravity "En un lugar de la Mancha" --seed 42
En un lugar de la Mancha, y aun continuar por vuestra merced la historia, el mostrano
en la armar a juribir a que debe de estar por atención, sin el caballero
verano: me llamo la dio con numpy: pip destos libros que se pres
```

Esa es la salida literal del modelo que va en `weights/` (temperatura 0,8, `--seed 42`): español con la sintaxis del Quijote, frases que se sostienen de una en una y una idea que se pierde a las tres líneas. Es exactamente lo que hay en 660.712 parámetros, sin adornos.

---

## Por qué existe

Los modelos de lenguaje se han vuelto enormes, y con ellos la idea de que "IA local" significa *casi* local: 4 GB de pesos, GPU, veinte minutos de descarga. Gravity va al otro extremo a propósito:

- **Cabe en una Raspberry Pi Zero** y no necesita internet para nada.
- **Se puede entrenar desde cero en media hora** en un portátil normal, en CPU.
- **Se puede leer entero** en una tarde. No hay magia escondida en una librería.
- **Aprende texto nuevo** en el dispositivo, con un freno que impide que se estropee, y deja registro de cada intento.

Es un juguete educativo serio: reproducible, medido y honesto sobre lo que no sabe hacer.

## Qué es y qué no es

| Es | No es |
|---|---|
| Un modelo de lenguaje de 0,6 M de parámetros entrenado con 46 M de tokens de español | Un asistente que responde preguntas |
| Un experimento reproducible de punta a punta (~30 min de CPU) | Un sustituto de ChatGPT |
| Una implementación didáctica de un Transformer (atención, LayerNorm, AdamW) | Un producto |
| Un bucle de aprendizaje continuo con evaluación antes/después | Un modelo que "se mejora solo" sin supervisión |

Sabe escribir español con la voz del Quijote y de las frases con las que lo entrenamos. **No sabe hechos**: si le preguntas quién descubrió América, improvisará algo con la misma seguridad con la que describe un molino. Eso es exactamente lo que cabe en 644.224 parámetros, ni más ni menos.

## Cómo funciona

Tokenizar por bytes es la decisión que hace todo lo demás posible: **256 símbolos, sin fichero de vocabulario, sin OOV, sin normalización Unicode**. Cualquier idioma, cualquier emoji, cualquier fichero de texto se convierte en bytes y el modelo los predice uno detrás de otro.

```
bytes → wte[idx] + wpe[pos]
      → [ LayerNorm → atención causal → +residual
          LayerNorm → MLP (GELU) → +residual ] × 3
      → LayerNorm → logits = h · wteᵀ        (cabeza atada a los embeddings)
```

| Hiperparámetro | Valor |
|---|---|
| Vocabulario | 256 (bytes) |
| Contexto | 128 bytes |
| `d_model` / `d_ff` | 128 / 512 |
| Capas / cabezas | 3 / 4 |
| Parámetros | **644.224** |

La implementación completa está en [`gravity/model.py`](gravity/model.py): forward, backward a mano y muestreo. [`gravity/optim.py`](gravity/optim.py) es AdamW con decaimiento desacoplado y recorte global de gradiente. Nada más.

Con `--arch k3` el bloque entero cambia: **KDA** en vez de atención con softmax, **RMSNorm sin sesgo**, y **MoE latente con SiTU-GLU** en vez del MLP GELU. Está implementado y medido en [Gravity con la arquitectura de Kimi K3](#gravity-con-la-arquitectura-de-kimi-k3-pieza-a-pieza).

Los pesos se guardan **int8 con una escala por tensor** (`gravity/io.py`): 0,83 bytes por parámetro en vez de 4, y la pérdida en calidad es inferior a 0,01 bits/byte.

## Números medidos

| Medida | Valor (MacBook Pro, CPU, NumPy) |
|---|---|
| Parámetros | **660.712** |
| Checkpoint en disco | **590 kB** (int8 + una escala por tensor) |
| RAM de pico en inferencia | **41 MB** |
| Velocidad escribiendo | **≈ 1.190 bytes/s** con el estado recurrente (antes 106–700: ver abajo) |
| Validación, corpus + diálogo | **1,832 bits/byte** en el conjunto mezclado |
| Validación, solo Quijote | **1,860 bits/byte** |
| Validación, solo diálogo | **0,213 bits/byte** |
| Carga del checkpoint | 0,03 s |

Cifras reales de `make bench` y `make eval`, no estimaciones. En una Raspberry Pi el mismo `make bench` te dará las tuyas: espera entre 10 y 30 veces menos velocidad que aquí y la misma RAM, porque el modelo no cambia, solo el procesador.

Todo está en [`gravity/bench.py`](gravity/bench.py) y [`gravity/eval.py`](gravity/eval.py); se reproduce con `make bench` y `make eval`.

## Cuánto puede crecer Gravity

Dos cosas que se confunden y no son lo mismo:

- **Más datos no hacen más grande el modelo.** El tamaño lo fijan `d_model`, `n_layer` y el ancho del MLP; el corpus no toca esos números. Meter 30 MB de texto en 644.224 parámetros deja 644.224 parámetros: mejora lo que sabe con ese tamaño (hasta que deja de memorizar), no su tamaño.
- **El fichero no es la RAM.** `weights/gravity.npz` ocupa 519 kB porque está en int8, pero al cargar se desquantiza a float32: **4 bytes por parámetro** en memoria. Y debajo hay un suelo fijo de ~27 MB por Python + NumPy, que se paga una vez y no crece con el modelo.

Medido con [`scripts/medir_tamanos.py`](scripts/medir_tamanos.py) en el MacBook. Cada caso va en un proceso que **solo carga y escribe**, como haría una Raspberry; la RAM no depende de la carga de la máquina, la velocidad sí, así que va en «veces más lento que el de hoy»:

| Tamaño | Parámetros | Fichero (int8) | RAM de pico | Velocidad |
|---|---|---|---|---|
| Python + NumPy, sin modelo | — | — | **27 MB** | — |
| el de hoy | 644.224 | 519 kB | **47 MB** | 1× |
| | 4.837.376 | 4,1 MB | 92 MB | 5× más lento |
| | 7.521.280 | 6,3 MB | 125 MB | 6× |
| | 14.343.936 | 11,9 MB | 176 MB | 10× |
| | 31.721.472 | 26,3 MB | 345 MB | 18× |
| | 48.087.936 | 39,9 MB | 496 MB | 31× |

Qué significa para una Raspberry con 1–2 GB, partiendo de que el modelo de hoy hace ~2.600 B/s en el MacBook en reposo (unos 600 en una Pi 4):

- **Hasta ~12 M de parámetros** (176 MB) va cómodo: unas diez veces más lento que hoy, o sea 60–80 B/s en una Pi 4: una frase corta en 2–3 segundos.
- **30 M** (345 MB) cabe en 1 GB, pero son 18 veces más lento: ~30 B/s en la Pi, una frase en 5–7 segundos. Se puede, se nota.
- **50 M** (496 MB) entra en 2 GB y sobra RAM; 31 veces más lento, ~20 B/s en la Pi y una frase en 10 segundos. Aquí el límite ya no es la memoria, es el procesador.
- **Menos de 27 MB de RAM no es posible con esta implementación**: ese es el suelo de Python + NumPy, no de Gravity. Para bajar de ahí habría que reescribir la inferencia en C, y entonces el modelo de 644 k sí cabría en unos pocos MB.

La conclusión práctica: con 1–2 GB de Raspberry la RAM sobra; el presupuesto lo pone la **velocidad**, y el sitio donde está el salto de calidad es el corpus, no las capas. Por eso el plan es 3–12 M de parámetros con decenas de MB de texto, y el 0,6 M de hoy se queda como la versión que corre en cualquier sitio.
## Acordarse de ti al momento

Aprender en los pesos es lento y el examen puede rechazarlo; un asistente personal tiene que acordarse ya. Antes de llamar al modelo, Gravity mira su memoria (`gravity/recuerdos.py`, en `~/.gravity/recuerdos.json`, solo en tu máquina):

```
> me llamo David                → encantado, David. me acuerdo.
> mi color favorito es el azul  → apuntado: tu color favorito es el azul.
> recuerda que Toby es mi perro → apuntado: Toby es mi perro.
> ¿qué sabes de mí?             → esto sé de ti: …
> ¿quién escribió el Quijote?   → (lo que diga el modelo)
> no, fue Cervantes             → entendido: «fue Cervantes». la próxima vez lo diré así.
> quien escribio el quijote     → fue Cervantes
> olvida lo que sabes de mí
```

Y cuando no sabe algo, lo dice:

```
> ¿quién ganó el mundial de 1982?
no lo sé. si me dices la respuesta, me la guardo.
> Italia
gracias, me lo guardo: «Italia». la próxima vez te lo digo.
> ¿quién ganó el mundial de 1982?
Italia
```

Para decidir si sabe, Gravity genera la respuesta sin enseñarla y mide cuánto le ayuda la pregunta (bits/byte de la respuesta sin la pregunta menos con ella). Si apenas le ayuda (menos de 0,3), es relleno que diría igual a cualquier cosa, y dice «no lo sé». Todo lo que aprende así se escribe también en `~/.gravity/MEMORY.md`, legible a simple vista.

La corrección también entra en el material del autopiloto, así que con el tiempo pasa a los pesos. Funciona igual en la terminal, en la ventana del móvil y en Telegram.

## Aprender de sus errores, uno por uno

```bash
python -m gravity corregir "¿quién eres?" \
    --mal "soy un caballero andante" --bien "soy Gravity, un modelo local"
```

Eso apunta el fallo en `weights/errores.jsonl` (pregunta, respuesta mala, respuesta buena) y escribe la corrección como un par de conversación en `data/chat/correcciones.txt`, que es texto de entrenamiento como cualquier otro. Con `--aplicar` la entrena en el momento, con el mismo examen de siempre.

Con `--solo-ultima-capa` solo se mueve la última capa. En el modelo publicado es lo único que hace cambiar la respuesta («¿para qué sirve Troko?» → «Troko es un robot de escritorio…»), pero ese cambio cuesta 0,06–0,08 bits/byte de repaso y el freno (0,05) lo rechaza: con 0,66 M parámetros, meter un hecho suelto en los pesos siempre hace olvidar algo. Para lo inmediato está la memoria de arriba.

Dos decisiones que no son de estilo:

- **No se entrena con la respuesta mala.** Entrenar con lo que estuvo mal enseña a repetirlo; lo que se aprende es la corrección. El error se guarda para poder leerlo y contarlo, no para el gradiente.
- **Una corrección sola casi nunca pasa el examen** a este tamaño, y el reparto del buffer importa tanto como el paso. Con 3,9 kB de material nuevo (la corrección incluida), repaso de `data/mixto`, 200 pasos a `lr 1·10⁻⁴` y tolerancia 0,05:

| material nuevo en el buffer | lo nuevo | repaso | veredicto |
|---|---|---|---|
| mitad (`--ratio 0.5`) | 2,021 → 1,939 bpb | +0,086 | **rechazado** |
| un cuarto (`--ratio 0.25`) | 2,021 → 1,926 bpb | +0,050 | aceptado, al límite |
| un quinto (por defecto) | 2,291 → 2,189 bpb | +0,039 | **aceptado, con margen** |

Por eso `learn` y `corregir --aplicar` van con `lr 1·10⁻⁴`, 200 pasos y un quinto de material nuevo: con la mitad, 4 kB de texto ya estropean el repaso.

- **No hay que pasarlas a mano.** `learn` lee `data/chat/correcciones.txt` por defecto (`--correcciones` para otra ruta) y las añade como material nuevo, mezcladas con el corpus. Antes se guardaban en ese fichero y no se aprendían nunca.

Lo que se aprende se nota en la forma, no en la sabiduría. Con `gravity corregir "quien eres" --bien "soy Gravity, un modelo pequeno que vive en tu ordenador"` y una pasada de `learn`, el modelo base contestaba `seiscientos cuarenta y cuatro mil` a esa pregunta y el aprendido contesta `soy gravity, un modelo de lenguaje diminuto…` (medido: 2,347 → 2,308 bits/byte en el propio par). Sigue sin generalizar —son 660 k parámetros y una frase—, pero deja de responder con el Quijote.

Y un fallo de verdad que salió de aquí y ya está arreglado: `learn`/`aprender` entrenaba **en el sitio**, así que una ronda rechazada dejaba los pesos tocados en memoria —y el servicio seguía sirviéndolos— aunque no se guardaran. Ahora copia antes de entrenar, y hay un test que lo fija (`test_learning_never_mutates_the_weights_it_was_given`).

## Que aprenda de lo que le des, y que sirva a otras IAs

Esto es lo que hace a Gravity un modelo **tuyo** y no un fichero de pesos: aprende en tu máquina, con tu texto y tu código, y se deja usar por otros programas.

### Aprende solo, de una carpeta

```bash
python -m gravity serve --aprender --vigilar ~/mis-notas --out weights/gravity.npz
```

Cada `--cada` segundos mira esa carpeta y aprende los ficheros nuevos (`.txt`, `.md`, `.dart`, `.py`, `.ts`, `.js`, `.json`, `.csv`, de más de 2 kB). Lo que escribe y lo que aprende va al mismo registro que el resto: `weights/learn-log.jsonl`.

Y aquí está el detalle que importa: **aprende con freno, no a lo loco**. Cada fichero se parte en material y examen; si tras entrenar no sabe más del material nuevo, o si el texto viejo empeora más de 0,05 bits/byte, **los pesos no se tocan** y queda escrito el motivo. Un fichero raro no puede estropear el modelo. Medido en la prueba de arriba: 2,330 → 2,089 bits/byte en lo nuevo, y el repaso de lo viejo también mejoró.

Ojo con la RAM al aprender: generar el modelo de 0,6 M son **45 MB**, pero aprender sube a **~200 MB** de pico (AdamW guarda dos copias del gradiente). Sigue siendo poco, pero no es lo mismo que inferir, y en una Pi conviene aprender de noche o en tandas cortas.

### Que otra IA lo use

`python -m gravity serve` levanta un HTTP en `127.0.0.1:8000` con la biblioteca estándar, sin Flask ni nada que instalar:

```console
$ curl -s localhost:8000/health
{"ok": true, "model": "gravity", "arch": "gpt", "params": 644224, "ram_mb": 45.9, "can_learn": true}

$ curl -s localhost:8000/generate -H 'Content-Type: application/json' \
       -d '{"prompt": "En un lugar de la Mancha", "max_tokens": 40}'
{"text": ", de hierro se\npuede ser en el aire; y a", "bytes": 40, "seconds": 0.089}

$ curl -s localhost:8000/learn -H 'Content-Type: application/json' \
       -d '{"text": "...tus apuntes o tu código..."}'
{"before": {"new_bpb": 2.330}, "after": {"new_bpb": 2.089}, "accepted": true}
```

- `GET /health` — qué modelo, arquitectura, parámetros y RAM.
- `POST /generate` — texto; con `?chat=1` usa las marcas de conversación y las recorta.
- `POST /learn` — solo si arrancas con `--aprender`, y pasa por el mismo examen.
- `--token secreto` exige `Authorization: Bearer secreto`; por defecto escucha solo en localhost.

Con eso, un agente como [`crew`](https://github.com/ByGamer01/crew) o cualquier script puede usar a Gravity como una herramienta local más: preguntarle, pedirle una clasificación o dejarle material para que lo aprenda.

## ¿Puede escribir código?

Sí puede aprender **un idioma**, no puede ser un asistente que programa. La diferencia no es de opinión, es de cuentas.

**Datos que hay en la máquina, limpios de licencia:** el SDK de Dart y el framework de Flutter son BSD-3-Clause; `scripts/corpus_dart.py` saca de ellos **3.356 ficheros y 63,5 MB de Dart real** (quitando cabeceras de licencia y ficheros generados), separados en entrenamiento y validación **por fichero**, no por trozos. Es 30 veces el corpus con el que está entrenado Gravity hoy.

**Lo que cuesta entrenar con eso, medido aquí:** un modelo de 4,87 M a ctx 256 hace **1.019 bytes/s** en el MacBook (con la máquina cargada) → **16 horas por pasada** sobre 63,5 MB. En una T4 de Colab, entre 10 y 20 veces más rápido. Para que 12 M de parámetros aprendan de verdad hacen falta del orden de 250 M bytes vistos (unas 4 pasadas): **un día de GPU**, no una tarde.

**Y el techo, que es lo importante:**

| Tamaño | Qué esperar con código |
|---|---|
| 0,6 M (hoy) | Sabe que hay llaves y `;`. Nada más. |
| 12 M | **Dart con sintaxis correcta**: cierra llaves, declara tipos, usa `Widget` y `build`. A veces acierta una línea; casi nunca un método entero correcto. |
| 100–300 M | Autocompletado útil de líneas cortas en un estilo fijo. Empieza a compilar de vez en cuando. |
| 1–7 B | Ahí ya se puede hablar de "sabe Dart". Es el tamaño de los modelos de código que usas a diario, y son **100.000 veces** estos pesos. |

El motivo es el mismo de siempre: un modelo de 12 M guarda ~12 M números; el idioma Dart en producción, con sus APIs, patrones y errores, no cabe ahí comprimido. Lo que sí cabe es la **forma**: por eso un Gravity de 12 M entrenado con 63 MB de Dart va a parecer Dart de verdad en la pantalla, y va a fallar al compilar en cuanto tenga que recordar una firma.

Lo que **sí** puede hacer Gravity hoy, con 0,6 M y sin GPU, es otra cosa: ser el modelo local barato que clasifica, enruta, formatea o reescribe una frase corta dentro de un flujo más grande (por ejemplo, para [`crew`](https://github.com/ByGamer01/crew)). Eso no necesita 12 M ni 63 MB: necesita una tarea estrecha y medible.

## Instalación

Solo hace falta Python 3.10+ y NumPy.

### Linux (Debian, Ubuntu, Raspberry Pi OS)

```bash
sudo apt install -y python3 python3-numpy      # numpy empaquetado, sin compilar
./scripts/install_linux.sh                      # o a mano, y prueba "Hola"
```

Si prefieres aislarlo:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

### macOS / Windows

```bash
cd gravity
python3 -m pip install -e .     # numpy viene como dependencia
gravity "Hola, Gravity."        # y desde cualquier carpeta
```

En Windows, WSL2 funciona igual que Linux.

### `gravity` frente a `python -m gravity`

Instalado con `pip install -e .`, el comando `gravity` funciona desde cualquier
carpeta y encuentra los pesos del repositorio solo (`--weights`, o la variable
`GRAVITY_WEIGHTS`, mandan si están).

`python -m gravity` solo funciona **desde dentro del repositorio**. Desde `~`,
Python confunde la carpeta `~/gravity` con un paquete y responde:

```text
No module named gravity.__main__; 'gravity' is a package and cannot be directly executed
```

Eso no es un fallo de Gravity: es Python buscando primero en el directorio
actual. Con el paquete instalado (`pip install -e .`), `python3 -m gravity`
también funciona desde fuera, porque el paquete real gana a la carpeta.

## Uso

```bash
python -m gravity                             # abrir la CLI (logo, modelo y `>`)
python -m gravity ui                          # la ventana, en el navegador
python -m gravity ui --movil                  # la misma ventana, para el móvil (con clave)
python -m gravity telegram --chats <id>       # hablarle y recibir avisos por Telegram
python -m gravity -p                          # sin pantalla: solo texto (Raspberry)
python -m gravity "En un lugar" --max-tokens 200 --temperature 0.8 --top-k 40
python -m gravity --chat "hola"              # una respuesta en formato conversación y salir
python -m gravity info                       # qué hay dentro del checkpoint
python -m gravity bench                      # velocidad, memoria, tamaño
python -m gravity eval --data data/seed      # bits por byte
python -m gravity train --help               # entrenar desde cero
python -m gravity learn --data mis-notas/    # aprender texto nuevo
python -m gravity evolve                     # mejorarse solo, con verificador
```

`gravity` a secas (con el paquete instalado) o `python -m gravity` abre la CLI; si la entrada viene de una tubería se comporta como siempre y hace una sola respuesta. Con `make`:

```bash
make sample   # hablar con el modelo
make test     # tests + gradientes numéricos
make train    # entrenar desde cero (~30 min)
make learn    # aprender lo que hayas dejado en data/mis-notas/
make evolve   # el modelo escribe, se filtra sus respuestas y se examina
make bench    # números de esta máquina
```

## Entrenar tu propio Gravity

```bash
python -m gravity train --data mis-libros/ --steps 15000 --batch 24 \
  --d-model 128 --d-ff 512 --n-layer 3 --n-head 4 --ctx 128 --lr 6e-3
```

Tarda lo que tarde tu CPU. En el MacBook donde se entrenó este modelo: 22.000–27.000 bytes/s de entrenamiento, 46 M de tokens en ~33 minutos. Cada 500 pasos evalúa, guarda el mejor checkpoint y apunta todo en un `.log.jsonl` que puedes graficar sin herramientas.

### Con GPU (Colab, NVIDIA)

El mismo código corre en GPU con **CuPy**, sin duplicar nada:

```bash
pip install cupy-cuda12x
GRAVITY_BACKEND=cupy python -m gravity train --d-model 256 --n-layer 6 --ctx 256 ...
```

El backend se elige con la variable `GRAVITY_BACKEND` **antes de arrancar**, y si CuPy falla el programa avisa y sigue en CPU en vez de romperse. Hay un cuaderno listo en [`notebooks/gravity_colab.ipynb`](notebooks/gravity_colab.ipynb) que entrena un modelo de ~3 M de parámetros y te descarga los `.npz`.

Con la [CLI de Colab](https://pypi.org/project/google-colab-cli/) no hace falta abrir el navegador; cada paso es una línea:

```bash
colab new -s gravity --gpu A100
colab ssh -s gravity -- 'git clone -b main https://github.com/ByGamer01/gravity.git && cd gravity && bash scripts/colab.sh perfil'
colab ssh -s gravity -- 'cd gravity && bash scripts/colab.sh datos'      # es + en + código, ~1,1 GB
colab ssh -s gravity -- 'cd gravity && D=384 L=6 E=16 bash scripts/colab.sh entrenar'
colab stop -s gravity    # la máquina gasta unidades mientras exista
```

Medido en una A100 de 40 GB (batch 128, ctx 128): 0,66 M → 34k tok/s; 3,9 M → 17k; 15,7 M → 10k; 37 M → 7k. Con 15,8 M, ctx 256 y batch 256 llega a 21k tok/s; batch 512 no cabe. Ese tamaño pesa 13,5 MB en int8 y en `gravity bench` (Mac M, 300 bytes) usa 187 MB de RAM y escribe 636 bytes/s, frente a 44 MB y 4.650 B/s del publicado: cabe de sobra en una Pi de 1 GB, pero escribe unas 7 veces más despacio.

### Con PyTorch (más rápido en GPU)

CuPy recorre la atención de K3 token a token, y en una A100 eso deja la GPU casi parada. `gravity.torch_train` entrena **el mismo modelo** con PyTorch y calcula KDA por bloques de 16 tokens (la forma WY de la regla delta, como los kernels de K3), con un bucle de T/16 pasos en vez de T:

```bash
pip install torch
python -m gravity.torch_train --data data/grande data/mixto --d-model 384 --n-layer 6 ...   # mismos argumentos que train, más --device
```

Los pesos se llaman igual y se guardan en el mismo `.npz`: PyTorch solo hace falta para entrenar; la Raspberry sigue con NumPy. `tests/test_torch.py` comprueba en float64 que la pérdida, todos los gradientes y el equilibrado de DeepSeek V3 coinciden con los de NumPy, también con compuertas de olvido casi a cero (el modelo entrenado las usa en un 3–30 % de los canales, así que no se pueden recortar para ganar velocidad). Aún no soporta mHC (`--hyper`).

## Autoaprendizaje, con freno

`learn` es la parte que la gente espera y la que casi siempre se vende mal. Aquí hace algo concreto:

1. Lee tu texto nuevo y reserva un 15 % para examinarlo (que el modelo no lo haya visto).
2. Mezcla el material con el corpus original (**replay**) para no olvidar cómo se escribe: por defecto, un quinto del buffer es texto nuevo y el resto, repaso.
3. Entrena 200 pasos con AdamW y un LR bajo (`1·10⁻⁴`).
4. Comprueba dos cosas: ¿sabe mejor lo nuevo? ¿ha empeorado en lo viejo más de 0,05 bits/byte?
5. **Si falla un examen, los pesos viejos se quedan.** Si pasa, guarda un checkpoint nuevo.

```console
$ python -m gravity learn --data data/seed/moderno.txt --replay data/mixto
correcciones: 0.1 kB de data/chat/correcciones.txt
base: d_model=128 layers=2 heads=4 ctx=128 params=660,712 | moe 8 experts, top-2 | weights/gravity.npz | 3.9 kB of new material
before | new 2.291 bpb | replay 0.897 bpb
  learn step 50/200 | loss 1.183
  learn step 100/200 | loss 1.137
  learn step 150/200 | loss 1.097
  learn step 200/200 | loss 1.086
after  | new 2.189 bpb (-0.102) | replay 0.936 bpb (+0.039)
verdict: ACCEPTED (needs new<before and replay delta <= +0.050)
saved weights/gravity-learned.npz (589 kB)
```

Ha bajado 0,10 bits por byte en el trozo que no había visto (−5 %) perdiendo 0,04 en el texto viejo, con la corrección de `corregir` dentro. Cuando el examen sale mal, lo dice:

```console
$ python -m gravity learn --data data/seed/moderno.txt --replay data/mixto --ratio 0.5
before | new 2.021 bpb | replay 0.897 bpb
after  | new 1.939 bpb (-0.082) | replay 0.984 bpb (+0.086)
verdict: REJECTED (needs new<before and replay delta <= +0.050)
```

Ahí el modelo sí sabía más del texto nuevo, pero a costa de estropear el viejo por encima del umbral: **no guarda nada**. Un rechazo no es un fallo del programa: es el programa haciendo su trabajo. Con 4 kB y la mitad del buffer en material nuevo, memorizar y conservar lo viejo se pelean; con un quinto, hay sitio para las dos cosas.

Cada intento, aceptado o rechazado, queda en `weights/learn-log.jsonl` con las métricas y la decisión.

Esto **no** es un modelo que se mejora a sí mismo sin ti. Es aprendizaje supervisado con una red de seguridad, que es lo único que se puede prometer sin mentir.

## La CLI: `gravity`

Escribir `gravity` abre la CLI directamente, sin subcomandos: el logo, los datos del modelo y un `>` para escribir. `gravity -p` la abre sin pantalla (Raspberry, SSH), y `gravity ui` abre la ventana. Si no hay terminal delante —una tubería, un script—, hace una sola respuesta y se cierra, así que nada de lo que ya funcionaba cambia.

El logo es una luna en mitad del espacio, dibujada con bloques de color en la propia terminal (sin imágenes ni fuentes raras), y a su lado lo que de verdad importa: quién eres, cuántos parámetros tiene el modelo, qué pesos ha cargado y en qué backend corre. Con `-p`, o cuando la salida no es una terminal, el dibujo no se pinta: queda el texto y ya.

```console
$ gravity
··    ··                  Gravity CLI 0.1.0
      ██████▓▓      ··    david@Davids-MacBook-Pro
    ██████████▓▓  ··      660.712 parámetros · 2 capas · ctx 128 · KDA + LatentMoE
  ████████████▓▓          gravity.npz · 589 kB · backend=numpy (CPU) · 1.832 bpb
████████████▓▓    ··
  ██████████▓▓
    ██████████▓▓    ··
      ██████▓▓    ··
··

│ Modo auto: aprende, guarda lo que pasa el examen y se mejora al salir
│ Cambia con /modo, o arranca con --modo plan · gravity ui abre la ventana
│ Ctrl+C vacía la línea; dos veces seguidas sale · Ctrl+D también
> Toma mis notas: /tmp/notas-demo.txt
· me quedo con /tmp/notas-demo.txt
vale, lo dejamos.
> /salir
· aprendido: 2.888 → 1.499 bpb (repaso +0.029)
```

### Lo que hace sin comandos

Ese ejemplo es el de verdad, medido: el modelo saca la ruta del mensaje, la lee y **aprende solo**. No hay `/aprender` de por medio.

- **Aprende de ti.** Lo que escribes se acumula; al pasar de ~1,5 kB arranca una pasada de `aprender` (200 pasos suaves, con el repaso de siempre). Si el examen la acepta, guarda el checkpoint en ese momento; si la rechaza, lo dice y no toca nada. Una ruta que exista dentro de un mensaje («toma mis notas: /ruta/x.md») entra como material directamente.
- **Aprende de sus errores.** Si le corriges al vuelo («no, es…», «mal», «te equivocaste»), apunta la pregunta, la respuesta mala y la tuya en `weights/errores.jsonl` y `data/chat/correcciones.txt`, y eso se aprende en la siguiente pasada. La respuesta mala nunca entra en el gradiente.
- **Se mejora solo.** Al cerrar una sesión con al menos cuatro turnos, deja lanzada una ronda de `evolve` en segundo plano (con su verificador y su examen); la siguiente sesión abre con el checkpoint mejorado, o igual si la ronda se rechazó.

La conversación no se corta: la pasada va en un hilo y sus avisos (`· aprendido: …`) salen al principio del turno siguiente. Para desactivarlo: `--no-auto` (modo de siempre), `--sin-automejora`, `--auto-pasos N`, `--auto-umbral bytes`, o `GRAVITY_AUTO_EVOLVE=0`.

### Modos: cuánto hace sin preguntarte

Igual que un agente con permisos, pero sobre lo único que Gravity puede tocar: sus propios pesos, sus correcciones y su shell.

| Modo | Aprende | Guarda el checkpoint | Automejora al salir | Ejecuta `!comando` |
|---|---|---|---|---|
| `auto` (por defecto) | sí, al pasar ~1,5 kB | si el examen acepta | con 4+ turnos | sí |
| `preguntar` | sí | pregunta antes | pregunta antes | pregunta antes |
| `plan` | no; dice qué aprendería | no | no | no |
| `lectura` | no | no | no | no |
| `bypass` | sí, con cada mensaje | en cuanto el examen acepta | siempre | sí, sin preguntar |

```console
» /modo
modo auto: aprende, guarda lo que pasa el examen y se mejora al salir
 → auto       aprende, guarda lo que pasa el examen y se mejora al salir
   preguntar  igual que auto, pero pregunta antes de escribir o ejecutar
   plan       no toca nada: dice lo que haría
   lectura    solo hablar: ni escribe ni ejecuta
   bypass     sin preguntas y sin umbral: aplica todo lo que calcula
» /modo plan
modo plan: no toca nada: dice lo que haría
» !echo no debería salir
el modo plan no ejecuta comandos; /modo auto para permitirlo
» no, es soy Gravity
· apuntaría: «quien eres» → «soy Gravity» (en plan no se escribe)
```

El modo se recuerda entre sesiones en `~/.gravity/ajustes.json`; `--modo plan` (o `preguntar`, `lectura`, `bypass`) arranca con otro sin tocar lo guardado. Para cambiarlo basta con escribir el nombre solo —`auto`, `plan`, `lectura`, `preguntar`, `bypass`— o con las formas largas `/modo plan` y `/plan`; una frase que solo *empieza* por esa palabra sigue yendo al modelo. Ojo: en `plan` no avisa en cada mensaje, va contando lo que aprendería y lo dice en `/modelo`.

**`!comando`** ejecuta una orden en tu shell (`!ls`, `!pytest -q`) y pega la salida; el modelo no la escribe nunca, la escribes tú. En `plan` y `lectura` está cerrado, en `preguntar` pregunta y en `auto`/`bypass` pasa. Ojo con `bypass`: ahí no hay red.

Ningún modo salta el examen de olvido: `bypass` decide **cuándo** se intenta aprender, no **si** lo aprendido vale. Si el repaso empeora más de 0,05 bits/byte, no se guarda ni en `bypass`.

### Sin pantalla: `gravity -p`

Para una Raspberry, un SSH sin colores o un servicio que le pasa líneas por la entrada estándar. `-p` (o `--plano`) no pinta banner, ni colores, ni el eco de lo que entra, ni el pie de bytes por segundo: **solo lo que sale**.

```console
$ printf 'quien eres\n' | gravity -p
soy una inteligencia artificial pequeña, de pesos abiertos y sin nube.
```

Con terminal delante sigue siendo interactivo, solo que con un `> ` liso en vez del banner y los adornos. `gravity -p` sin tubería entra igual: es el mismo REPL, con los mismos modos y el mismo aprendizaje, sin la capa de presentación.

### Los comandos siguen ahí

Para cuando quieras decidir tú, no para lo del día a día:

| Comando | Qué hace |
|---|---|
| `/ayuda` | la lista de comandos |
| `/modelo` | qué hay cargado: pesos, parámetros, `val_bpb` |
| `/parametros` | ver o cambiar `temperatura`, `top_k`, `tokens`, `seed` |
| `/aprender <ruta> [--pasos N]` | una pasada a mano; el resultado se queda **en memoria** hasta `/guardar` |
| `/guardar` | escribir el checkpoint a mano |
| `/corregir <pregunta> --bien "…"` | apuntar un fallo sin esperar a la heurística |
| `/mejorar` | una ronda de `evolve` ahora, no al salir |
| `/stats`, `/limpiar`, `/salir` | pie con bytes/s, borrar pantalla, terminar |

Dos detalles de comportamiento:

- **Ctrl-C vacía la línea; dos veces seguidas cierra la sesión**, sin esperar un tiempo máximo entre pulsaciones (basta con que la segunda llegue antes de escribir otra línea). Ctrl-D y `/salir` también salen. El historial se guarda en `~/.gravity/historial` (`$GRAVITY_HOME` para moverlo).
- **La sesión no recarga sola.** Si entrenas desde otra terminal, `/modelo` seguirá enseñando los pesos viejos hasta que vuelvas a abrir.

## La ventana: `gravity`

Para un ordenador normal. `gravity ui` sirve la interfaz en `127.0.0.1:8765` y abre el navegador; en pantalla queda una ventana de chat con el modelo dentro, sin Electron, sin npm y sin nada que instalar más allá de NumPy.

```console
$ gravity ui
Gravity en http://127.0.0.1:8765/ | backend=numpy (CPU) | modo auto
Ctrl-C para cerrar (dos veces seguidas también).
```

La ventana es una sola página (`gravity/ui.py`, HTML, CSS y JS embebidos, ~350 líneas) con:

- **chat** contra el mismo checkpoint, con burbujas y aire para escribir;
- **selector de modo** (`auto`, `preguntar`, `plan`, `lectura`, `bypass`) en la cabecera, que cambia el comportamiento de verdad, no solo la etiqueta;
- **cabecera técnica**: parámetros del modelo, `val_bpb` y el backend que está trabajando, para que se vea si va por CPU o por GPU;
- **avisos** de lo que hace sola (`· aprendido: …`) entre turnos.

La API que usa la página son cuatro rutas: `GET /api/estado`, `GET /api/avisos` (los recordatorios vencidos), `POST /api/chat` y `POST /api/modo`, sobre `http.server`. Nada de red hacia fuera: por defecto escucha en `127.0.0.1` y solo responde a tu máquina.

**Sobre la inferencia gráfica**, sin adornos: el motor es NumPy y hay un backend CuPy que usa la GPU NVIDIA si está (`GRAVITY_BACKEND=cupy`, con CUDA instalado); en ese caso la cabecera dice `backend=cupy (NVIDIA GPU)`. En un Mac con Apple Silicon no hay camino de GPU en este proyecto — NumPy corre en CPU y así se queda: 42 MB y ~1.600 B/s medidos. Prometer Metal o Vulkan aquí sería vender lo que no está.

`gravity ui -p` levanta el servidor sin abrir el navegador. Ojo: sigue escuchando solo en `127.0.0.1`, así que desde otro aparato no se ve. Para eso está `--movil`.

### Desde el móvil: `gravity ui --movil`

La Raspberry (o el portátil) se queda en casa y tú hablas con Gravity desde el teléfono, en la misma wifi:

```console
$ gravity ui --movil -p
Gravity en http://127.0.0.1:8765/?k=<CLAVE> | backend=numpy (CPU) | modo auto
Desde el móvil (misma wifi): http://<IP_DE_TU_RASPBERRY>:8765/?k=<CLAVE>
```

Abres la segunda URL en el navegador del móvil y es la misma ventana, adaptada a pantalla pequeña. La clave (`?k=…`) se inventa en cada arranque, o la fijas con `--clave`, y la página la manda en cada llamada (`X-Gravity-Clave`). **Sin clave no hay respuesta**: la API devuelve 401. Y no hay forma de abrirla a la red sin clave, porque en `auto` Gravity aprende de lo que le escriben y guarda los pesos: cualquiera en tu wifi podría reentrenarlo. `crear_servidor` se niega a escuchar fuera de `127.0.0.1` si no hay clave, y `--host 0.0.0.0` a secas también se inventa una.

Cuánto pesa abierto: **52 MB de RAM de pico** el servidor de la ventana con el móvil conversando y un temporizador puesto, y **47 MB** la CLI con el autopiloto y el reloj de recordatorios (`/usr/bin/time -l` en el MacBook, ARM64 como una Pi 4/5). Es el mismo orden que el modelo solo: en una Raspberry de 1 GB sobra casi todo. No está medido en una Pi física.

Lo que no hace, a propósito: no sale de tu red (nada de túneles ni servidores ajenos) y no va cifrado: es HTTP en la wifi de casa. Para usarlo desde fuera, ponlo detrás de tu VPN (WireGuard o Tailscale) en vez de abrir el puerto en el router.

### Recordatorios y temporizadores

Lo útil de un compañero de escritorio, en la CLI, en la ventana y en el móvil, sin comandos:

```console
> recuérdame en 10 minutos que saque la ropa
hecho: te aviso a las 19:13 (en 10 min): saque la ropa
> pon un temporizador de 30 segundos
hecho: te aviso a las 19:03 (en 30 s): temporizador de 30 segundos
> qué tengo pendiente
- en 30 s: temporizador de 30 segundos
- en 10 min: saque la ropa
```

También vale «avísame a las 18:30 de llamar a Ana» (si la hora ya pasó, es mañana), «en media hora», «en un minuto» y «borra los recordatorios». Cuando vence, en la terminal sale `⏰ saque la ropa` al momento, y la ventana (o el móvil) lo enseña como un mensaje y hace vibrar el teléfono si el navegador lo permite.

**Esto no lo decide el modelo.** 660 k parámetros no entienden órdenes de forma fiable, así que son reglas fijas en español ([`gravity/tareas.py`](gravity/tareas.py)) que se miran antes de llamar a la red; si la frase no encaja, va al modelo como siempre. Tampoco se aprenden como texto ni cuentan como corrección. Se guardan en `~/.gravity/tareas.json`: sobreviven a cerrar la sesión, y lo que venció con todo apagado salta al volver a abrir.

### Por MCP: que otras IAs lo usen, y que él use las tuyas

**Gravity como servidor MCP**, para Claude u otro cliente: en su configuración de MCP,

```json
{"mcpServers": {"gravity": {"command": "gravity", "args": ["mcp"]}}}
```

Da dos herramientas: `hablar` (como escribirle: memoria, «no lo sé», recordatorios) y `memoria` (su `MEMORY.md`).

**Gravity usando MCPs**: los pones en `~/.gravity/mcp.json`, con el mismo formato que Claude. Para que desde la Raspberry use tu ordenador, el servidor se lanza en el ordenador por SSH, con tu clave SSH de siempre (no va nada en el repo):

```json
{"mcpServers": {"pc": {"command": "ssh",
  "args": ["<TU_USUARIO>@<TU_ORDENADOR>", "npx", "-y", "@modelcontextprotocol/server-filesystem", "<CARPETA_QUE_COMPARTES>"]}}}
```

Un modelo de este tamaño no sabe elegir herramientas por sí solo, así que se le piden explícitamente…

```
> /mcp                                   qué MCP hay
> /mcp pc                                sus herramientas
> /mcp pc list_directory {"path": "<CARPETA_QUE_COMPARTES>"}
```

…o con **atajos** de frase a herramienta en `~/.gravity/atajos.json`, como las rutinas de Alexa (sirven igual por voz):

```json
{"apaga la luz": {"servidor": "casa", "herramienta": "luz", "argumentos": {"on": false}}}
```

En modo `lectura` no usa herramientas. Hay plantillas en [`ejemplos/`](ejemplos/) con lo que va entre `< >` explicado: se copian a tu `~/.gravity` y se rellenan allí, nunca en el repo, porque llevan nombres de máquinas y rutas tuyas.

### Con voz, como Alexa: `gravity voz`

```bash
pip install vosk sounddevice          # oír, sin internet
sudo apt install espeak-ng            # hablar (o Piper, mejor voz: --piper voz.onnx)
gravity voz                           # «Gravity, ¿qué tengo pendiente?»
gravity voz --palabra troko           # otra palabra de activación
gravity voz --escrito                 # sin micrófono: escribes y contesta en voz alta
```

El modelo de Vosk en español (`vosk-model-small-es-0.42`, unos 40 MB, de [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models)) va descomprimido en `~/.gravity/vosk`. La palabra de activación se busca en lo que Vosk entiende; si solo dices «Gravity», contesta «dime» y escucha la frase siguiente durante 8 segundos. Los recordatorios vencidos también los dice en voz alta. Todo pasa en la propia máquina: ni el audio ni el texto salen de ella.

**Voz desde otro aparato**: `gravity ui --voz` añade `POST /api/voz`: recibe audio PCM 16 bits mono a 16 kHz (máx. 15 s, con la clave), lo transcribe con Vosk y devuelve la respuesta hablada en WAV; lo oído y lo respondido van en las cabeceras `X-Gravity-Texto` y `X-Gravity-Respuesta`.

### Por Telegram: `gravity telegram`

Como Troko: le escribes desde Telegram, contesta, y cuando vence un recordatorio te llega al móvil estés donde estés, no solo en la wifi de casa.

```console
$ export GRAVITY_TELEGRAM_TOKEN=<TOKEN_DE_BOTFATHER>   # el que te da @BotFather al crear el bot
$ gravity telegram
Gravity en Telegram como @mi_gravity_bot | modo auto | chats: ninguno (escríbele y te dirá tu id)
```

Le escribes al bot, te contesta tu número de chat, y arrancas con él:

```console
$ gravity telegram --chats <TU_NUMERO_DE_CHAT>
```

Es la misma sesión que la ventana: conversa, aprende de lo que le cuentas (con el mismo examen de olvido), entiende «recuérdame en 10 minutos que…» y te manda `⏰ …` cuando toca. Va por *long polling* (`getUpdates`): la Raspberry llama a Telegram, no abre ningún puerto ni necesita IP pública. Solo usa la biblioteca estándar.

Seguridad, sin rodeos: a un bot le puede escribir cualquiera, y lo que recibe Gravity lo aprende. Por eso **solo atiende a los chats de `--chats`** (o `$GRAVITY_TELEGRAM_CHATS`); a cualquier otro solo le dice su número de chat, y sin chats autorizados no conversa con nadie. El token va por variable de entorno para que no salga en `ps`. Tus mensajes pasan por los servidores de Telegram; el modelo y lo que aprende se quedan en tu máquina.

Probado contra una API falsa en `tests/test_telegram.py` y contra la real con un token inventado (la rechaza con 401 y sale limpio). Con un bot de verdad no está probado aquí: el token lo tienes que crear tú.

## Conversar: `--chat`

El mismo fichero escribe y conversa. `--chat` no cambia de modelo: cambia el formato, envolviendo tu mensaje en los dos marcadores con los que se entrenó (`<usuario>` y `<gravity>`) y cortando la respuesta en la marca siguiente.

```console
$ gravity --chat "hola" --weights weights/gravity.npz
<usuario> hola
<gravity> hasta mañana. guardo lo aprendido en mis números.
```

Esa respuesta es real, del `weights/gravity.npz` que va en el repo. Acierta el formato y el tono; no es un asistente, y a la tercera frase se pierde.

### Cómo se consiguió un solo modelo que haga las dos cosas

Antes había dos intentos y los dos fallaban por su lado: el modelo del corpus no sabía de diálogo (4,50 bits/byte en los pares) y el continuado solo con diálogo **olvidó el español** (6,76 bits/byte en el Quijote). La solución fue entrenar el bloque de K3 con el corpus **mezclado**: 2,1 MB de texto más los 209 kB de diálogo repetidos, 1.500 pasos continuando desde el modelo base.

| | corpus (Quijote) | diálogo |
|---|---|---|
| modelo del corpus | 1,899 bpb | 4,504 bpb |
| modelo del diálogo | 6,763 bpb | 0,105 bpb |
| **`gravity.npz` (mezclado)** | **1,860 bpb** | 0,213 bpb |

Sale mejor que el base en su propio corpus (1,860 frente a 1,899) y mucho mejor que el base en diálogo. Pierde frente al especialista en diálogo (0,213 frente a 0,105) — es el precio de tener uno en vez de dos, y está aquí escrito para que nadie lo descubra por su cuenta.

## Automejora: `evolve`

Sí, se mejora solo, y con las reglas escritas donde se pueden leer. Un bucle de
*expert iteration*: el modelo escribe respuestas, un verificador programático
tira las malas, las buenas vuelven a ser texto de entrenamiento, y al final el
modelo tiene que aprobar un examen para que sus pesos nuevos se guarden.

```console
$ gravity evolve --weights weights/gravity.npz --rounds 2 --steps 40 --lr 1e-4 --candidates 3 --keep-from -1.8
before | guard 0.284 bpb | pass 78% | sure -0.331 nats/byte | retention -0.099 | fidelity 76%
round 1: the model writes, the verifier chooses
  kept 35/46 replies | pass 87% (78%) | sure -0.297 (-0.331) | guard 0.280 bpb (-0.004) | retention -0.099 (-0.099) | fidelity 59% (76%) | ACCEPTED
  saved weights/gravity-v2.npz (589 kB)
round 2: the model writes, the verifier chooses
  kept 43/46 replies | pass 80% (87%) | sure -0.234 (-0.297) | guard 0.270 bpb (-0.010) | retention -0.110 (-0.099) | fidelity 53% (59%) | REJECTED
  weights of this round are discarded
done: 1/2 rounds kept
```

**El verificador** (`gravity/evolve.py`, 40 líneas) rechaza una respuesta si:
está vacía o rota de UTF-8, tiene menos de tres palabras, no termina en puntuación,
ocupa más de 180 bytes, repite un 4-grama (el bucle clásico de un modelo
pequeño), filtra las marcas de turno o copia el enunciado. De las 4 respuestas
candidatas por pregunta se queda la de mayor log-probabilidad propia.

**El examen** son cuatro medidas, y las cuatro tienen que salir bien:

| Medida | Qué castiga |
|---|---|
| `pass` | que deje de dar respuestas que pasan el verificador |
| `sure` | que pierda confianza en lo que escribe |
| `retention` | que olvide los pares que ya sabía: log-probabilidad media de sus respuestas conocidas, en nats/byte |
| `guard` bpb | que se estropee su texto de siempre (tolerancia 0,05) |

`fidelity` (el tanto por ciento de respuestas conocidas que acierta con el argmax, primeros 20 caracteres) se sigue midiendo y sale en el registro, pero **no decide**: con 17 pares reservados, un par que cambia una letra son 6 puntos, así que rondas inofensivas salían rechazadas. Medido: 20 pasos a `lr 5·10⁻⁵` dejaban la retención idéntica (−0,099 → −0,099) mientras el exacto caía del 76 % al 53 %. La retención no depende de una letra.

**Dos fallos que salieron de aquí, y las dos correcciones.** El primero: la primera versión del examen no miraba la fidelidad, y tres rondas agresivas (250 pasos, lr 6e-4) se aceptaron mientras olvidaba un poco (95 % → 93 %). Por eso hay una medida de olvido dentro del examen. El segundo: `one_round` entrena **en el sitio** con AdamW, así que una ronda rechazada seguía contaminando la siguiente —el «weights of this round are discarded» era mentira—; ahora copia antes de entrenar, con test que lo fija.

Cada ronda, aceptada o no, queda en `weights/evolve-log.jsonl` con las cinco medidas y los segundos que tardó.

**Lo que esto no es.** El modelo no reescribe su propio código ni crece solo.
Su techo es exactamente el verificador: si el verificador no mira algo, el bucle
lo puede empeorar sin enterarse — pasó y está arriba, medido. Es iteración con
rechazo, no recursión.

## Gravity con la arquitectura de Kimi K3, pieza a pieza

Pediste la arquitectura de **Kimi K3** ([informe técnico](https://huggingface.co/moonshotai/Kimi-K3)) y **MoonEP**. Son dos cosas distintas y conviene separarlas antes de nada:

- **MoonEP** ([MoonshotAI/MoonEP](https://github.com/MoonshotAI/MoonEP), MIT) no es una arquitectura: es *expert parallelism*, una librería que replica expertos "calientes" para que ningún nodo del clúster espere. Resuelve un problema de reparto entre GPUs; en una Raspberry Pi no hay nada que repartir.
El modelo sigue llamándose **Gravity**, aquí y en todas partes: lo que cambia con `--arch k3` es el bloque, no el nombre. **Kimi K3** es un MoE de **2,8 billones de parámetros** (104.000 millones activos) con cuatro piezas propias; tres están implementadas en Gravity y la cuarta no, con el motivo escrito.

| Pieza de la arquitectura | En Gravity | Cómo |
|---|---|---|
| **KDA** (Kimi Delta Attention) | **Sí** — `gravity/k3.py`, `--arch k3` | Atención lineal con regla delta en forma recurrente: estado fijo `dk × dk` por cabeza, sin softmax y sin caché KV. Los *kernels* troceados de K3 son un truco de GPU para la misma función, no otra función. |
| **Stable LatentMoE** | **Sí** | Experto compartido a ancho completo, siempre activo, más top-k expertos en un espacio latente estrecho detrás de `W↓` y `W↑` compartidos. |
| **SiTU-GLU** | **Sí** | `β₁·tanh(x/β₁)·σ(x)` y `β₂·tanh(x/β₂)` con β₁=4, β₂=25: la puerta y la rama de subida quedan acotadas por muy grande que sea la entrada, así el camino enrutado (cuatro matmuls apilados) no explota. |
| **Attention Residuals** | No | Reparte la conexión residual en 8 bloques de ~12 capas. Con 2–3 capas no hay profundidad que conectar: sería una suma de términos idénticos. |
| **MoonEP** | No aplica | Paralelismo entre nodos; aquí hay un solo dispositivo. |

Los gradientes de las tres piezas están escritos a mano y comprobados contra diferencias finitas en float64, pieza por pieza y en el modelo entero ([`tests/test_k3.py`](tests/test_k3.py), 13 tests). No es una promesa: si la backward estuviera mal, esos tests no pasan.

### Y de DeepSeek V4: mHC (`--hyper`)

Del informe de V4 se puede traer una pieza sin clúster: **mHC**, *manifold-constrained hyper-connections*. La idea es sencilla de decir y tiene su gracia:

- en vez de **una** corriente residual, hay `n` (V4 usa 4);
- cada subcapa lee una mezcla convexa de las corrientes (`pre_w`) y escribe su salida repartida entre ellas (`post_w`);
- las corrientes se recombinan entre sí con una matriz `B` que se construye desde logits con **Sinkhorn**, de modo que sea **doblemente estocástica**;
- por el teorema de Birkhoff, toda matriz doblemente estocástica es combinación convexa de permutaciones, así que su norma espectral es ≤ 1: con muchas capas la señal no puede crecer ni apagarse. Eso es lo que le permite a V4 ser tan profundo.

Está implementado en [`gravity/hc.py`](gravity/hc.py) y se enciende con `--hyper 4`. Los gradientes de Sinkhorn (que es un bucle de normalizaciones) y de las dos mezclas están comprobados contra diferencias finitas en float64, igual que el resto:

| Pieza | Error relativo peor |
|---|---|
| Sinkhorn (6 iteraciones) | 1,9·10⁻⁸ |
| Mezcla previa (`pre_w`) | 2,2·10⁻⁹ |
| Mezcla posterior (`H`, `y`, `post_w`) | 4,1·10⁻⁹ |
| Modelo entero con `--hyper 2` | 4,4·10⁻⁴ (en un sesgo diminuto) |

Lo que **no** está medido es que mejore: la restricción de Birkhoff sirve para atar decenas de capas, y Gravity tiene 2. Con `--hyper 4` el modelo pesa 48 parámetros más por bloque (nada) y arrastra 4 veces más estado residual por token, a cambio de una estabilidad que a esta profundidad nadie necesita. Se queda disponible, apagado, y con la promesa justa: cuando haya 8–12 capas y GPU, se entrena con y sin él y se mira el número.

```bash
python -m gravity train --hyper 4 --data data/seed   # corrientes de V4
python -m gravity info                              # dice si el checkpoint las tiene
```

### Y de DeepSeek V3: repartir el trabajo entre expertos sin pérdida auxiliar

Un MoE tiende a enamorarse de unos pocos expertos: el router manda casi todo a dos o tres y el resto se queda sin aprender. Lo habitual es sumar una pérdida auxiliar que castigue el desequilibrio, pero esa pérdida tira del modelo en otra dirección que la de predecir bien. DeepSeek V3 lo hace sin ella, y es lo que usa ahora el MoE latente de Gravity:

- cada experto tiene un **sesgo** que se suma a los logits del router **solo para elegir** el top-k; el peso con que entra cada experto sale de los logits sin sesgo;
- tras cada paso de entrenamiento, el sesgo se mueve `γ·sign(carga media − carga del experto)`: el que trabaja poco sube un poco, el que va sobrecargado baja.

No hay término nuevo en la pérdida, el gradiente no cambia (el sesgo tiene gradiente cero y es 1-D, así que AdamW no lo toca) y los tests de gradientes en float64 siguen pasando con él encendido. Está en `moe_forward`/`moe_backward` de [`gravity/k3.py`](gravity/k3.py); `gravity train` lo enciende por defecto al entrenar **desde cero** (`--moe-balance 0.01`, `0` para apagarlo); con `--resume` solo se añade si lo pides, por lo que se cuenta abajo.

Medido con [`scripts/medir_equilibrio.py`](scripts/medir_equilibrio.py): dos Gravity iguales (d_model 64, 2 capas, 8 expertos top-2), 1.500 pasos de Quijote, evaluados en el 10 % final que no ven. «Desequilibrio» es la carga del experto más usado entre la media (1,0 = reparto perfecto):

| γ | desequilibrio (semilla 0) | bits/byte | desequilibrio (semilla 1) | bits/byte |
|---|---|---|---|---|
| 0 (sin equilibrado) | 2,04 | 2,283 | 1,51 | 2,267 |
| 0,001 | 1,09 | 2,248 | | |
| **0,01** | **1,09** | 2,234 | **1,07** | 2,286 |
| 0,03 | 1,10 | 2,262 | | |

Reparte casi perfecto de forma fiable; la calidad queda igual **dentro del ruido** (mejora con una semilla y empeora con la otra, ±0,02 bits/byte). A este tamaño no hace el modelo más rápido —con top-2 el trabajo total es el mismo—: lo que compra es que ningún experto se quede muerto cuando Gravity crezca. El `weights/gravity.npz` del repo se entrenó antes y no lleva sesgo: enruta exactamente igual que antes.

**Ponérselo a un modelo ya entrenado sale peor.** Probado con el publicado: 1.500 pasos más de ajuste (lr 5·10⁻⁴, misma semilla), uno con el sesgo añadido a cero y otro sin él como control. En los 64 kB finales que no ve:

| | validación no vista | corpus seed | diálogo |
|---|---|---|---|
| publicado | 1,832 | 1,883 | 0,215 |
| ajuste sin equilibrado | 1,833 | 1,860 | 0,175 |
| ajuste con equilibrado | 1,862 | 1,891 | 0,192 |

Con el equilibrado pierde 0,03 bits/byte frente al control: los expertos ya estaban especializados y obligarle a repartir de nuevo le cuesta. Y el control tampoco mejora de verdad (igual en lo no visto; lo que gana en seed y diálogo es texto con el que ya entrenó). Ninguno sustituye al publicado. El equilibrado es para el entrenamiento desde el principio.

### ¿En qué está escrito Kimi K3?

El modelo en sí **no está escrito en ningún lenguaje**: los pesos son números. Lo que se escribe es el código que lo entrena y el que lo sirve, y ahí Moonshot no esconde las cartas: sus repositorios públicos dicen bastante.

| Repositorio | Qué es | Lenguajes (bytes) |
|---|---|---|
| [`MoonshotAI/MoonEP`](https://github.com/MoonshotAI/MoonEP) | *expert parallelism* con expertos redundantes (MIT) | **Python 513 kB**, CUDA 25 kB |
| [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) | su plataforma de servicio centrada en la caché KV | **C++ 29 MB**, Rust 8 MB, Python 5,4 MB, CUDA 0,75 MB, Go, C, Shell |
| [`MoonshotAI/Kimi-Dev`](https://github.com/MoonshotAI/Kimi-Dev) | su modelo de código | **Python 296 kB** |
| [`MoonshotAI/MoBA`](https://github.com/MoonshotAI/MoBA) | atención por bloques para contexto largo | **Python 29 kB** |
| [`MoonshotAI/Kimi-K3`](https://github.com/MoonshotAI/Kimi-K3) | la ficha de K3 | **sin código**: 1,4 MB de documentación |

La foto es la de casi todo el mundo que entrena modelos grandes: **Python** para la investigación y el bucle de entrenamiento, **CUDA/C++** para los *kernels* que de verdad hacen la multiplicación (en MoonEP es un 5 % del código y el 90 % del trabajo), **Rust y C++** para el motor de inferencia que sirve a millones de usuarios, y Shell, CMake o Go como pegamento de compilación y herramientas. Nada de "Kimi está hecho en Shell": Shell aparece en los scripts de compilación de Mooncake y poco más.

La consecuencia para Gravity: el código de K3 **no está publicado** (su repo es documentación), así que lo que hay aquí está escrito desde el informe técnico, no copiado — y está comprobado con diferencias finitas, que es la única forma honesta de decir "esto hace lo mismo".

### Un solo fichero

`weights/gravity.npz` es **el** modelo: 660.712 parámetros, 590 kB, KDA en la atención y MoE latente con SiTU-GLU en el MLP. No hay variantes que elegir ni ficheros que combinar; `--chat` solo cambia el formato del mensaje, y `learn`/`evolve`/`serve` trabajan sobre el mismo fichero.

Los experimentos que se midieron y **no** se quedaron (el bloque denso antiguo, el MoE suelto, el continuado solo de diálogo) siguen explicados abajo con sus números, porque son la razón de las decisiones; lo que ya no existe es un segundo `.npz` en `weights/`.

### La regla delta, y el detalle que la rompe

```
S_t = (I − β_t k_t k_tᵀ) · Diag(α_t) · S_{t−1} + β_t k_t v_tᵀ        o_t = q_tᵀ S_t
```

El estado `S` no crece con el contexto: son `dk × dk` números por cabeza, siempre. Ese es el motivo real por el que KDA importaría en una Pi (0 kB de caché KV), y no la calidad. Y no es teoría: generar usa ese estado (`kda_step`), así que cada byte cuesta O(1) en vez de repetir el prefijo entero. Medido con el modelo real: **7,7× más rápido** (817 frente a 106 bytes/s) y el pico de RAM baja de 47 a **41 MB**, porque ya no se reconstruye el contexto en cada paso.

El detalle: **`k` y `q` van normalizados a norma 1**. Con claves sin normalizar, la matriz de transición `(I − β k kᵀ)` tiene el autovalor `1 − β‖k‖²`, que con `‖k‖ ≈ 5,6` y `β ≈ 0,5` vale −15: el estado se desborda a los pocos tokens. La primera versión de este código daba `loss = nan` en el paso 1 por exactamente eso. Con `‖k‖ = 1` los autovalores son `1 − β ∈ (0, 1]` y `1`, y la recurrencia es estable. La normalización tiene su propia backward (es una proyección sobre la esfera) y está dentro del gradcheck.

### Por qué el bloque es este y no el denso

Mismo corpus (`data/seed`, 2,1 MB) y mismo presupuesto de **18,4 M bytes** para las dos versiones, en el MacBook (CPU, NumPy):

| | denso (3 capas) | **KDA (2 capas), el elegido** |
|---|---|---|
| Parámetros | 644.224 | 660.712 |
| Checkpoint | 519 kB | 590 kB |
| Validación | 1,789 bits/byte | **1,781 bits/byte** |
| Entrenar 18,4 M bytes | 7,5 min (40,9 k tok/s) | 27,9 min (11,0 k tok/s) |
| Generar | ≈ 2.600 bytes/s | ≈ 650–780 bytes/s |

El denso gana en velocidad (4× al escribir, 3,7× al entrenar) y el KDA gana en lo que importa para el futuro del proyecto: **estado constante y ninguna caché KV**, que es lo que hace falta cuando el contexto crezca. A igualdad de bytes vistos, el KDA sale 0,008 bits/byte mejor. Se eligió el KDA porque Gravity es el modelo de la arquitectura de K3 y porque el techo del contexto es lo próximo que hay que subir; el precio (más lento en CPU) está dicho aquí y en las limitaciones.

### ¿En qué está escrito Kimi K3?

El modelo en sí **no está escrito en ningún lenguaje**: los pesos son números. Lo que se escribe es el código que lo entrena y el que lo sirve, y ahí Moonshot no esconde las cartas: sus repositorios públicos dicen bastante.

| Repositorio | Qué es | Lenguajes (bytes) |
|---|---|---|
| [`MoonshotAI/MoonEP`](https://github.com/MoonshotAI/MoonEP) | *expert parallelism* con expertos redundantes (MIT) | **Python 513 kB**, CUDA 25 kB |
| [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) | su plataforma de servicio centrada en la caché KV | **C++ 29 MB**, Rust 8 MB, Python 5,4 MB, CUDA 0,75 MB, Go, C, Shell |
| [`MoonshotAI/Kimi-Dev`](https://github.com/MoonshotAI/Kimi-Dev) | su modelo de código | **Python 296 kB** |
| [`MoonshotAI/MoBA`](https://github.com/MoonshotAI/MoBA) | atención por bloques para contexto largo | **Python 29 kB** |
| [`MoonshotAI/Kimi-K3`](https://github.com/MoonshotAI/Kimi-K3) | la ficha de K3 | **sin código**: 1,4 MB de documentación |

La foto es la de casi todo el mundo que entrena modelos grandes: **Python** para la investigación y el bucle de entrenamiento, **CUDA/C++** para los *kernels* que de verdad hacen la multiplicación (en MoonEP es un 5 % del código y el 90 % del trabajo), **Rust y C++** para el motor de inferencia que sirve a millones de usuarios, y Shell, CMake o Go como pegamento de compilación y herramientas. Nada de "Kimi está hecho en Shell": Shell aparece en los scripts de compilación de Mooncake y poco más.

La consecuencia para Gravity: el código de K3 **no está publicado** (su repo es documentación), así que lo que hay aquí está escrito desde el informe técnico, no copiado — y está comprobado con diferencias finitas, que es la única forma honesta de decir "esto hace lo mismo".

### Automejora, y su freno

`evolve` no sabe de arquitecturas: escribe, el verificador elige, entrena y examina, y solo guarda los pesos si el examen sale mejor. La primera vez que se probó, sobre el modelo de diálogo, se aceptaron 3 rondas mientras la fidelidad caía de 95 % a 93 %: se estaba auto-confirmando y olvidando. Con la fidelidad dentro del examen, las rondas agresivas se rechazan (0 de 2) y las conservadoras se aceptan (3 de 3) con la fidelidad intacta en el 94 %. Ese es el freno, y se puede leer entero en `gravity/evolve.py`.

```bash
make evolve      # escribe, se filtra, se examina; si no mejora, no se guarda
```

## Estructura

```text
gravity           # el paquete (esto es todo el modelo)
  model.py        # forward, backward a mano, muestreo
  k3.py           # KDA + LatentMoE + SiTU-GLU (la arquitectura de Kimi K3)
  hc.py           # mHC de DeepSeek V4: corrientes residuales + Sinkhorn
  optim.py        # AdamW + recorte de gradiente + cosine
  io.py           # .npz int8 con escala por tensor
  data.py         # corpus y lotes
  train.py        # preentrenamiento
  learn.py        # aprendizaje continuo con veredicto
  eval.py         # bits por byte
  bench.py        # velocidad, memoria, tamaño
  backend.py      # NumPy o CuPy en la GPU
  sample.py       # CLI de conversación
data/seed         # 2,1 MB: Quijote (dominio público) + texto propio
scripts           # corpus_dart.py (63,5 MB de Dart BSD-3) y medir_tamanos.py
weights           # los pesos abiertos
tests             # incluido el test de gradientes numéricos
notebooks         # Colab + CuPy
```

## Tests

```bash
python -m pytest -q     # 51 tests en menos de dos segundos
```

Lo importante no son los 51 tests, son tres:

- **`test_gradients_match_finite_differences`**: perturba parámetros al azar en ±0,01, compara la derivada numérica con la analítica de la backward escrita a mano y exige error relativo < 5 %. Si la backward está mal, esto no pasa.
- **`test_k3_full_model_gradients_match_finite_differences`**: lo mismo para el bloque KDA en float64, coordenada a coordenada, incluidas la normalización de KDA, la puerta de SiTU y el router del MoE. Tolerancia 2·10⁻⁴.
- **`test_attention_is_causal`**: cambia los bytes del futuro y comprueba que los logits del pasado no se mueven. Si hubiera fuga de información, el modelo entrenaría con trampa.

La CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) los pasa en Python 3.10, 3.12 y 3.13 en Ubuntu, y además entrena cuatro pasos y ejecuta un ciclo de `learn` para comprobar que la CLI no se rompe.

## Limitaciones

- **128 bytes de contexto** son unas 25 palabras. No recuerda una conversación larga.
- **No tiene conocimiento del mundo.** Su corpus es una novela y medio folio de frases nuevas; por eso habla como el Quijote aunque le pidas otra cosa.
- **La generación es lenta en hardware pequeño**: unos cientos de bytes por segundo en un portátil, decenas en una Pi. Cada byte es una pasada completa por la red; el modelo denso no tiene caché KV todavía. La variante K3 no tiene caché que hacer (estado constante), pero en NumPy es 4 veces más lenta porque recorre los 128 tokens en un bucle.
- **Entrenar en la propia Pi es viable pero lento** (unas 15–25 veces más lento que en un portátil). Para aprender texto nuevo, mejor entrenar en el ordenador y copiar el `.npz`.
- **El backend GPU no está probado en este repositorio con una tarjeta física.** El camino CPU es el que usa la CI; si CuPy te da problemas, `GRAVITY_BACKEND=numpy` y listo.

## Roadmap

- [x] **KDA / atención lineal al estilo K3** — hecho y es el único bloque del modelo; falta probarlo con contexto largo, que es donde gana
- [ ] Subir el contexto a 1–4 kB con KDA: ahí su estado constante sí paga
- [x] Equilibrado de expertos sin pérdida auxiliar (DeepSeek V3): reparte 2,04 → 1,09, calidad igual
- [ ] Reentrenar `weights/gravity.npz` con el equilibrado. Intentado con su receta de 1.500 pasos **desde cero**: 2,003 bits/byte en Quijote frente a 1,726, porque el modelo publicado es el base de 15.000 pasos más 1.500 de ajuste, no 1.500 desde cero. Ajustar el publicado añadiéndole el sesgo también pierde (1,862 frente a 1,833 del control). Se queda el actual; lo que falta es el preentrenamiento largo desde cero con el equilibrado
- [ ] mHC (DeepSeek V4) con 8–12 capas: medir si la restricción de Birkhoff cambia algo (hoy son 2 capas, no hay nada que atar)
- [ ] Caché KV para multiplicar por 5–10 la velocidad de generación
- [ ] Multiplicaciones int8 en la inferencia (sin desquantizar)
- [ ] Tokenizador BPE opcional para exprimir el contexto
- [ ] `evolve` con un verificador que mire algo más que la forma (coherencia con la pregunta)
- [ ] Un `learn` con repetición espaciada del material antiguo

---

## English

**Gravity** is a 644k-parameter byte-level Transformer written in plain NumPy — forward *and* backward by hand, no PyTorch, no tokenizer, no CUDA. Open weights are 522 kB (int8), it peaks around 50 MB of RAM, and it trains from scratch on a laptop CPU in about half an hour. It speaks Spanish (trained on *Don Quijote* plus a small corpus written for the project), and it can learn new text on-device through `python -m gravity learn`, which mixes the new material with a replay buffer and **refuses to keep the new weights** if the old text got worse. MIT licensed, by Shacortes and ByGamer01. GPU training via CuPy is one environment variable away (`GRAVITY_BACKEND=cupy`), with a Colab notebook included.

## Créditos

- Texto del *Quijote*: Miguel de Cervantes (1605/1615), dominio público, vía [Project Gutenberg #2000](https://www.gutenberg.org/ebooks/2000). `data/README.md` explica qué se regenera y con qué licencia.
- La arquitectura es la de GPT (Radford et al., 2018) y GPT-2: pre-norm, GELU, cabeza atada. Nada aquí es nuevo salvo la decisión de que quepa y se pueda leer entero.
