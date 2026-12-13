# Tus notas

Deja aquí `.txt` o `.md` con lo que quieras que Gravity aprenda y lanza:

```bash
make learn
# o: python -m gravity learn --data data/mis-notas --weights weights/gravity-0.6m.npz
```

El bucle mezcla tu texto con el corpus original (para no olvidar cómo se
escribe), mide antes y después, y solo guarda si mejora en lo nuevo sin
empeorar en lo viejo más de lo permitido (`--tolerance`, 0,05 bits/byte por
defecto). El veredicto queda en `weights/learn-log.jsonl`.

Esta carpeta está vacía a propósito: lo que aprendas no tiene por qué acabar
en el repositorio.
