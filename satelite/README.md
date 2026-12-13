# Satélite de Gravity (ESP32-S3)

Un altavoz pequeño por habitación con micrófono, pantalla OLED y un botón. No piensa: graba lo que dices, lo manda al **centro** (una Raspberry con Gravity) y reproduce y enseña la respuesta. Es el reparto de Home Assistant Voice: satélites baratos, un cerebro por casa.

```
 [satélite]  --audio (PCM 16 kHz)-->  [centro: Raspberry]
 ESP32-S3    <--voz (WAV) + textos--   gravity ui --movil --voz
 mic, OLED,                            Vosk (oír) → Gravity → Piper/espeak (hablar)
 altavoz                               memoria, recordatorios, MCP
```

## El centro

En la Raspberry, con el modelo de Vosk en `~/.gravity/vosk` (ver el README principal):

```bash
pip install vosk && sudo apt install espeak-ng
gravity ui --movil --voz --clave <CLAVE_DEL_CENTRO> -p
```

Imprime la IP en la que escucha. `POST /api/voz` recibe PCM 16 bits mono a 16 kHz (máx. 15 s) y devuelve un WAV con la respuesta hablada; lo oído y lo respondido van en las cabeceras `X-Gravity-Texto` y `X-Gravity-Respuesta`. Sin la clave contesta 401.

## El satélite

| Pieza | Pin del ESP32-S3 |
|---|---|
| INMP441 SCK / WS / SD (L/R a GND, VDD a 3V3) | 4 / 5 / 6 |
| MAX98357A BCLK / LRC / DIN (VIN a 5 V) | 15 / 16 / 7 |
| OLED SDA / SCL (VCC a 3V3) | 8 / 9 |
| Pulsador (a GND) | 0 (el botón BOOT sirve para probar) |

```bash
cp include/config.example.h include/config.h    # rellena lo que va entre < >
pio run -t upload && pio device monitor
```

`config.h` lleva tu wifi y la clave del centro: está en `.gitignore` y no se sube nunca. Mantén el botón, habla y suéltalo: la OLED enseña lo que entendió y la respuesta, y el altavoz la dice. Cada 5 s pregunta por recordatorios vencidos y los enseña.

Estado: el centro está probado con tests; **el firmware no se ha compilado ni probado en una placa todavía**.

## Costes

[`costes.csv`](costes.csv) se abre en Excel o Google Sheets con las fórmulas hechas: cambia los precios por los de tu proveedor. Con precios orientativos por volumen (no presupuestos):

| | Coste de piezas |
|---|---|
| Satélite | ~28 € |
| Centro (Pi 5 de 2 GB) | ~82 € |
| Pack centro + 2 satélites | ~138 € |

El precio de venta en hardware de consumo suele ser 2,5–4 veces las piezas, porque paga envíos, garantía (2 años en la UE), devoluciones, soporte y el margen de la tienda. Antes de vender en la UE hace falta el marcado CE (equipos de radio, compatibilidad electromagnética, RoHS, RAEE); usar módulos ya certificados lo abarata.
