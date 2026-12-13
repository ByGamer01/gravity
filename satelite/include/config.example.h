// Copia este fichero a config.h y cambia lo que va entre < >.
// config.h está en .gitignore: tu wifi y tu clave no se suben nunca al repo.
#pragma once

#define WIFI_SSID   "<NOMBRE_DE_TU_WIFI>"
#define WIFI_CLAVE  "<CLAVE_DE_TU_WIFI>"

// El centro es la Raspberry con `gravity ui --movil --voz --clave <CLAVE_DEL_CENTRO>`.
// Su IP la imprime al arrancar ("Desde el móvil (misma wifi): http://<IP>:8765/...").
#define CENTRO_URL    "http://<IP_DE_TU_RASPBERRY>:8765"
#define CENTRO_CLAVE  "<CLAVE_DEL_CENTRO>"

// Pines (los de la tabla de satelite/README.md). Cámbialos si cableas distinto.
#define PIN_MIC_SCK   4   // INMP441 SCK
#define PIN_MIC_WS    5   // INMP441 WS
#define PIN_MIC_SD    6   // INMP441 SD
#define PIN_ALT_BCLK  15  // MAX98357A BCLK
#define PIN_ALT_LRC   16  // MAX98357A LRC
#define PIN_ALT_DIN   7   // MAX98357A DIN
#define PIN_OLED_SDA  8
#define PIN_OLED_SCL  9
#define PIN_BOTON     0   // el botón BOOT de la placa sirve para probar
