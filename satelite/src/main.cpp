// Satélite de Gravity: escucha mientras mantienes el botón, manda el audio al
// centro (la Raspberry con `gravity ui --voz`), enseña en la OLED lo que oyó y
// lo que responde, y reproduce la respuesta hablada. Cada 5 s pregunta por
// recordatorios vencidos y los enseña.
//
// Hardware: ESP32-S3 con PSRAM, micrófono I2S INMP441, amplificador I2S
// MAX98357A con altavoz, OLED SSD1306 128x64 por I2C y un pulsador.

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ArduinoJson.h>
#include <driver/i2s.h>

#include "config.h"

static const int FREC = 16000;                    // lo que espera el centro
static const int MAX_SEGUNDOS = 8;
static const size_t MAX_MUESTRAS = FREC * MAX_SEGUNDOS;
static const i2s_port_t MIC = I2S_NUM_0;
static const i2s_port_t ALT = I2S_NUM_1;

Adafruit_SSD1306 pantalla(128, 64, &Wire, -1);
int16_t *grabacion = nullptr;                      // en PSRAM: 8 s = 256 kB

// ------------------------------------------------------------------ pantalla
void mostrar(const String &arriba, const String &abajo = "") {
  pantalla.clearDisplay();
  pantalla.setTextSize(1);
  pantalla.setTextColor(SSD1306_WHITE);
  pantalla.setCursor(0, 0);
  pantalla.println(arriba);
  if (abajo.length()) {
    pantalla.drawLine(0, 20, 127, 20, SSD1306_WHITE);
    pantalla.setCursor(0, 24);
    pantalla.println(abajo);  // SSD1306 corta las líneas largas solo
  }
  pantalla.display();
}

String desescapar(const String &s) {  // las cabeceras llegan con %XX (UTF-8)
  String r;
  for (size_t i = 0; i < s.length(); i++) {
    if (s[i] == '%' && i + 2 < s.length()) {
      r += (char)strtol(s.substring(i + 1, i + 3).c_str(), nullptr, 16);
      i += 2;
    } else {
      r += s[i];
    }
  }
  return r;
}

// ------------------------------------------------------------------ audio
void iniciar_micro() {
  i2s_config_t c = {};
  c.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  c.sample_rate = FREC;
  c.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;  // el INMP441 da 24 bits en 32
  c.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;    // pin L/R del micro a GND
  c.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  c.dma_buf_count = 8;
  c.dma_buf_len = 256;
  i2s_pin_config_t p = {};
  p.mck_io_num = I2S_PIN_NO_CHANGE;
  p.bck_io_num = PIN_MIC_SCK;
  p.ws_io_num = PIN_MIC_WS;
  p.data_out_num = I2S_PIN_NO_CHANGE;
  p.data_in_num = PIN_MIC_SD;
  i2s_driver_install(MIC, &c, 0, nullptr);
  i2s_set_pin(MIC, &p);
}

void iniciar_altavoz(int frecuencia) {
  i2s_driver_uninstall(ALT);
  i2s_config_t c = {};
  c.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
  c.sample_rate = frecuencia;
  c.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  c.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  c.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  c.dma_buf_count = 8;
  c.dma_buf_len = 256;
  c.tx_desc_auto_clear = true;
  i2s_pin_config_t p = {};
  p.mck_io_num = I2S_PIN_NO_CHANGE;
  p.bck_io_num = PIN_ALT_BCLK;
  p.ws_io_num = PIN_ALT_LRC;
  p.data_out_num = PIN_ALT_DIN;
  p.data_in_num = I2S_PIN_NO_CHANGE;
  i2s_driver_install(ALT, &c, 0, nullptr);
  i2s_set_pin(ALT, &p);
}

// Graba mientras el botón esté pulsado (máx. 8 s). Devuelve muestras de 16 bits.
size_t grabar() {
  static int32_t bloque[256];
  size_t n = 0;
  i2s_zero_dma_buffer(MIC);
  while (digitalRead(PIN_BOTON) == LOW && n < MAX_MUESTRAS) {
    size_t leidos = 0;
    i2s_read(MIC, bloque, sizeof(bloque), &leidos, portMAX_DELAY);
    for (size_t i = 0; i < leidos / 4 && n < MAX_MUESTRAS; i++) {
      grabacion[n++] = (int16_t)(bloque[i] >> 14);  // 24 bits útiles -> 16, con algo de ganancia
    }
  }
  return n;
}

// Reproduce un WAV PCM de 16 bits mono que llega por la red, a su frecuencia.
void reproducir(WiFiClient *flujo, int largo) {
  uint8_t cab[44];
  if (largo < 44 || flujo->readBytes(cab, 44) != 44 || memcmp(cab, "RIFF", 4) != 0) return;
  int frecuencia = cab[24] | (cab[25] << 8) | (cab[26] << 16) | (cab[27] << 24);
  iniciar_altavoz(frecuencia);
  static uint8_t buf[1024];
  int quedan = largo - 44;
  while (quedan > 0) {
    int n = flujo->readBytes(buf, min(quedan, (int)sizeof(buf)));
    if (n <= 0) break;
    size_t escritos;
    i2s_write(ALT, buf, n, &escritos, portMAX_DELAY);
    quedan -= n;
  }
  i2s_zero_dma_buffer(ALT);
}

// ------------------------------------------------------------------ centro
void preguntar(size_t muestras) {
  mostrar("pensando...");
  HTTPClient http;
  http.begin(String(CENTRO_URL) + "/api/voz");
  http.setTimeout(60000);  // el modelo y la voz tardan unos segundos en la Pi
  http.addHeader("X-Gravity-Clave", CENTRO_CLAVE);
  http.addHeader("Content-Type", "application/octet-stream");
  const char *cabeceras[] = {"X-Gravity-Texto", "X-Gravity-Respuesta", "Content-Type"};
  http.collectHeaders(cabeceras, 3);
  int codigo = http.POST((uint8_t *)grabacion, muestras * 2);
  if (codigo != 200) {
    mostrar("error del centro", String(codigo) + " " + http.getString());
    http.end();
    return;
  }
  mostrar("> " + desescapar(http.header("X-Gravity-Texto")),
          desescapar(http.header("X-Gravity-Respuesta")));
  if (http.header("Content-Type").startsWith("audio/wav")) {
    reproducir(http.getStreamPtr(), http.getSize());
  }
  http.end();
}

void mirar_avisos() {
  HTTPClient http;
  http.begin(String(CENTRO_URL) + "/api/avisos");
  http.addHeader("X-Gravity-Clave", CENTRO_CLAVE);
  if (http.GET() == 200) {
    JsonDocument doc;
    if (!deserializeJson(doc, http.getString())) {
      for (JsonVariant aviso : doc["avisos"].as<JsonArray>()) {
        mostrar("recordatorio", aviso.as<String>());
      }
    }
  }
  http.end();
}

// ------------------------------------------------------------------ arranque
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BOTON, INPUT_PULLUP);
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  pantalla.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  grabacion = (int16_t *)ps_malloc(MAX_MUESTRAS * sizeof(int16_t));
  if (!grabacion) {
    mostrar("sin PSRAM", "hace falta un ESP32-S3 con PSRAM");
    while (true) delay(1000);
  }
  mostrar("conectando wifi...");
  WiFi.begin(WIFI_SSID, WIFI_CLAVE);
  while (WiFi.status() != WL_CONNECTED) delay(250);
  iniciar_micro();
  mostrar("Gravity", "mantén el botón y habla");
}

void loop() {
  static unsigned long ultimo_aviso = 0;
  if (digitalRead(PIN_BOTON) == LOW) {
    mostrar("escuchando...");
    size_t n = grabar();
    if (n > FREC / 4) preguntar(n);  // menos de 0,25 s: pulsación sin querer
    else mostrar("Gravity", "mantén el botón y habla");
  }
  if (millis() - ultimo_aviso > 5000) {
    ultimo_aviso = millis();
    if (WiFi.status() == WL_CONNECTED) mirar_avisos();
    else WiFi.reconnect();
  }
  delay(10);
}
