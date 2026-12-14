"""Gravity con voz, como un altavoz inteligente: «oye Gravity, …» y contesta hablando.

    gravity voz                          # micrófono, palabra «gravity»
    gravity voz --palabra troko          # otra palabra de activación
    gravity voz --escrito                # sin micrófono: frases por teclado, respuesta en voz

Todo sin internet, en la propia Raspberry:

  * **Oír**: Vosk (`pip install vosk sounddevice`) con un modelo pequeño en
    español, p. ej. `vosk-model-small-es-0.42` (~40 MB) de
    https://alphacephei.com/vosk/models, descomprimido en `~/.gravity/vosk`
    (o `--vosk RUTA`).
  * **Hablar**: Piper si está (`--piper voz.onnx`, voces en español en
    https://github.com/rhasspy/piper), si no `espeak-ng` (`apt install
    espeak-ng`) y en un Mac `say`.

La palabra de activación se busca en lo que Vosk entiende: «gravity, apaga la
luz» manda «apaga la luz». Si solo dices la palabra, contesta «dime» y escucha
la frase siguiente. Los recordatorios que vencen también se dicen en voz alta.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .recuerdos import clave

CASA = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity"))
PALABRAS = ("gravity", "grabiti")  # «gravedad» no: saltaría al hablar de física
ESCUCHA_SEGUNDOS = 8.0


def tras_palabra(frase: str, palabras=PALABRAS) -> str | None:
    """Lo que va después de la palabra de activación, o None si no la hay."""
    t = clave(frase)
    for p in sorted((clave(x) for x in palabras), key=len, reverse=True):
        m = re.search(rf"(?:^|\b)(?:oye |hey |ok |vale )?{re.escape(p)}\b(.*)$", t)
        if m:
            return m.group(1).strip()
    return None


def para_decir(texto: str) -> str:
    """Sin emojis ni marcas: lo que se lee en voz alta."""
    texto = re.sub(r"[*_`#>«»⏰•·]", " ", texto)
    return " ".join(texto.split())


def wav_simple(datos: bytes) -> bytes:
    """El mismo audio con la cabecera mínima de 44 bytes, 16 bits y mono: la que lee el ESP32.

    Cada motor de voz añade lo suyo (`say` mete un bloque de relleno de 4 kB).
    """
    import io
    import wave

    with wave.open(io.BytesIO(datos)) as f:
        canales, ancho, frec = f.getnchannels(), f.getsampwidth(), f.getframerate()
        pcm = f.readframes(f.getnframes())
    if ancho != 2 or canales != 1:
        raise ValueError(f"el satélite espera PCM 16 bits mono, no {ancho * 8} bits x {canales}")
    salida = io.BytesIO()
    with wave.open(salida, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(frec)
        f.writeframes(pcm)
    return salida.getvalue()


class Altavoz:
    """Piper → espeak-ng → say → pantalla, lo primero que haya."""

    def __init__(self, piper_modelo: str | None = None, escribir=print):
        self.escribir = escribir
        self.piper = piper_modelo if piper_modelo and shutil.which("piper") else None
        self.reproductor = next((r for r in ("aplay", "paplay", "afplay") if shutil.which(r)), None)
        self.espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        self.say = shutil.which("say")

    @property
    def motor(self) -> str:
        if self.piper and self.reproductor:
            return "piper"
        return "espeak" if self.espeak else "say" if self.say else "pantalla"

    def sintetizar(self, texto: str) -> bytes | None:
        """La respuesta como WAV, para mandarla a un satélite (None si no hay motor de voz)."""
        texto = para_decir(texto)
        if not texto:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "r.wav"
            if self.piper:
                orden = ["piper", "--model", self.piper, "--output_file", str(wav)]
                subprocess.run(orden, input=texto, text=True, capture_output=True, check=False)
            elif self.espeak:
                subprocess.run([self.espeak, "-v", "es", "-w", str(wav), texto], capture_output=True, check=False)
            elif self.say:
                subprocess.run([self.say, "-o", str(wav), "--data-format=LEI16@16000", texto],
                               capture_output=True, check=False)
            if not wav.exists() or wav.stat().st_size <= 44:
                return None
            return wav_simple(wav.read_bytes())

    def hablar(self, texto: str) -> None:
        texto = para_decir(texto)
        if not texto:
            return
        self.escribir(f"🔊 {texto}")
        motor = self.motor
        if motor == "piper":
            with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
                subprocess.run(["piper", "--model", self.piper, "--output_file", wav.name],
                               input=texto, text=True, capture_output=True, check=False)
                subprocess.run([self.reproductor, wav.name], capture_output=True, check=False)
        elif motor == "espeak":
            subprocess.run([self.espeak, "-v", "es", texto], capture_output=True, check=False)
        elif motor == "say":
            subprocess.run([self.say, texto], capture_output=True, check=False)


class Oido:
    """Vosk para audio que llega hecho (de un satélite): PCM 16 bits, 16 kHz, mono."""

    def __init__(self, ruta_vosk: Path | str):
        self.ruta = Path(ruta_vosk).expanduser()
        self._modelo = None
        self.candado = threading.Lock()

    def transcribir(self, pcm: bytes) -> str:
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError:
            raise RuntimeError("el centro necesita Vosk para oír: pip install vosk") from None
        with self.candado:
            if self._modelo is None:
                if not self.ruta.exists():
                    raise RuntimeError(f"no encuentro el modelo de Vosk en {self.ruta}")
                SetLogLevel(-1)
                self._modelo = Model(str(self.ruta))
        reconocedor = KaldiRecognizer(self._modelo, 16000)
        reconocedor.AcceptWaveform(pcm)
        return json.loads(reconocedor.FinalResult()).get("text", "")


def oir_microfono(ruta_vosk: Path):
    """Frases que Vosk entiende por el micrófono, una a una (bloquea)."""
    try:
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except ImportError:
        raise SystemExit("para oír hace falta: pip install vosk sounddevice  (o usa --escrito)") from None
    if not ruta_vosk.exists():
        raise SystemExit(f"no encuentro el modelo de Vosk en {ruta_vosk}: bájalo de "
                         "https://alphacephei.com/vosk/models y descomprímelo ahí (o --vosk RUTA)")
    SetLogLevel(-1)
    reconocedor = KaldiRecognizer(Model(str(ruta_vosk)), 16000)
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype="int16", channels=1) as micro:
        while True:
            datos, _ = micro.read(4000)
            if reconocedor.AcceptWaveform(bytes(datos)):
                texto = json.loads(reconocedor.Result()).get("text", "")
                if texto:
                    yield texto


def oir_teclado(entrada=None):
    for linea in entrada or sys.stdin:
        if linea.strip():
            yield linea.strip()


def bucle(frases, responder, altavoz: Altavoz, palabras=PALABRAS, siempre=False,
          reloj=time.monotonic) -> None:
    """Escucha, despierta con la palabra y contesta en voz alta."""
    despierto_hasta = 0.0
    for frase in frases:
        orden = frase if siempre else tras_palabra(frase, palabras)
        if orden is None and reloj() < despierto_hasta:
            orden = frase  # dijo «gravity» y luego la frase
        if orden is None:
            continue
        if not orden:
            altavoz.hablar("dime")
            despierto_hasta = reloj() + ESCUCHA_SEGUNDOS
            continue
        despierto_hasta = 0.0
        altavoz.hablar(responder(orden))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gravity voz", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--palabra", action="append", help="palabra de activación (se puede repetir)")
    ap.add_argument("--vosk", default=str(CASA / "vosk"), help="carpeta del modelo de Vosk")
    ap.add_argument("--piper", default=None, help="voz de Piper (.onnx)")
    ap.add_argument("--escrito", action="store_true", help="frases por teclado en vez de micrófono")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)

    from .ui import Interfaz

    interfaz = Interfaz(weights=args.weights)
    altavoz = Altavoz(args.piper)
    palabras = tuple(args.palabra) if args.palabra else PALABRAS
    print(f"Gravity escucha: di «{palabras[0]}, …» | voz: {altavoz.motor} | Ctrl+C para salir")

    def avisos():  # los recordatorios vencidos, dichos en voz alta
        while True:
            for aviso in interfaz.avisos()["avisos"]:
                altavoz.hablar(aviso)
            time.sleep(1)

    threading.Thread(target=avisos, daemon=True).start()
    frases = oir_teclado() if args.escrito else oir_microfono(Path(args.vosk).expanduser())
    try:
        bucle(frases, lambda t: interfaz.responder(t)["respuesta"], altavoz, palabras,
              siempre=args.escrito)
    except KeyboardInterrupt:
        pass
    finally:
        interfaz.sesion.cerrar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
