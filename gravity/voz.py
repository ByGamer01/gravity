"""Gravity with voice, like a smart speaker: «oye Gravity, …» and it answers out loud.

    gravity voice                        # microphone, wake word «gravity»
    gravity voice --wake-word troko      # a different wake word
    gravity voice --typed                # no microphone: typed sentences, spoken replies

Fully offline, on the Raspberry Pi itself:

  * **Listening**: Vosk (`pip install vosk sounddevice`) with a small Spanish
    model, e.g. `vosk-model-small-es-0.42` (~40 MB) from
    https://alphacephei.com/vosk/models, unpacked into `~/.gravity/vosk`
    (or `--vosk PATH`).
  * **Speaking**: Piper if available (`--piper voz.onnx`, Spanish voices at
    https://github.com/rhasspy/piper), otherwise `espeak-ng` (`apt install
    espeak-ng`), and `say` on a Mac.

The wake word is searched for in Vosk's transcript: «gravity, apaga la luz»
sends «apaga la luz». If only the wake word is said, it replies «dime» and
listens for the next sentence. Due reminders are also spoken aloud.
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

from .modos import ALIAS, MODOS
from .recuerdos import clave

CASA = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity"))
PALABRAS = ("gravity", "grabiti")  # not «gravedad»: it would trigger when talking about physics
ESCUCHA_SEGUNDOS = 8.0


def tras_palabra(frase: str, palabras=PALABRAS) -> str | None:
    """The text after the wake word, or None if the wake word is absent."""
    t = clave(frase)

    for p in sorted((clave(x) for x in palabras), key=len, reverse=True):
        m = re.search(rf"(?:^|\b)(?:oye |hey |ok |vale )?{re.escape(p)}\b(.*)$", t)

        if m:
            return m.group(1).strip()

    return None


def para_decir(texto: str) -> str:
    """Strip emojis and markup: the text to be read aloud."""
    texto = re.sub(r"[*_`#>«»⏰•·]", " ", texto)
    return " ".join(texto.split())


def wav_simple(datos: bytes) -> bytes:
    """The same audio with the minimal 44-byte header, 16-bit mono: the format the ESP32 reads.

    Each TTS engine adds its own extras (`say` inserts a 4 kB padding chunk).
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
    """Piper → espeak-ng → say → screen, whichever is available first."""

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
        """The reply as WAV, to send to a satellite (None if no TTS engine is available)."""
        texto = para_decir(texto)

        if not texto:
            return None

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "r.wav"

            if self.piper:
                orden = ["piper", "--model", self.piper, "--output_file", str(wav)]
                subprocess.run(orden, input=texto, text=True, capture_output=True, check=False)
            elif self.espeak:
                subprocess.run([self.espeak, "-v", "es", "-w", str(wav), texto],
                               capture_output=True, check=False)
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
    """Vosk for pre-recorded audio (from a satellite): 16-bit PCM, 16 kHz, mono."""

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
    """Sentences Vosk recognizes from the microphone, one at a time (blocking)."""
    try:
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except ImportError:
        raise SystemExit("para oír hace falta: pip install vosk sounddevice  "
                         "(o usa --typed)") from None

    if not ruta_vosk.exists():
        raise SystemExit(f"no encuentro el modelo de Vosk en {ruta_vosk}: bájalo de "
                         "https://alphacephei.com/vosk/models y descomprímelo ahí "
                         "(o --vosk RUTA)")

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
    """Listen, wake on the wake word and reply aloud."""
    despierto_hasta = 0.0

    for frase in frases:
        orden = frase if siempre else tras_palabra(frase, palabras)

        if orden is None and reloj() < despierto_hasta:
            orden = frase  # said «gravity», then the sentence

        if orden is None:
            continue

        if not orden:
            altavoz.hablar("dime")
            despierto_hasta = reloj() + ESCUCHA_SEGUNDOS
            continue

        despierto_hasta = 0.0
        altavoz.hablar(responder(orden))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gravity voice", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wake-word", dest="palabra", action="append", help="wake word (repeatable)")
    ap.add_argument("--vosk", default=str(CASA / "vosk"), help="Vosk model folder")
    ap.add_argument("--piper", default=None, help="Piper voice (.onnx)")
    ap.add_argument("--typed", dest="escrito", action="store_true",
                    help="typed sentences instead of microphone")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--mode", dest="modo", default=None, choices=[*MODOS, *ALIAS],
                    help="default: the saved mode")
    args = ap.parse_args(argv)

    from .ui import Interfaz

    interfaz = Interfaz(weights=args.weights, modo=args.modo)
    altavoz = Altavoz(args.piper)
    palabras = tuple(args.palabra) if args.palabra else PALABRAS
    print(f"Gravity escucha: di «{palabras[0]}, …» | voz: {altavoz.motor} | Ctrl+C para salir")

    def avisos():  # due reminders, spoken aloud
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
