"""Gravity as a local service, so other AIs can use it.

    python -m gravity serve                        # 127.0.0.1:8000
    python -m gravity serve --learn --watch ~/mis-notas   # learns unattended
    python -m gravity serve --port 8080 --learn --weights weights/gravity.npz

Standard library only: `http.server` and `json`. No Flask, nothing to install,
so it fits anywhere.

  GET  /health          loaded model, parameter count and RAM
  POST /generate        {"prompt": "...", "max_tokens": 64, "temperature": 0.8}
  POST /generate?chat=1 same, wrapped in the conversation markers
  POST /v1/chat/completions  OpenAI format: any Chat Completions client works
                        by pointing its base_url here
  POST /learn           {"text": "..."} learns it behind the usual guard
                        (only when started with --learn)

`/learn` lets each user keep their model learning from whatever they feed it:
the text enters as new material, is mixed with the old corpus and **is only
saved if the exam improves**. If it gets worse, this is reported and the
weights are left untouched.

Security: listens on 127.0.0.1 unless `--host 0.0.0.0` is passed, and with
`--token` the token must be sent as `Authorization: Bearer <token>`.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import model as M
from .cuant import aplicar, tipo_pedido
from .io import describe, load, resolve_weights, save
from .sample import BOT_MARK, USER_MARK
from .tokenizer import decode, encode

# MAX_BODY: 1 MB, enough to learn a notes file.
MAX_BODY = 1 << 20
MAX_NEW = 512


def ram_mb() -> float:
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 1)


class Motor:
    """The loaded model, behind a lock so concurrent requests do not collide."""

    def __init__(self, weights=None, aprender=False, out=None, log="weights/learn-log.jsonl",
                 steps=300):
        # fuente: where to read float weights from for learning.
        self.pesos = str(resolve_weights(weights))
        self.params, self.cfg, self.meta = load(self.pesos, cuant=tipo_pedido())
        self.fuente = self.pesos
        self.aprender = aprender
        self.out = out or self.pesos
        self.log = Path(log)
        self.steps = steps
        self.candado = threading.Lock()

    def info(self) -> dict:
        return {
            "ok": True,
            "model": self.meta.get("name", "gravity"),
            "weights": self.pesos,
            "config": describe(self.cfg),
            "arch": self.cfg.get("arch", "gpt"),
            "params": int(sum(int(np.prod(v.shape)) for v in self.params.values())),
            "ram_mb": ram_mb(),
            "can_learn": self.aprender,
        }

    def generar(self, prompt: str, max_tokens=64, temperature=0.8, top_k=None, seed=None,
                chat=False, historia="") -> dict:
        max_tokens = max(1, min(int(max_tokens), MAX_NEW))

        if chat:
            prompt = f"{historia}{USER_MARK} {prompt.strip()}\n{BOT_MARK} "

        idx = np.asarray([encode(prompt)], dtype=np.int32)
        t0 = time.time()

        with self.candado:
            out = M.sample(self.params, self.cfg, idx, max_new_tokens=max_tokens,
                           temperature=float(temperature),
                           top_k=None if top_k in (None, 0) else int(top_k),
                           seed=seed)

        texto = decode(np.asarray(out).reshape(-1)[len(idx[0]):])

        if chat:
            texto = texto.split(USER_MARK)[0].split(BOT_MARK)[0].strip()

        return {"text": texto, "bytes": len(texto.encode()),
                "seconds": round(time.time() - t0, 3)}

    def aprender_texto(self, texto: str, steps=None) -> dict:
        from .data import read_bytes
        from .learn import aprender

        raw = texto.encode("utf-8")

        if len(raw) < 2048:
            return {"accepted": False, "error": "hacen falta al menos 2 kB de texto"}

        replay = read_bytes("data/seed") or b""

        with self.candado:
            params, cfg, veredicto = aprender(
                load(self.fuente)[0], self.cfg, raw, replay,
                steps=int(steps or self.steps), tolerance=0.05,
            )

            if veredicto["accepted"]:
                save(self.out, params, cfg,
                     meta={**{k: v for k, v in self.meta.items() if k != "cfg"},
                           "learned_chars": len(raw)})
                self.params, self.cfg, self.fuente = aplicar(params), cfg, self.out

        self._registrar(veredicto, len(raw))
        return veredicto

    def _registrar(self, veredicto, chars):
        self.log.parent.mkdir(parents=True, exist_ok=True)

        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "source": "serve", "chars": chars, **veredicto},
                                ensure_ascii=False) + "\n")


def _texto(contenido) -> str:
    """OpenAI `content` is a string or a list of parts; keep only the text."""
    if isinstance(contenido, str):
        return contenido

    if isinstance(contenido, list):
        return " ".join(
            p.get("text", "")
            for p in contenido
            if isinstance(p, dict) and p.get("type") == "text"
        )

    return ""


def chat_completion(motor: Motor, datos: dict) -> tuple[int, dict]:
    """POST /v1/chat/completions: the turns go into the usual conversation markers.

    Gravity has no system role, so `system` messages are ignored. The context is
    short, so sampling keeps the end of the conversation. Bytes are tokens here:
    if generation stops before the limit, it hit an end marker on its own.
    """
    mensajes = datos.get("messages")

    if (
        not isinstance(mensajes, list)
        or not mensajes
        or not isinstance(mensajes[-1], dict)
        or mensajes[-1].get("role") != "user"
    ):
        error = {"message": "messages must end with a user message",
                 "type": "invalid_request_error"}
        return 400, {"error": error}

    marca = {"user": USER_MARK, "assistant": BOT_MARK}
    historia = "".join(
        f"{marca[m['role']]} {_texto(m.get('content')).strip()}\n"
        for m in mensajes[:-1]
        if isinstance(m, dict) and m.get("role") in marca
    )
    pregunta = _texto(mensajes[-1].get("content"))
    entrada = len(encode(historia + pregunta))
    max_tokens = datos.get("max_completion_tokens") or datos.get("max_tokens") or 64
    out = motor.generar(
        pregunta, max_tokens=max_tokens, temperature=datos.get("temperature", 0.8),
        top_k=datos.get("top_k"), seed=datos.get("seed"), chat=True, historia=historia)
    n = max(1, min(int(max_tokens), MAX_NEW))
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": out["text"]},
        "finish_reason": "length" if out["bytes"] >= n else "stop",
    }
    usage = {
        "prompt_tokens": entrada,
        "completion_tokens": out["bytes"],
        "total_tokens": entrada + out["bytes"],
    }

    return 200, {
        "id": f"chatcmpl-{time.time_ns()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": datos.get("model") or motor.meta.get("name", "gravity"),
        "choices": [choice],
        "usage": usage,
    }


TEXTOS = (".txt", ".md", ".dart", ".py", ".ts", ".js", ".json", ".csv")


def revisar_carpeta(motor: Motor, carpeta: Path, vistos: set, minimo=2048) -> dict:
    """One pass: learn the new files in the folder. Returns a summary.

    Files are tracked by (name, size) so the same file is not repeated on every
    pass. A file that grows is read again, which is the desired behaviour when
    notes are being written while the service runs.
    """
    resumen = {"nuevos": 0, "aceptados": 0, "bytes": 0, "detalle": []}

    if not carpeta.is_dir():
        return resumen

    for ruta in sorted(carpeta.rglob("*")):
        if not ruta.is_file() or ruta.suffix.lower() not in TEXTOS:
            continue

        try:
            marco = (str(ruta), ruta.stat().st_size)

            if marco in vistos or marco[1] < minimo:
                continue

            texto = ruta.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        veredicto = motor.aprender_texto(texto)
        vistos.add(marco)
        resumen["nuevos"] += 1
        resumen["bytes"] += len(texto.encode())

        if veredicto.get("accepted"):
            resumen["aceptados"] += 1

        resumen["detalle"].append({"fichero": ruta.name,
                                   "accepted": bool(veredicto.get("accepted")),
                                   "error": veredicto.get("error")})

    return resumen


def vigilar(motor: Motor, carpeta: Path, cada=30, vistos=None):
    """Watcher loop: one pass over the folder every `cada` seconds."""
    vistos = set() if vistos is None else vistos

    while True:
        resumen = revisar_carpeta(motor, carpeta, vistos)

        if resumen["nuevos"]:
            print(f"vigilante: {resumen['nuevos']} fichero(s), {resumen['aceptados']} aceptado(s), "
                  f"{resumen['bytes']/1024:.0f} kB", flush=True)

        time.sleep(max(1, cada))


def _handler(motor: Motor, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "gravity"

        def _json(self, code: int, payload: dict):
            cuerpo = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def _autorizado(self) -> bool:
            if not token:
                return True

            return self.headers.get("Authorization", "") == f"Bearer {token}"

        def _cuerpo(self) -> dict:
            largo = int(self.headers.get("Content-Length") or 0)

            if largo <= 0:
                return {}

            if largo > MAX_BODY:
                raise ValueError("cuerpo demasiado grande")

            return json.loads(self.rfile.read(largo) or b"{}")

        def log_message(self, formato, *args):  # silent: keep the console clean
            pass

        def do_GET(self):
            ruta = urlparse(self.path).path

            if not self._autorizado():
                return self._json(401, {"error": "falta el token"})

            if ruta in ("/health", "/", "/v1/models"):
                return self._json(200, motor.info())

            return self._json(404, {"error": f"no hay {ruta}"})

        def do_POST(self):
            url = urlparse(self.path)

            if not self._autorizado():
                return self._json(401, {"error": "falta el token"})

            try:
                datos = self._cuerpo()
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": f"JSON inválido: {e}"})

            if url.path in ("/generate", "/v1/completions"):
                prompt = str(datos.get("prompt", ""))
                chat = (datos.get("chat")
                        or parse_qs(url.query).get("chat", ["0"])[0] in ("1", "true"))

                try:
                    return self._json(200, motor.generar(
                        prompt,
                        max_tokens=datos.get("max_tokens", 64),
                        temperature=datos.get("temperature", 0.8),
                        top_k=datos.get("top_k"),
                        seed=datos.get("seed"),
                        chat=bool(chat),
                    ))
                except Exception as e:  # a bad request must not take down the service
                    return self._json(500, {"error": str(e)})

            if url.path == "/v1/chat/completions":
                if datos.get("stream"):
                    error = {"message": "stream is not supported",
                             "type": "invalid_request_error"}
                    return self._json(400, {"error": error})

                try:
                    return self._json(*chat_completion(motor, datos))
                except Exception as e:  # a bad request must not take the service down
                    return self._json(500, {"error": {"message": str(e), "type": "server_error"}})

            if url.path == "/learn":
                if not motor.aprender:
                    return self._json(403, {
                        "error": "arranca con --learn para poder enseñarle"})

                texto = datos.get("text") or ""

                if not isinstance(texto, str) or not texto.strip():
                    return self._json(400, {"error": "manda {\"text\": \"...\"}"})

                try:
                    return self._json(200, motor.aprender_texto(texto, datos.get("steps")))
                except SystemExit as e:
                    return self._json(400, {"error": str(e)})
                except Exception as e:
                    return self._json(500, {"error": str(e)})

            return self._json(404, {"error": f"no hay {url.path}"})

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity serve", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--token", default=None, help="if set, require Authorization: Bearer")
    ap.add_argument("--learn", dest="aprender", action="store_true", help="enable POST /learn")
    ap.add_argument("--out", default=None, help="where to save the learned weights")
    ap.add_argument("--steps", type=int, default=300, help="steps per /learn")
    ap.add_argument("--log", default="weights/learn-log.jsonl")
    ap.add_argument("--watch", dest="vigilar", default=None,
                    help="folder polled every --every seconds to learn new files")
    ap.add_argument("--every", dest="cada", type=int, default=30,
                    help="seconds between watcher passes")
    args = ap.parse_args(argv)
    motor = Motor(args.weights, aprender=args.aprender, out=args.out, log=args.log,
                  steps=args.steps)
    servidor = ThreadingHTTPServer((args.host, args.port), _handler(motor, args.token))
    info = motor.info()
    print(f"gravity sirviendo en http://{args.host}:{args.port}  ({info['params']:,} params, "
          f"{info['ram_mb']} MB de RAM, aprender={'sí' if args.aprender else 'no'})")

    if args.vigilar:
        hilo = threading.Thread(target=vigilar, args=(motor, Path(args.vigilar), args.cada),
                                daemon=True)
        hilo.start()
        print(f"vigilando {args.vigilar} cada {args.cada} s")

    print("Ctrl-C para parar.")

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nparado")
    finally:
        servidor.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
