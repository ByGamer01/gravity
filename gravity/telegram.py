"""Gravity over Telegram: chat with it from a phone and get reminders anywhere.

    export GRAVITY_TELEGRAM_TOKEN=<BOTFATHER_TOKEN>    # see ejemplos/gravity.env
    gravity telegram                                # replies with your chat id
    gravity telegram --chats <YOUR_CHAT_ID>            # now answers, only to you

It is the same session as the window (`ui.Interfaz`): it converses, learns from
messages behind the same forgetting exam and understands reminders; when one
comes due it arrives as a message. It uses *long polling* (`getUpdates`), so the
Raspberry Pi opens no port: it is the one calling Telegram.

Security: anyone who finds a bot's name can message it, and Gravity learns from
what it receives. So it only serves the chats in `--chats` (or
`$GRAVITY_TELEGRAM_CHATS`); any other chat just gets its chat id back, so the
owner can decide whether to add it. With no authorized chats it talks to no one.
The token is passed via environment variable, not the command line, so it does
not show up in `ps`.

What leaves the machine: messages and replies go through Telegram's servers.
The model and what it learns stay local.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://api.telegram.org/bot{token}/{metodo}"
AYUDA = ("Soy Gravity, un modelo local. Escríbeme y contesto; también entiendo "
         "«recuérdame en 10 minutos que…», «temporizador de 5 minutos», "
         "«avísame a las 18:30 de…» y «qué tengo pendiente».")


def llamar_api(token: str):
    """Return api(metodo, **params) -> result, against the real Telegram API."""

    def api(metodo: str, **params):
        datos = json.dumps(params).encode("utf-8")
        peticion = urllib.request.Request(API.format(token=token, metodo=metodo), data=datos,
                                          headers={"Content-Type": "application/json"})
        espera = params.get("timeout", 0) + 15

        with urllib.request.urlopen(peticion, timeout=espera) as r:
            respuesta = json.loads(r.read().decode("utf-8"))

        if not respuesta.get("ok"):
            raise RuntimeError(respuesta.get("description", "Telegram dijo que no"))

        return respuesta["result"]

    return api


class Bot:
    """A getUpdates loop against an `Interfaz`. `api` is injected for testing."""

    def __init__(self, api, interfaz, chats: set[int], espera: int = 25):
        self.api, self.interfaz, self.chats, self.espera = api, interfaz, set(chats), espera
        self.offset = 0

    def enviar(self, chat: int, texto: str) -> None:
        # Telegram caps messages at 4096 characters; Gravity replies never get close, just in case.
        self.api("sendMessage", chat_id=chat, text=(texto or "…")[:4000])

    def atender(self, mensaje: dict) -> None:
        chat = mensaje.get("chat", {}).get("id")
        texto = (mensaje.get("text") or "").strip()

        if chat is None or not texto:
            return

        if chat not in self.chats:
            self.enviar(chat, f"No te conozco. Tu chat id es {chat}: quien maneja este "
                              f"Gravity puede añadirlo con --chats {chat}.")
            return

        if texto in ("/start", "/help"):
            self.enviar(chat, AYUDA)
            return

        respuesta = self.interfaz.responder(texto)
        lineas = [respuesta.get("respuesta") or "(no ha dicho nada)"]
        lineas += [f"· {a}" for a in respuesta.get("avisos", [])]
        self.enviar(chat, "\n".join(lineas))

    def avisar(self) -> None:
        """Due reminders go to every authorized chat."""
        for aviso in self.interfaz.avisos()["avisos"]:
            for chat in self.chats:
                self.enviar(chat, aviso)

    def una_vuelta(self, espera: int | None = None) -> int:
        """Fetch new messages, handle them and dispatch reminders. Returns how many were handled."""
        novedades = self.api("getUpdates", offset=self.offset,
                             timeout=self.espera if espera is None else espera,
                             allowed_updates=["message"])

        for upd in novedades:
            self.offset = max(self.offset, upd["update_id"] + 1)

            if "message" in upd:
                self.atender(upd["message"])

        self.avisar()
        return len(novedades)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gravity telegram",
                                 description="Gravity as a Telegram bot (long polling)")
    ap.add_argument("--chats", default=os.environ.get("GRAVITY_TELEGRAM_CHATS", ""),
                    help="authorized chat ids, comma-separated")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--mode", dest="modo", default=None)
    args = ap.parse_args(argv)
    token = os.environ.get("GRAVITY_TELEGRAM_TOKEN", "").strip()

    if not token:
        print("falta GRAVITY_TELEGRAM_TOKEN (créalo con @BotFather en Telegram)", file=sys.stderr)
        return 2

    try:
        chats = {int(c) for c in args.chats.replace(" ", "").split(",") if c}
    except ValueError:
        print("--chats son números separados por comas", file=sys.stderr)
        return 2

    from .modos import resolver
    from .ui import Interfaz

    interfaz = Interfaz(weights=args.weights, modo=resolver(args.modo) if args.modo else None)
    api = llamar_api(token)

    try:
        yo = api("getMe")
    except (urllib.error.URLError, RuntimeError) as exc:
        print(f"Telegram no acepta el token: {exc}", file=sys.stderr)
        interfaz.cerrar()
        return 2

    print(f"Gravity en Telegram como @{yo.get('username')} | modo {interfaz.sesion.modo.nombre}"
          f" | chats: "
          f"{', '.join(map(str, sorted(chats))) or 'ninguno (escríbele y te dirá tu id)'}",
          flush=True)
    # Poll more often while reminders are pending, so they fire on time.
    bot = Bot(api, interfaz, chats)

    try:
        while True:
            espera = 1 if interfaz.sesion.agenda.pendientes() else bot.espera

            try:
                bot.una_vuelta(espera)
            except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
                print(f"sin conexión con Telegram ({exc}); reintento en 10 s", file=sys.stderr)
                time.sleep(10)
    except KeyboardInterrupt:
        print()
    finally:
        interfaz.cerrar()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
