"""Gravity por Telegram: hablarle desde el móvil y que te avise, estés donde estés.

    export GRAVITY_TELEGRAM_TOKEN=<TOKEN_DE_BOTFATHER>  # ver ejemplos/gravity.env
    gravity telegram                                # te dice tu chat id
    gravity telegram --chats <TU_NUMERO_DE_CHAT>       # ya contesta, solo a ti

Es la misma sesión que la ventana (`ui.Interfaz`): conversa, aprende de lo que
le escribes con el mismo examen de olvido y entiende los recordatorios; cuando
uno vence te llega como mensaje. Va por *long polling* (`getUpdates`), así que
la Raspberry no abre ningún puerto: es ella la que llama a Telegram.

Seguridad: a un bot le puede escribir cualquiera que dé con su nombre, y lo que
recibe Gravity lo aprende. Por eso solo atiende a los chats de `--chats` (o
`$GRAVITY_TELEGRAM_CHATS`); a cualquier otro le contesta su número de chat y
nada más, para que tú decidas si lo añades. Sin chats autorizados no conversa
con nadie. El token va por variable de entorno, no por la línea de órdenes,
para que no aparezca en `ps`.

Lo que viaja: tus mensajes y las respuestas pasan por los servidores de
Telegram. El modelo y lo que aprende se quedan en la máquina.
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
    """Devuelve api(metodo, **params) -> result, contra la API real de Telegram."""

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
    """Un bucle de getUpdates contra una `Interfaz`. `api` se inyecta para probarlo."""

    def __init__(self, api, interfaz, chats: set[int], espera: int = 25):
        self.api, self.interfaz, self.chats, self.espera = api, interfaz, set(chats), espera
        self.offset = 0

    def enviar(self, chat: int, texto: str) -> None:
        # Telegram corta en 4096 caracteres; una respuesta de Gravity no llega, pero por si acaso.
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
        if texto in ("/start", "/ayuda", "/help"):
            self.enviar(chat, AYUDA)
            return
        respuesta = self.interfaz.responder(texto)
        lineas = [respuesta.get("respuesta") or "(no ha dicho nada)"]
        lineas += [f"· {a}" for a in respuesta.get("avisos", [])]
        self.enviar(chat, "\n".join(lineas))

    def avisar(self) -> None:
        """Los recordatorios vencidos van a todos los chats autorizados."""
        for aviso in self.interfaz.avisos()["avisos"]:
            for chat in self.chats:
                self.enviar(chat, aviso)

    def una_vuelta(self, espera: int | None = None) -> int:
        """Pide mensajes nuevos, los atiende y reparte avisos. Devuelve cuántos atendió."""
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
                                 description="Gravity como bot de Telegram (long polling)")
    ap.add_argument("--chats", default=os.environ.get("GRAVITY_TELEGRAM_CHATS", ""),
                    help="chat ids autorizados, separados por comas")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--modo", default=None)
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
          f" | chats: {', '.join(map(str, sorted(chats))) or 'ninguno (escríbele y te dirá tu id)'}",
          flush=True)
    # Con recordatorios pendientes se pregunta más a menudo, para avisar a tiempo.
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
