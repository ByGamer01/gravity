"""Gravity over Telegram, against a fake API: who receives what."""

import io
import time

import pytest

from gravity import model, modos, telegram, ui
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}
YO, EXTRANO = 111, 999


class ApiFalsa:
    def __init__(self, entrantes):
        self.entrantes = list(entrantes)
        self.enviados = []
        self.offsets = []

    def __call__(self, metodo, **params):
        if metodo == "getUpdates":
            self.offsets.append(params["offset"])
            nuevos = [u for u in self.entrantes if u["update_id"] >= params["offset"]]
            self.entrantes = []
            return nuevos

        if metodo == "sendMessage":
            self.enviados.append((params["chat_id"], params["text"]))
            return {}

        raise AssertionError(metodo)


def msg(uid, chat, texto):
    return {"update_id": uid, "message": {"chat": {"id": chat}, "text": texto}}


@pytest.fixture()
def interfaz(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    i = ui.Interfaz(weights=base, salida=io.StringIO())
    yield i
    i.cerrar()


def test_unknown_user_only_gets_their_chat_id(interfaz):
    api = ApiFalsa([msg(1, EXTRANO, "hola")])
    bot = telegram.Bot(api, interfaz, {YO})
    bot.una_vuelta(0)
    assert len(api.enviados) == 1
    chat, texto = api.enviados[0]
    assert chat == EXTRANO and "999" in texto and "No te conozco" in texto
    assert len(interfaz.sesion.auto.material) == 0  # does not learn from unknown users


def test_without_authorized_chats_talks_to_nobody(interfaz):
    api = ApiFalsa([msg(1, YO, "hola")])
    telegram.Bot(api, interfaz, set()).una_vuelta(0)
    assert "No te conozco" in api.enviados[0][1]


def test_answers_authorized_user_and_advances_offset(interfaz):
    api = ApiFalsa([msg(5, YO, "/start"), msg(6, YO, "qué tengo pendiente")])
    bot = telegram.Bot(api, interfaz, {YO})
    assert bot.una_vuelta(0) == 2
    assert api.enviados[0] == (YO, telegram.AYUDA)
    assert api.enviados[1] == (YO, "no tienes nada pendiente")
    bot.una_vuelta(0)
    assert api.offsets == [0, 7]  # does not re-fetch already handled updates


def test_due_reminder_arrives_over_telegram(interfaz):
    api = ApiFalsa([msg(1, YO, "temporizador de 1 segundo")])
    bot = telegram.Bot(api, interfaz, {YO})
    bot.una_vuelta(0)
    assert api.enviados[0][1].startswith("hecho: te aviso")

    for _ in range(40):
        bot.una_vuelta(0)

        if len(api.enviados) > 1:
            break

        time.sleep(0.1)

    assert api.enviados[1] == (YO, "⏰ temporizador de 1 segundo")


def test_bot_starts_in_the_saved_mode_unless_told(tmp_path, monkeypatch, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})

    def api(metodo, **params):
        if metodo == "getUpdates":
            raise KeyboardInterrupt  # stops the bot once it is up, as Ctrl-C does

        return {"username": "gravity_bot"}

    monkeypatch.setenv("GRAVITY_TELEGRAM_TOKEN", "falso")
    monkeypatch.setattr(telegram, "llamar_api", lambda token: api)
    modos.recordar(modos.PLAN)
    assert telegram.main(["--weights", str(base)]) == 0
    assert "modo plan" in capsys.readouterr().out
    assert telegram.main(["--weights", str(base), "--mode", "read-only"]) == 0
    assert "modo read-only" in capsys.readouterr().out


def test_does_not_start_without_token(monkeypatch, capsys):
    monkeypatch.delenv("GRAVITY_TELEGRAM_TOKEN", raising=False)
    assert telegram.main([]) == 2
    assert "GRAVITY_TELEGRAM_TOKEN" in capsys.readouterr().err
