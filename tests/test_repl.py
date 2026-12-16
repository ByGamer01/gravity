"""The CLI: plain `gravity` opens a session with commands and the same guard."""

import io
from pathlib import Path

import numpy as np
import pytest

from gravity import corregir, learn, model, repl
from gravity.io import load, save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}
ROOT = Path(__file__).resolve().parents[1]


def make_session(tmp_path, **kwargs):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    out = io.StringIO()
    sesion = repl.Sesion(base, out=out, color=False, stats=False, **kwargs)
    return sesion, out


def test_banner_names_the_model_and_points_at_the_commands(tmp_path):
    sesion, _ = make_session(tmp_path)
    texto = sesion.banner()
    assert "Gravity CLI" in texto
    assert "parámetros" in texto
    assert "/modo" in texto


def test_help_lists_the_commands(tmp_path):
    sesion, out = make_session(tmp_path)
    sesion.linea("/ayuda")
    assert "/aprender" in out.getvalue()
    assert "/corregir" in out.getvalue()


def test_unknown_command_says_so_instead_of_generating(tmp_path):
    sesion, out = make_session(tmp_path)
    sesion.linea("/volar")
    assert "no conozco" in out.getvalue()


def test_exit_ends_the_session(tmp_path):
    sesion, _ = make_session(tmp_path)
    assert sesion.linea("/salir") == "salir"
    assert sesion.linea("/q") == "salir"


def test_a_message_gets_an_answer(tmp_path):
    sesion, out = make_session(tmp_path)
    assert sesion.linea("hola") == "seguir"
    assert out.getvalue().strip()  # something was written


def test_parameters_command_shows_and_changes_the_settings(tmp_path):
    sesion, out = make_session(tmp_path)
    sesion.linea("/parametros")
    assert "temperatura" in out.getvalue()
    sesion.linea("/parametros temperatura 0.3")
    assert sesion.temperature == pytest.approx(0.3)
    sesion.linea("/parametros temperatura alto")
    assert "no es un número" in out.getvalue()
    sesion.linea("/parametros tokens 64")
    assert sesion.max_tokens == 64


def test_learn_refuses_text_too_small_to_examine(tmp_path):
    sesion, out = make_session(tmp_path)
    corto = tmp_path / "corto.txt"
    corto.write_text("dos palabras", encoding="utf-8")
    sesion.linea(f"/aprender {corto}")
    assert "hacen falta" in out.getvalue()
    assert sesion.pendiente is False


def test_learn_rejected_leaves_the_weights_alone(tmp_path, monkeypatch):
    sesion, out = make_session(tmp_path)
    grande = tmp_path / "grande.txt"
    grande.write_text("hola. " * 800, encoding="utf-8")

    def falso(params, cfg, raw, replay, **kwargs):
        return params, cfg, {
            "before": {"new_bpb": 2.0, "replay_bpb": 1.0},
            "after": {"new_bpb": 2.1, "replay_bpb": 1.0},
            "accepted": False,
        }

    monkeypatch.setattr(learn, "aprender", falso)
    sesion.linea(f"/aprender {grande}")
    assert "rechazado" in out.getvalue()
    assert sesion.pendiente is False


def test_learn_accepted_waits_for_save(tmp_path, monkeypatch):
    sesion, out = make_session(tmp_path)
    grande = tmp_path / "grande.txt"
    grande.write_text("hola. " * 800, encoding="utf-8")
    antes = Path(sesion.weights).read_bytes()

    def falso(params, cfg, raw, replay, **kwargs):
        tocado = {k: v + 0.0 for k, v in params.items()}
        return tocado, cfg, {
            "before": {"new_bpb": 2.0, "replay_bpb": 1.0},
            "after": {"new_bpb": 1.8, "replay_bpb": 1.01},
            "accepted": True,
        }

    monkeypatch.setattr(learn, "aprender", falso)
    sesion.linea(f"/aprender {grande}")
    assert "aceptado" in out.getvalue()
    assert sesion.pendiente is True
    assert Path(sesion.weights).read_bytes() == antes  # nothing written without /guardar

    sesion.linea("/guardar")
    assert "guardado" in out.getvalue()
    assert sesion.pendiente is False
    _, cfg, _ = load(sesion.weights)
    assert cfg["d_model"] == TINY["d_model"]


def test_correct_records_the_pair(tmp_path, monkeypatch):
    sesion, out = make_session(tmp_path)
    visto = {}

    def falso(pregunta, mala, buena):
        visto.update(pregunta=pregunta, mala=mala, buena=buena)
        return visto

    monkeypatch.setattr(corregir, "apuntar", falso)
    sesion.linea('/corregir quién eres --bien "soy Gravity" --mal "un caballero"')
    assert visto["pregunta"] == "quién eres"
    assert visto["buena"] == "soy Gravity"
    assert visto["mala"] == "un caballero"
    assert "apuntado" in out.getvalue()


def test_run_reads_lines_from_a_file_and_stops(tmp_path, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    guion = tmp_path / "sesion.txt"
    guion.write_text("/ayuda\n/parametros\n/salir\n", encoding="utf-8")
    assert repl.run(["--weights", str(base), "--entrada", str(guion), "--no-stats"]) == 0
    salida = capsys.readouterr().out
    assert "Gravity" in salida
    assert "/aprender" in salida
    assert "temperatura" in salida

def test_banner_with_colour_does_not_crash(tmp_path):
    """With a real terminal (colour) the banner uses ANSI codes.

    Regression test for a past crash.
    """
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    sesion = repl.Sesion(base, out=io.StringIO(), color=True)
    texto = sesion.banner()
    assert "Gravity" in texto and "\x1b[" in texto


def _teclas(monkeypatch, teclas):
    """Simulate keyboard input, with Ctrl+C as KeyboardInterrupt."""
    monkeypatch.setattr(repl, "_historial", lambda *a, **k: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    pendientes = list(teclas)

    def falso_input(*args, **kwargs):
        if not pendientes:
            raise EOFError

        siguiente = pendientes.pop(0)

        if isinstance(siguiente, BaseException):
            raise siguiente

        return siguiente

    monkeypatch.setattr("builtins.input", falso_input)


def test_two_consecutive_ctrl_c_close_the_session(tmp_path, monkeypatch, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    _teclas(monkeypatch, [KeyboardInterrupt(), KeyboardInterrupt()])
    assert repl.run(["--weights", str(base)]) == 0
    salida = capsys.readouterr().out
    assert "otra vez para salir" in salida


def test_single_ctrl_c_does_not_close_and_a_line_resets_the_streak(tmp_path, monkeypatch, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    _teclas(monkeypatch, [KeyboardInterrupt(), "hola", KeyboardInterrupt(), EOFError()])
    assert repl.run(["--weights", str(base)]) == 0
    salida = capsys.readouterr().out
    # two warnings: the second Ctrl+C was no longer inside the window
    assert salida.count("otra vez para salir") == 2


def test_clean_cuts_full_and_partial_markers():
    assert repl._limpia("hola <gravity> y más") == "hola "
    assert repl._limpia("hola <gravity") == "hola "
    assert repl._limpia("hola <grav") == "hola "
    assert repl._limpia("hola <usuario> tú") == "hola "
    assert repl._limpia("hola mundo") == "hola mundo"


def test_exit_with_trailing_text_also_exits(tmp_path):
    sesion, _ = make_session(tmp_path)
    assert sesion.linea("/salir auto") == "salir"


def test_remembers_the_last_turns_that_fit(tmp_path):
    sesion, _ = make_session(tmp_path, auto=False)
    assert sesion._contexto() == ""
    sesion.memoria = [("uno", "a"), ("dos", "b"), ("tres", "c")]
    assert sesion._contexto() == ""        # ctx 32: not even one full turn fits
    # ctx 128 leaves 64 bytes of room: the last two turns
    sesion.cfg = dict(sesion.cfg, ctx=128)
    contexto = sesion._contexto()
    assert "tres" in contexto and "dos" in contexto and "uno" not in contexto
    assert contexto.startswith(repl.USER_MARK)
    sesion.linea("/limpiar")
    assert sesion.memoria == []


def test_every_answer_is_kept_in_memory(tmp_path):
    sesion, _ = make_session(tmp_path, auto=False, seed=0, max_tokens=8)
    sesion.preguntar("hola")
    assert sesion.memoria[0][0] == "hola"
