"""El TUI: lo que se puede comprobar sin una terminal delante."""

import curses

from gravity import tui


def test_la_charla_junta_lo_que_llega_a_trozos():
    charla = tui.Charla()
    repintes = []
    charla.pintar = lambda: repintes.append(1)
    charla.write("❯ hola\n⏺ ")
    charla.write("Ho")
    charla.write("la.\n")
    assert charla.lineas == ["❯ hola", "⏺ Hola.", ""]
    assert len(repintes) == 3


def test_envolver_parte_y_guarda_el_rol():
    filas = tui.envolver(["❯ " + "a" * 25, "· aviso", "respuesta"], 10)
    assert [r for _, r in filas[:3]] == ["usuario"] * 3
    assert all(len(t) <= 10 for t, _ in filas)
    assert filas[-2] == ("· aviso", "tenue")
    assert filas[-1] == ("respuesta", "texto")


def test_editor_escribe_borra_y_recuerda():
    ed = tui.Editor()
    for ch in "hola":
        assert ed.tecla(ch) is None
    ed.tecla(curses.KEY_LEFT)
    ed.tecla("\x7f")              # borra la «l»
    assert ed.texto == "hoa" and ed.cursor == 2
    assert ed.tecla("\n") == "hoa"
    assert ed.texto == ""
    ed.tecla(curses.KEY_UP)
    assert ed.texto == "hoa"
    ed.tecla(curses.KEY_DOWN)
    assert ed.texto == ""


def test_todos_los_temas_tienen_todos_los_colores():
    for tema in tui.TEMAS.values():
        assert all(rol in tema for rol in tui.ROLES)
        assert set(tema["luna"]) <= set(tui.PALETA)


def test_las_lunas_usan_la_paleta():
    for fila in tui.LUNITA:
        assert set(fila) <= set(tui.PALETA) | {" "}


def test_la_barra_ensena_los_comandos_y_filtra():
    assert len(tui.sugerencias("/")) == len(tui.COMANDOS)
    assert [c for c, _ in tui.sugerencias("/m")] == ["/modelo", "/modo", "/mejorar"]
    assert tui.sugerencias("/modo plan") == []      # con argumentos ya no estorba
    assert tui.sugerencias("hola") == []


def test_los_comandos_del_menu_existen(tmp_path):
    from gravity import model, repl
    from gravity.io import save

    tiny = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}
    base = save(tmp_path / "t.npz", model.init_params(tiny, 0), dict(tiny), meta={"name": "g"})
    charla = tui.Charla()
    sesion = repl.Sesion(base, out=charla, color=False, stats=False, auto=False)
    propios = {"/tema", "/theme", "/esfuerzo", "/effort", "/idioma", "/language", "/limpiar",
               "/clear", "/salir", "/exit", "/mejorar", "/evolve"}  # mejorar entrena: lento
    for orden in [c for es, _, en, _ in tui.COMANDOS for c in (es, en)]:
        if orden not in propios:
            sesion.linea(orden)
            assert "no conozco" not in charla.lineas[-2], orden


def test_en_ingles_el_menu_y_los_niveles_tambien(monkeypatch):
    from gravity import idioma

    monkeypatch.setattr(idioma, "ACTUAL", "en")
    assert [c for c, _ in tui.sugerencias("/m")] == ["/model", "/mode"]
    assert tui.sugerencias("/he") == [("/help", "every command, with its usage")]
    assert tui.nivel("medio") == "medium"
