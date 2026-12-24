"""What Gravity knows about the user, and what the user has corrected: instant memory.

Learning into the weights (`aprender`, the autopilot) is slow and the exam
sometimes rejects it; a personal assistant has to remember right away. This is
the other half: fixed rules, like the agenda, checked before calling the model.

    me llamo Lucía                 ->  ¿cómo me llamo?
    mi color favorito es el azul   ->  ¿cuál es mi color favorito?
    recuerda que Toby es mi perro  ->  ¿qué sabes de mí?
    (le corriges: «no, es …»)      ->  la misma pregunta otra vez da lo corregido
    olvida lo que sabes de mí

When it does not know something it says «no lo sé»; the user's next message is
taken as the answer and stored. In read-only mode nothing is stored or forgotten.

Stored in `~/.gravity/recuerdos.json` (`$GRAVITY_HOME` to relocate it), on the
local machine only, and mirrored to `MEMORY.md` next to it so the user can see
at a glance what it knows. Corrections are also added to the autopilot's
training material, so over time they reach the weights too.
"""

from __future__ import annotations

import json
import os
import re
import threading
import unicodedata
from pathlib import Path

RUTA = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity")) / "recuerdos.json"
SOLO_LECTURA = "en modo lectura no toco la memoria; /mode auto para permitirlo."

# NOMBRE: bare «soy» is too broad («soy de Madrid», «soy programador»):
# only a proper name counts.
_FIN = r"\s*[.!?¡¿]*\s*$"
ME_LLAMO = re.compile(r"^(?:me llamo|mi nombre es|soy|my name is|call me)\s+(.+?)" + _FIN, re.I)
RECUERDA = re.compile(r"^(?:recuerda|acuérdate de|acuerdate de|apunta|remember)\s+"
                      r"(?:que|that)?\s*(.+?)" + _FIN, re.I)
MI_X_ES = re.compile(r"^(?:mi|mis|my)\s+(.+?)\s+(?:es|son|is|are)\s+(.+?)" + _FIN, re.I)
COMO_ME_LLAMO = re.compile(r"^[¿\s]*(?:c[oó]mo me llamo|cu[aá]l es mi nombre|what'?s my name|"
                           r"what is my name|qui[eé]n soy)" + _FIN, re.I)
CUAL_ES_MI = re.compile(r"^[¿\s]*(?:cu[aá]l es|qu[eé] es|cu[aá]les son|what'?s|what is|"
                        r"what are)\s+(?:mi|mis|my)\s+(.+?)" + _FIN, re.I)
QUE_SABES = re.compile(r"^[¿\s]*(?:qu[eé] sabes de m[ií]|qu[eé] recuerdas|"
                       r"what do you know about me|what do you remember)" + _FIN, re.I)
OLVIDA = re.compile(r"^(?:olvida|borra)\s+(?:todo\s+)?(?:lo que sabes de m[ií]|tus recuerdos|"
                    r"lo que recuerdas)" + _FIN, re.I)
NOMBRE = re.compile(r"^[A-ZÁÉÍÓÚÑ][\wáéíóúñü-]*"
                    r"(?:\s+[A-ZÁÉÍÓÚÑ][\wáéíóúñü-]*){0,2}$")


def clave(texto: str) -> str:
    """Normalized question: no accents, case or punctuation."""
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


class Recuerdos:
    def __init__(self, ruta: Path | str | None = None):
        self.ruta = Path(ruta) if ruta else RUTA
        self.candado = threading.Lock()

    def _leer(self) -> dict:
        try:
            datos = json.loads(self.ruta.read_text("utf-8"))
        except (OSError, ValueError):
            datos = {}

        return {"hechos": datos.get("hechos", {}), "notas": datos.get("notas", []),
                "respuestas": datos.get("respuestas", {}), "preguntas": datos.get("preguntas", {})}

    def _escribir(self, datos: dict) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ruta.with_suffix(".tmp")
        tmp.write_text(json.dumps(datos, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(self.ruta)
        md = self.ruta.with_name("MEMORY.md")
        tmp = md.with_suffix(".tmp")
        tmp.write_text(memoria_md(datos), "utf-8")
        tmp.replace(md)

    def _cambiar(self, fn):
        with self.candado:
            datos = self._leer()
            fn(datos)
            self._escribir(datos)

    def todo(self) -> dict:
        with self.candado:
            return self._leer()

    def corregir(self, pregunta: str, correcta: str) -> None:
        """Next time the same question is asked, the given answer is returned."""
        if clave(pregunta) and correcta.strip():
            def poner(d):
                d["respuestas"][clave(pregunta)] = correcta.strip()
                d.setdefault("preguntas", {})[clave(pregunta)] = pregunta.strip()

            self._cambiar(poner)

    def atender(self, texto: str, escribir: bool = True) -> str | None:
        """Reply if the sentence is for the memory; None if it goes to the model.

        With `escribir=False` (read-only mode) it still answers from memory, but a
        sentence that would store or forget something gets SOLO_LECTURA instead.
        """
        texto = (texto or "").strip()

        if not texto:
            return None

        if OLVIDA.match(texto):
            if not escribir:
                return SOLO_LECTURA

            self._cambiar(lambda d: d.update(hechos={}, notas=[], respuestas={}, preguntas={}))
            return "hecho: ya no recuerdo nada de ti."

        if QUE_SABES.match(texto):
            return self.resumen() or (
                "todavía no sé nada de ti. cuéntame: «me llamo …», «mi … es …»."
            )

        if COMO_ME_LLAMO.match(texto):
            nombre = self.todo()["hechos"].get("nombre")
            return f"te llamas {nombre}." if nombre else "no me lo has dicho. ¿cómo te llamas?"

        if m := CUAL_ES_MI.match(texto):
            que = m.group(1).strip().lower()
            valor = self.todo()["hechos"].get(que)

            if valor:
                return f"tu {que} es {valor}."

        if m := ME_LLAMO.match(texto):
            nombre = m.group(1).strip()

            if not texto.lower().startswith("soy") or NOMBRE.match(nombre):
                if not escribir:
                    return SOLO_LECTURA

                self._cambiar(lambda d: d["hechos"].__setitem__("nombre", nombre))
                return f"encantado, {nombre}. me acuerdo."

        if m := MI_X_ES.match(texto):
            if not escribir:
                return SOLO_LECTURA

            que, valor = m.group(1).strip().lower(), m.group(2).strip()
            self._cambiar(lambda d: d["hechos"].__setitem__(que, valor))
            return f"apuntado: tu {que} es {valor}."

        if m := RECUERDA.match(texto):
            if not escribir:
                return SOLO_LECTURA

            nota = m.group(1).strip()
            self._cambiar(lambda d: d["notas"].append(nota) if nota not in d["notas"] else None)
            return f"apuntado: {nota}."

        return self.todo()["respuestas"].get(clave(texto))

    def resumen(self) -> str:
        datos = self.todo()
        lineas = [f"- tu {k}: {v}" for k, v in datos["hechos"].items()]
        lineas += [f"- {n}" for n in datos["notas"]]

        if datos["respuestas"]:
            lineas.append(f"- y {len(datos['respuestas'])} cosas que me enseñaste")

        return "esto sé de ti:\n" + "\n".join(lineas) if lineas else ""


def memoria_md(datos: dict) -> str:
    """Same content as recuerdos.json, in human-readable form."""
    partes = ["# MEMORY.md — lo que Gravity sabe de ti", "",
              "Lo escribe Gravity cada vez que aprende algo; la copia buena es recuerdos.json.", ""]

    if datos["hechos"]:
        partes += (["## Sobre ti", ""] + [f"- **{k}**: {v}" for k, v in datos["hechos"].items()]
                   + [""])

    if datos["notas"]:
        partes += ["## Notas", ""] + [f"- {n}" for n in datos["notas"]] + [""]

    if datos["respuestas"]:
        partes += ["## Lo que me enseñaste", ""]
        partes += [f"- {datos['preguntas'].get(k, k)} → {v}"
                   for k, v in datos["respuestas"].items()] + [""]

    return "\n".join(partes)
