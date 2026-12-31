"""Gravity over MCP, in both directions, using only the standard library.

**Server** — `gravity mcp`: another AI (Claude, an IDE, an agent) uses Gravity
as a tool over stdio. In the client's MCP configuration:

    {"mcpServers": {"gravity": {"command": "gravity", "args": ["mcp"]}}}

Tools: `hablar` (same as messaging it: memory, «no lo sé», reminders),
`memoria` (its MEMORY.md) and `herramientas` (those of the MCP servers it is
itself connected to).

**Client** — Gravity uses the MCP servers listed in `~/.gravity/mcp.json`, in the
same format as Claude. To let it use a computer from the Raspberry Pi, launch
the server on that computer over SSH:

    {"mcpServers": {"pc": {"command": "ssh",
        "args": ["<USER>@<HOST>", "npx", "-y",
                 "@modelcontextprotocol/server-filesystem", "<FOLDER>"]}}}

A model this size cannot pick tools by itself, so tools are called explicitly
(`/mcp pc read_file {"path": "..."}`) or through phrase-to-tool shortcuts in
`~/.gravity/shortcuts.json`, like Alexa routines:

    {"apaga la luz": {"server": "casa", "tool": "luz", "arguments": {"on": false}}}
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

VERSION_PROTOCOLO = "2025-06-18"
CASA = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity"))


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #
class ClienteMCP:
    """An MCP server over stdio: JSON-RPC, one message per line."""

    def __init__(self, command: str, args=(), env=None, timeout: float = 60.0):
        self.proc = subprocess.Popen(
            [command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            env={**os.environ, **(env or {})},
        )
        self.timeout = timeout
        self.n = 0
        self.candado = threading.Lock()
        self.pedir("initialize", {"protocolVersion": VERSION_PROTOCOLO, "capabilities": {},
                                  "clientInfo": {"name": "gravity", "version": "0.1"}})
        self._enviar({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _enviar(self, mensaje: dict) -> None:
        self.proc.stdin.write(json.dumps(mensaje, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def pedir(self, metodo: str, params: dict | None = None):
        with self.candado:
            self.n += 1
            mid = self.n
            self._enviar({"jsonrpc": "2.0", "id": mid, "method": metodo, "params": params or {}})
            resultado: list = []
            lector = threading.Thread(target=lambda: resultado.append(self._esperar(mid)),
                                      daemon=True)
            lector.start()
            lector.join(self.timeout)

            if not resultado:
                raise TimeoutError(
                    f"el servidor MCP no contestó a {metodo} en {self.timeout:.0f} s"
                )

            respuesta = resultado[0]

        if "error" in respuesta:
            raise RuntimeError(respuesta["error"].get("message", str(respuesta["error"])))

        return respuesta.get("result", {})

    def _esperar(self, mid: int) -> dict:
        for linea in self.proc.stdout:
            try:
                msg = json.loads(linea)
            except ValueError:
                continue  # some servers write noise to stdout: ignored

            if msg.get("id") == mid and ("result" in msg or "error" in msg):
                return msg

        return {"error": {"message": "el servidor MCP se cerró"}}

    def herramientas(self) -> list[dict]:
        return self.pedir("tools/list").get("tools", [])

    def llamar(self, herramienta: str, argumentos: dict | None = None) -> str:
        r = self.pedir("tools/call", {"name": herramienta, "arguments": argumentos or {}})
        texto = "\n".join(
            c.get("text", "") for c in r.get("content", []) if c.get("type") == "text"
        )
        return (
            ("error: " if r.get("isError") else "")
            + (texto or json.dumps(r, ensure_ascii=False))
        )

    def cerrar(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            self.proc.kill()


class Conexiones:
    """The MCP servers in `~/.gravity/mcp.json`, started on first use."""

    def __init__(self, ruta: Path | str | None = None):
        self.ruta = Path(ruta) if ruta else CASA / "mcp.json"
        self.abiertos: dict[str, ClienteMCP] = {}

    def servidores(self) -> dict:
        try:
            return json.loads(self.ruta.read_text("utf-8")).get("mcpServers", {})
        except (OSError, ValueError):
            return {}

    def cliente(self, nombre: str) -> ClienteMCP:
        if nombre not in self.abiertos:
            conf = self.servidores().get(nombre)

            if conf is None:
                raise KeyError(f"no tengo ningún MCP llamado «{nombre}» en {self.ruta}")

            self.abiertos[nombre] = ClienteMCP(conf["command"], conf.get("args", []),
                                               conf.get("env"))

        return self.abiertos[nombre]

    def cerrar(self) -> None:
        for c in self.abiertos.values():
            c.cerrar()

        self.abiertos.clear()


def atajo(texto: str, ruta: Path | str | None = None) -> dict | None:
    """Is the sentence, ignoring accents and punctuation, a shortcut in `shortcuts.json`?"""
    from .recuerdos import clave

    try:
        atajos = json.loads(Path(ruta or CASA / "shortcuts.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None

    return {clave(k): v for k, v in atajos.items()}.get(clave(texto))


# --------------------------------------------------------------------------- #
# server
# --------------------------------------------------------------------------- #
HERRAMIENTAS = [
    {"name": "chat",
     "description": "Escribirle a Gravity, la IA local: responde, recuerda lo que le "
     "cuentas, dice «no lo sé» y aprende la respuesta, y pone recordatorios.",
     "inputSchema": {"type": "object", "properties": {"message": {"type": "string"}},
                     "required": ["message"]}},
    {"name": "memory", "description": "Lo que Gravity sabe del usuario (su MEMORY.md).",
     "inputSchema": {"type": "object", "properties": {}}},
]


def atender(peticion: dict, interfaz) -> dict | None:
    """A JSON-RPC request → its response (None for a notification)."""
    metodo, mid = peticion.get("method"), peticion.get("id")

    if mid is None:
        return None

    def ok(resultado):
        return {"jsonrpc": "2.0", "id": mid, "result": resultado}

    if metodo == "initialize":
        return ok({"protocolVersion": VERSION_PROTOCOLO, "capabilities": {"tools": {}},
                   "serverInfo": {"name": "gravity", "version": "0.1"}})

    if metodo == "ping":
        return ok({})

    if metodo == "tools/list":
        return ok({"tools": HERRAMIENTAS})

    if metodo == "tools/call":
        nombre = peticion.get("params", {}).get("name")
        args = peticion.get("params", {}).get("arguments", {}) or {}

        if nombre == "chat":
            texto = interfaz.responder(str(args.get("message", "")))["respuesta"]
        elif nombre == "memory":
            md = interfaz.sesion.recuerdos.ruta.with_name("MEMORY.md")
            texto = md.read_text("utf-8") if md.exists() else "todavía no sé nada del usuario."
        else:
            return ok({"content": [{"type": "text", "text": f"no tengo la herramienta {nombre}"}],
                       "isError": True})

        return ok({"content": [{"type": "text", "text": texto}]})

    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"no sé hacer {metodo}"}}


def servir(entrada=None, salida=None, interfaz=None) -> int:
    from .ui import Interfaz

    # Anything training or reminders print must not corrupt the protocol stream.
    salida = salida or sys.stdout
    sys.stdout = sys.stderr
    interfaz = interfaz or Interfaz()

    try:
        for linea in entrada or sys.stdin:
            try:
                respuesta = atender(json.loads(linea), interfaz)
            except ValueError:
                respuesta = {"jsonrpc": "2.0", "id": None,
                             "error": {"code": -32700, "message": "JSON mal formado"}}

            if respuesta is not None:
                salida.write(json.dumps(respuesta, ensure_ascii=False) + "\n")
                salida.flush()
    finally:
        sys.stdout = sys.__stdout__
        interfaz.sesion.cerrar()

    return 0


def main(argv=None) -> int:
    import argparse

    from .modos import ALIAS, MODOS

    ap = argparse.ArgumentParser(prog="gravity mcp",
                                 description="Gravity as an MCP server over stdio")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--mode", dest="modo", default=None, choices=[*MODOS, *ALIAS],
                    help="default: the saved mode")
    args = ap.parse_args(argv)
    from .ui import Interfaz

    # Nothing printed during loading may reach the protocol stream.
    salida = sys.stdout
    sys.stdout = sys.stderr
    return servir(salida=salida, interfaz=Interfaz(weights=args.weights, modo=args.modo))


if __name__ == "__main__":
    raise SystemExit(main())
