"""Gravity's graphical interface: a browser window, nothing to install.

    python -m gravity ui                 # opens http://127.0.0.1:8777
    python -m gravity ui -p              # server only, no browser
    python -m gravity ui --port 9000 --mode plan
    python -m gravity ui --mobile         # for phones: home network + key in the URL

Standard library only (`http.server`): the page is a single HTML string with
embedded CSS and JS, so no npm, no build step, no dependencies.
Inference is unchanged; started with `GRAVITY_BACKEND=cupy` on a machine with
an NVIDIA GPU, the header shows it and the work runs on the GPU.

Only one request at a time reaches the model (`candado`): sharing the weights
across generation threads is not safe and not needed.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .backend import describe_backend
from .io import describe
from .modos import MODOS, Modo, modo_guardado, resolver
from .repl import Sesion

PUERTO = 8765


def hay_pantalla() -> bool:
    """Is there a display to open a browser on? Not on a Raspberry Pi over SSH."""
    import os

    if sys.platform == "darwin" or sys.platform.startswith("win"):
        return True

    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


INDICE = """<!doctype html>
<html lang="es">
<meta charset="utf-8">
<title>Gravity</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; --fondo:#0b0b0c; --panel:#141416; --linea:#26262b;
          --text:#e8e8ea; --tenue:#8b8b93; --acento:#7aa2ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--fondo); color:var(--text);
         font: 15px/1.55 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif; }
  header { display:flex; gap:12px; align-items:center; padding:14px 20px;
           border-bottom:1px solid var(--linea); position:sticky; top:0; background:var(--fondo); }
  header strong { font-weight:600; letter-spacing:.2px; }
  header .dato { color:var(--tenue); font-size:12.5px; }
  header .der { margin-left:auto; display:flex; gap:10px; align-items:center; }
  select { background:var(--panel); color:var(--text); border:1px solid var(--linea);
           border-radius:9px; padding:6px 9px; font-size:13px; }
  main { max-width: 780px; margin: 0 auto; padding: 22px 20px 120px; }
  .turno { display:flex; margin: 14px 0; }
  .turno.tu { justify-content:flex-end; }
  .burbuja { max-width: 88%; padding: 11px 14px; border-radius: 14px;
             white-space: pre-wrap; overflow-wrap: anywhere; }
  .tu .burbuja { background:#233457; border:1px solid #2f4570; }
  .el .burbuja { background:var(--panel); border:1px solid var(--linea); }
  .aviso { color:var(--tenue); font-size:12.5px; margin: 4px 2px; }
  footer { position:fixed; bottom:0; left:0; right:0; background:var(--fondo);
           border-top:1px solid var(--linea); padding: 12px 20px; }
  form { max-width:780px; margin:0 auto; display:flex; gap:10px; }
  textarea { flex:1; resize:none; height:52px; background:var(--panel); color:var(--text);
             border:1px solid var(--linea); border-radius:12px; padding:14px;
             font: inherit; }
  button { background:var(--acento); color:#0b1020; border:0; border-radius:11px;
           padding:0 18px; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.5; cursor: default; }
  .pista { max-width:780px; margin:6px auto 0; color:var(--tenue); font-size:12px; }
</style>
<header>
  <strong>Gravity</strong>
  <span class="dato" id="modelo">cargando…</span>
  <div class="der">
    <span class="dato" id="backend"></span>
    <select id="modo" title="qué puede hacer sin preguntar"></select>
  </div>
</header>
<main id="hilo">
  <div class="aviso">
    Escribe y habla. Aprende solo de lo que le cuentas; si le corriges, lo apunta.
  </div>
</main>
<footer>
  <form id="formulario">
    <textarea id="texto" autofocus
      placeholder="Escríbele…  (Enter envía, Shift+Enter salta línea)"></textarea>
    <button id="enviar" type="submit">Enviar</button>
  </form>
  <div class="pista" id="pista"></div>
</footer>
<script>
const hilo = document.getElementById('hilo');
const caja = document.getElementById('texto');
const boton = document.getElementById('enviar');
const selector = document.getElementById('modo');
const pista = document.getElementById('pista');

function burbuja(texto, clase) {
  const turno = document.createElement('div');
  turno.className = 'turno ' + clase;
  const b = document.createElement('div');
  b.className = 'burbuja';
  b.textContent = texto;
  turno.appendChild(b);
  hilo.appendChild(turno);
  turno.scrollIntoView({block: 'end'});
  return b;
}
function aviso(texto) {
  const d = document.createElement('div');
  d.className = 'aviso';
  d.textContent = '· ' + texto;
  hilo.appendChild(d);
}

// The key arrives in the URL (?k=…) from the phone; it is sent on every call.
const CLAVE = new URLSearchParams(location.search).get('k') || '';
function api(ruta, datos) {
  const op = {headers: {'X-Gravity-Key': CLAVE}};
  if (datos !== undefined) {
    op.method = 'POST';
    op.headers['Content-Type'] = 'application/json';
    op.body = JSON.stringify(datos);
  }
  return fetch(ruta, op);
}

async function estado() {
  const r = await api('/api/status');
  if (r.status === 401) {
    pista.textContent = 'falta la clave: abre la URL completa que muestra Gravity';
    return {};
  }
  const d = await r.json();
  document.getElementById('modelo').textContent = d.modelo;
  const bpb = d.bpb ? ' · ' + d.bpb.toFixed(3) + ' bpb' : '';
  document.getElementById('backend').textContent = d.backend + bpb;
  selector.innerHTML = '';
  for (const m of d.modos) {
    const o = document.createElement('option');
    o.value = m.nombre; o.textContent = m.nombre; o.title = m.resumen;
    if (m.nombre === d.modo) o.selected = true;
    selector.appendChild(o);
  }
  pista.textContent = d.resumen;
  return d;
}

selector.addEventListener('change', async () => {
  await api('/api/mode', {mode: selector.value});
  estado();
});

document.getElementById('formulario').addEventListener('submit', async (e) => {
  e.preventDefault();
  const mensaje = caja.value.trim();
  if (!mensaje) return;
  burbuja(mensaje, 'tu');
  caja.value = '';
  boton.disabled = true;
  const esperando = burbuja('…', 'el');
  try {
    const r = await api('/api/chat', {message: mensaje});
    const d = await r.json();
    esperando.textContent = d.respuesta || '(no ha dicho nada)';
    for (const a of d.avisos || []) aviso(a);
  } catch (err) {
    esperando.textContent = 'no he podido responder: ' + err;
  } finally {
    boton.disabled = false;
    caja.focus();
  }
});

caja.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    document.getElementById('formulario').requestSubmit();
  }
});

// Reminders: the page polls every few seconds for any that are due.
setInterval(async () => {
  try {
    const d = await (await api('/api/notices')).json();
    for (const a of d.avisos || []) {
      burbuja(a, 'el');
      if (navigator.vibrate) navigator.vibrate([200, 100, 200]);
      document.title = '⏰ Gravity';
      setTimeout(() => { document.title = 'Gravity'; }, 8000);
    }
  } catch (err) { /* offline: retry on the next tick */ }
}, 3000);

estado().then(() => caja.focus());
</script>
</html>
"""


class Interfaz:
    """The backend behind the page, Telegram, MCP and voice: one session and one lock.

    Without a mode it starts in the saved one, like the terminal.
    """

    def __init__(self, weights=None, modo=None, salida=None):
        self.sesion = Sesion(weights, auto=True, hilo=True, modo=modo or modo_guardado(),
                             preguntable=False, plano=True, out=salida or io.StringIO(),
                             alarmas_en_cola=True)
        self.candado = threading.Lock()

    # ------------------------------------------------------------------ #
    def estado(self) -> dict:
        meta = self.sesion.meta
        return {
            "modelo": describe(self.sesion.cfg),
            "pesos": self.sesion.weights,
            "backend": describe_backend(),
            "bpb": meta.get("val_bpb"),
            "modo": self.sesion.modo.nombre,
            "resumen": self.sesion.modo.resumen,
            "modos": [{"nombre": m.nombre, "resumen": m.resumen} for m in MODOS.values()],
        }

    def cambiar_modo(self, nombre: str) -> dict:
        self.sesion.cambiar_modo(nombre)
        return self.estado()

    def responder(self, mensaje: str) -> dict:
        if not mensaje.strip():
            return {"respuesta": "", "avisos": []}

        with self.candado:
            buffer = io.StringIO()
            anterior, self.sesion.out = self.sesion.out, buffer

            try:
                respuesta = self.sesion.preguntar(mensaje)
                avisos = list(self.sesion._avisos)
                self.sesion._avisos.clear()
            finally:
                self.sesion.out = anterior

        return {"respuesta": respuesta, "avisos": avisos, "modo": self.sesion.modo.nombre}

    def avisos(self) -> dict:
        """Reminders that have come due since the page last polled."""
        pendientes = []

        while self.sesion.alarmas:  # pop one at a time: the clock may append meanwhile
            pendientes.append(self.sesion.alarmas.pop(0))

        return {"avisos": pendientes}

    def cerrar(self) -> None:
        self.sesion.cerrar()


LOCALES = ("127.0.0.1", "localhost", "::1")


def ip_local() -> str:
    """This machine's IP on the home network, reachable from a phone."""
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        s.connect(("10.255.255.255", 1))  # UDP, nothing sent: only selects the interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


MAX_AUDIO = 15 * 16000 * 2  # 15 s of 16-bit PCM at 16 kHz


def crear_servidor(host: str = "127.0.0.1", puerto: int = PUERTO, clave: str | None = None,
                   **kwargs):
    """Return (server, interface). With `puerto=0` the OS picks a free port.

    Outside 127.0.0.1 a key is mandatory: in `auto` mode the session learns from
    what it is sent and saves the checkpoint, which must not be open to the whole network.
    """
    import hmac

    if host not in LOCALES and not clave:
        raise ValueError("escuchar fuera de este equipo exige una clave")

    oido, altavoz = kwargs.pop("oido", None), kwargs.pop("altavoz", None)
    interfaz = Interfaz(**kwargs)

    def autorizado(cabeceras) -> bool:
        if not clave:
            return True

        return hmac.compare_digest(cabeceras.get("X-Gravity-Key", ""), clave)

    class Manejador(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, formato, *args):  # silenced: keep the session output clean
            return

        def _json(self, datos: dict, codigo: int = 200) -> None:
            cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def _html(self) -> None:
            cuerpo = INDICE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):  # noqa: N802
            ruta = self.path.split("?")[0]

            if ruta in ("/", "/index.html"):
                return self._html()

            if not autorizado(self.headers):
                return self._json({"error": "falta la clave"}, 401)

            if ruta == "/api/status":
                return self._json(interfaz.estado())

            if ruta == "/api/notices":
                return self._json(interfaz.avisos())

            return self._json({"error": "no existe"}, 404)

        def _voz(self, pcm: bytes) -> None:
            """Satellite: audio in, spoken reply out; the texts travel in headers."""
            from urllib.parse import quote

            if oido is None or altavoz is None:
                return self._json({"error": "el centro no tiene voz: arráncalo con --voice"}, 503)

            try:
                oido_texto = oido.transcribir(pcm)
            except RuntimeError as exc:
                return self._json({"error": str(exc)}, 503)

            respuesta = (interfaz.responder(oido_texto)["respuesta"] if oido_texto
                         else "no te he oído bien")
            wav = altavoz.sintetizar(respuesta) or b""
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav" if wav else "text/plain; charset=utf-8")
            self.send_header("X-Gravity-Text", quote(oido_texto))
            self.send_header("X-Gravity-Reply", quote(respuesta))
            cuerpo = wav or respuesta.encode("utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_POST(self):  # noqa: N802
            ruta = self.path.split("?")[0]
            largo = int(self.headers.get("Content-Length") or 0)

            if largo > MAX_AUDIO:
                self.close_connection = True  # do not read a body that large
                return self._json({"error": "demasiado audio (máx. 15 s)"}, 413)

            crudo = self.rfile.read(largo) if largo else b"{}"

            # Checked after reading the body: otherwise it would linger on the
            # keep-alive connection.
            if not autorizado(self.headers):
                return self._json({"error": "falta la clave"}, 401)

            if ruta == "/api/voice":
                return self._voz(crudo)

            try:
                datos = json.loads(crudo or b"{}")
            except ValueError:
                return self._json({"error": "json inválido"}, 400)

            if ruta == "/api/chat":
                return self._json(interfaz.responder(str(datos.get("message", ""))))

            if ruta == "/api/mode":
                try:
                    return self._json(interfaz.cambiar_modo(str(datos.get("mode", ""))))
                except KeyError:
                    return self._json({"error": "modo desconocido"}, 400)

            return self._json({"error": "no existe"}, 404)

    servidor = ThreadingHTTPServer((host, puerto), Manejador)
    servidor.daemon_threads = True
    return servidor, interfaz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gravity ui", description="local graphical interface")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--mode", dest="modo", default=None)
    ap.add_argument("--port", dest="puerto", type=int, default=PUERTO)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--mobile", dest="movil", action="store_true",
                    help="listen on the home network for phone access (key required)")
    ap.add_argument("--key", dest="clave", default=None,
                    help="access key; outside 127.0.0.1 one is generated if not given")
    ap.add_argument("-p", "--no-browser", dest="navegador", action="store_false",
                    help="do not open the browser (server only)")
    ap.add_argument("--voice", dest="voz", action="store_true",
                    help="satellite hub: POST /api/voice (audio in, voice out)")
    ap.add_argument("--vosk", default=str(Path.home() / ".gravity" / "vosk"))
    ap.add_argument("--piper", default=None, help="Piper voice (.onnx) for replies")
    args = ap.parse_args(argv)

    if args.movil and args.host in LOCALES:
        args.host = "0.0.0.0"

    if args.host not in LOCALES and not args.clave:
        import secrets

        args.clave = secrets.token_urlsafe(9)

    modo = None

    if args.modo:
        try:
            modo = resolver(args.modo)
        except KeyError:
            print(f"no conozco el modo «{args.modo}»")
            return 2

    voz = {}

    if args.voz:
        from .voz import Altavoz, Oido

        voz = {"oido": Oido(args.vosk), "altavoz": Altavoz(args.piper, escribir=lambda _t: None)}

    try:
        servidor, interfaz = crear_servidor(args.host, args.puerto, clave=args.clave,
                                            weights=args.weights, modo=modo, **voz)
    except OSError as exc:
        # Another program may hold the port: fall back to a free one instead of
        # dying with a traceback in front of the user.
        if args.puerto and getattr(exc, "errno", None) in (48, 98):
            print(f"el puerto {args.puerto} está ocupado; uso uno libre", flush=True)
            servidor, interfaz = crear_servidor(args.host, 0, clave=args.clave,
                                                weights=args.weights, modo=modo, **voz)
        else:
            raise

    puerto = servidor.server_address[1]
    sufijo = f"?k={args.clave}" if args.clave else ""
    url = (f"http://127.0.0.1:{puerto}/{sufijo}" if args.host == "0.0.0.0"
           else f"http://{args.host}:{puerto}/{sufijo}")
    print(f"Gravity en {url} | {describe_backend()} | modo {interfaz.sesion.modo.nombre}",
          flush=True)

    if args.host == "0.0.0.0":
        print(f"Desde el móvil (misma wifi): http://{ip_local()}:{puerto}/{sufijo}",
              flush=True)

    print("Ctrl-C para cerrar.", flush=True)

    if args.navegador and hay_pantalla():
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001 — without a browser the server keeps running
            pass

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        servidor.shutdown()
        servidor.server_close()
        interfaz.cerrar()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
