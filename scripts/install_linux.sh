#!/bin/sh
# Gravity on Linux: Debian, Ubuntu, Raspberry Pi OS.
# Installs what is missing, then does a small smoke test.
set -eu

cd "$(dirname "$0")/.."

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 no está instalado (sudo apt install python3)" >&2
  exit 1
fi

if ! python3 -c "import numpy" >/dev/null 2>&1; then
  echo "numpy no está; intentando instalarlo…"
  if ! python3 -m pip install --user numpy >/dev/null 2>&1; then
    echo "…sin permisos de pip, pruebo con apt"
    sudo apt-get install -y python3-numpy
  fi
fi

python3 -c "import numpy, sys; print('numpy', numpy.__version__, '| python', sys.version.split()[0])"
python3 -m gravity "Hola" --max-tokens 40
echo
echo "listo. Prueba: python3 -m gravity \"En un lugar\" --max-tokens 200"
