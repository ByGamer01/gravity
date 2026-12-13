# Configuración de ejemplo

Estos ficheros son plantillas: **cópialos a `~/.gravity/` y cambia lo que va entre `< >`**. Las copias rellenas son tuyas y no se suben a ningún sitio; el repo solo lleva las plantillas, y el `.gitignore` evita subir `gravity.env`, `mcp.json` o `atajos.json` rellenos por error.

```bash
mkdir -p ~/.gravity
cp ejemplos/mcp.json ejemplos/atajos.json ejemplos/gravity.env ~/.gravity/
```

| Marcador | Qué es | De dónde sale |
|---|---|---|
| `<TU_USUARIO>` | tu usuario en el ordenador al que se conecta Gravity | `whoami` en ese ordenador |
| `<TU_ORDENADOR>` | el nombre o la IP de ese ordenador en tu red | `hostname` en él (en un Mac, Ajustes → General → Compartir) |
| `<CARPETA_QUE_COMPARTES>` | la carpeta del ordenador que Gravity puede leer | la que tú quieras; mejor una concreta que tu carpeta personal entera |
| `<TOKEN_DE_BOTFATHER>` | el token de tu bot de Telegram | escribe a @BotFather en Telegram, `/newbot` |
| `<TU_NUMERO_DE_CHAT>` | tu número de chat en Telegram | arranca `gravity telegram` sin `--chats`, escríbele al bot y te lo dice |

Para `mcp.json` por SSH, la Raspberry tiene que poder entrar al ordenador **sin contraseña, con tu clave SSH** (`ssh-copy-id <TU_USUARIO>@<TU_ORDENADOR>` una vez). La clave se queda en `~/.ssh` de la Raspberry: nunca en el repo ni en estos ficheros.

La dirección para el móvil (`http://<IP_DE_TU_RASPBERRY>:8765/?k=<CLAVE>`) no hay que escribirla en ningún sitio: `gravity ui --movil` la imprime al arrancar, con la IP de tu red y una clave nueva cada vez (o la tuya con `--clave`).
