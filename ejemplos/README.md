# Example configuration

These files are templates: **copy them to `~/.gravity/` and replace whatever is between `< >`**. The filled-in copies are yours and are not uploaded anywhere; the repo only ships the templates, and `.gitignore` prevents committing a filled-in `gravity.env`, `mcp.json` or `shortcuts.json` by mistake.

```bash
mkdir -p ~/.gravity
cp ejemplos/mcp.json ejemplos/shortcuts.json ejemplos/gravity.env ~/.gravity/
```

| Placeholder | What it is | Where to find it |
|---|---|---|
| `<TU_USUARIO>` | your user name on the computer Gravity connects to | `whoami` on that computer |
| `<TU_ORDENADOR>` | the name or IP of that computer on your network | `hostname` on it (on a Mac, Settings → General → Sharing) |
| `<CARPETA_QUE_COMPARTES>` | the folder on that computer that Gravity can read | any folder you choose; a specific one is better than your whole home folder |
| `<TOKEN_DE_BOTFATHER>` | your Telegram bot token | message @BotFather on Telegram, `/newbot` |
| `<TU_NUMERO_DE_CHAT>` | your Telegram chat ID | start `gravity telegram` without `--chats`, message the bot and it tells you |

For `mcp.json` over SSH, the Raspberry Pi must be able to log in to the computer **without a password, using your SSH key** (`ssh-copy-id <TU_USUARIO>@<TU_ORDENADOR>` once). The key stays in the Raspberry Pi's `~/.ssh`: never in the repo or in these files.

The address for your phone (`http://<IP_DE_TU_RASPBERRY>:8765/?k=<CLAVE>`) does not need to be written anywhere: `gravity ui --mobile` prints it at startup, with your network IP and a new key each time (or your own with `--key`).
