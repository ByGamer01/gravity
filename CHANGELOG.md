# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

**Breaking:** every command, flag, mode, slash command, MCP tool, setting and API route is now in English with no Spanish aliases (e.g. `gravity fix`, `gravity voice`, `--mode ask`, `/exit`, `~/.gravity/settings.json`), `scripts/conversar.py --ai vibe` lets Mistral Vibe write the conversation data, and code comments, docstrings, test names, secondary READMEs and the Colab notebook are in English, while the model's Spanish data, phrase rules and messages are unchanged, and `serve` adds an OpenAI-compatible `/v1/chat/completions` endpoint, `train --sft` fine-tunes on chat replies only, with no loss on any line of the user's turn and a validation loss that scores only the replies, a saved checkpoint now loads, talks and learns on an NVIDIA GPU through CuPy 13 or later, `/learn` takes `--batch`, `scripts/ensenar.py` teaches Gravity the 134 lessons in `data/lecciones` with `/learn` and asks it before and after, `read-only` mode never writes Gravity's memory (`recuerdos.json`, `MEMORY.md`), still answering from it but storing nothing new there, refusing `/fix`, `/learn`, `/save`, `/evolve` and setting or clearing reminders, and the check that decides when to answer «no lo sé» no longer keeps training caches, so chatting with the 0.5B checkpoint peaks at about 0.73 GB of RAM instead of 1.77 GB, while `gravity info` reads only the checkpoint's metadata and float32 loading needs 0.5 GB less, and the browser window, the Telegram bot, the MCP server and the voice assistant now start in the mode saved with `/mode` instead of always `auto` (`gravity mcp` and `gravity voice` also take `--mode`).

## [0.0.1] - 2026-12-16

First public version: a 588 kB byte-level Spanish model with 1024-byte context that trains and runs on CPU, with chat, memory, reminders, voice, Telegram, MCP and a local web server, and learns from new notes only when an exam confirms it got better.
