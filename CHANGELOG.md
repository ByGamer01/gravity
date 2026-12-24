# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

**Breaking:** every command, flag, mode, slash command, MCP tool, setting and API route is now in English with no Spanish aliases (e.g. `gravity fix`, `gravity voice`, `--mode ask`, `/exit`, `~/.gravity/settings.json`), `scripts/conversar.py --ai vibe` lets Mistral Vibe write the conversation data, and code comments, docstrings, test names, secondary READMEs and the Colab notebook are in English, while the model's Spanish data, phrase rules and messages are unchanged, and `serve` adds an OpenAI-compatible `/v1/chat/completions` endpoint, `train --sft` fine-tunes on chat replies only, with no loss on any line of the user's turn and a validation loss that scores only the replies, a saved checkpoint now loads, talks and learns on an NVIDIA GPU through CuPy 13 or later, `/learn` takes `--batch`, and `scripts/ensenar.py` teaches Gravity the 134 lessons in `data/lecciones` with `/learn` and asks it before and after, and `read-only` mode never writes Gravity's memory (`recuerdos.json`, `MEMORY.md`): it still answers from it but stores nothing new there, and it refuses `/fix`, `/learn`, `/save`, `/evolve` and setting or clearing reminders, while the browser window, the Telegram bot, the MCP server and the voice assistant now start in the mode saved with `/mode` instead of always `auto` (`gravity mcp` and `gravity voice` also take `--mode`).

## [0.0.1] - 2026-12-16

First public version: a 588 kB byte-level Spanish model with 1024-byte context that trains and runs on CPU, with chat, memory, reminders, voice, Telegram, MCP and a local web server, and learns from new notes only when an exam confirms it got better.
