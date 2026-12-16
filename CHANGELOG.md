# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Code comments, docstrings, test names, secondary READMEs and the Colab notebook are now in English, `scripts/conversar.py --ia vibe` lets Mistral Vibe write the conversation data, and the code follows a documented layout style (blank lines around blocks, 100-column lines), with no change in behaviour or in the model's Spanish data, rules and messages.

## [0.0.1] - 2026-12-16

First public version: a 588 kB byte-level Spanish model with 1024-byte context that trains and runs on CPU, with chat, memory, reminders, voice, Telegram, MCP and a local web server, and learns from new notes only when an exam confirms it got better.
