# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Personal PyTorch toolkit — reusable utilities for training callbacks and more. Built on PyTorch, PyTorch Lightning (`lightning`), and torchao.

## Commands

```bash
uv sync                                        # install / update deps
just                                           # lint + typecheck + test (default)
just test                                      # run all tests
just test tests/test_foo.py::test_bar          # run a single test
just lint                                      # ruff check + format check
just fmt                                       # ruff autofix + format
just typecheck                                 # pyrefly check
```

## Architecture

Src layout: all source lives under `src/vs_torch_utils/`.

| Module | Purpose |
|---|---|
| `callbacks.py` | PyTorch Lightning training callbacks |

## Guidelines

See [GUIDELINES.md](GUIDELINES.md).
