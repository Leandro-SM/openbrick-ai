"""Ponto de entrada principal para a interface web Gradio do OpenBrick-AI."""

from __future__ import annotations

import argparse
import os
from typing import List, Optional


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "nao", "não", "off"}


def get_app(default_demo_mode: bool = True):
    """Constrói e retorna a aplicação Gradio Blocks sem iniciar o servidor."""
    from openbrick_ai.ui import build_app

    return build_app(default_demo_mode=default_demo_mode)


def main(argv: Optional[List[str]] = None) -> None:
    env_demo = _parse_bool_env("OPENBRICK_DEMO_MODE", True)
    env_share = _parse_bool_env("OPENBRICK_SHARE", _parse_bool_env("GRADIO_SHARE", False))
    env_host = os.environ.get("OPENBRICK_HOST") or os.environ.get("GRADIO_SERVER_NAME") or "0.0.0.0"

    raw_port = os.environ.get("OPENBRICK_PORT") or os.environ.get("PORT") or ""
    env_port: Optional[int] = int(raw_port) if raw_port.strip().isdigit() else None

    parser = argparse.ArgumentParser(
        prog="app.py",
        description="Iniciar interface visual OpenBrick-AI (Gradio) em Português (pt-BR).",
    )
    parser.add_argument("--host", default=env_host, help="Endereço de escuta do servidor Gradio")
    parser.add_argument("--port", type=int, default=env_port, help="Porta HTTP do servidor (padrão: 7860 sem --share)")
    parser.add_argument("--share", action="store_true", default=env_share, help="Gerar link público Gradio")
    parser.add_argument("--demo", dest="demo", action="store_true", default=env_demo, help="Iniciar no Modo Sandbox Offline")
    parser.add_argument("--no-demo", dest="demo", action="store_false", help="Iniciar em modo Databricks ao vivo")
    args = parser.parse_args(argv)

    port = args.port
    if port is None and not args.share:
        port = 7860

    from openbrick_ai.ui import launch_app

    launch_app(
        server_name=args.host,
        server_port=port,
        share=bool(args.share),
        default_demo_mode=bool(args.demo),
    )


if __name__ == "__main__":
    main()
