#!/usr/bin/env python3
"""Mac GPU / Prototype 2-B guard for ``train_rec``.

MLX serves Prototype 2-B on :9801. Training must **never** kill that
process. If something is listening, refuse. ``--i-know-2b-is-idle`` is
an operator acknowledgement, not a license to pkill.
"""

from __future__ import annotations

import socket

MLX_PORT = 9801
IDLE_FLAG = "--i-know-2b-is-idle"


class MlxGuardError(RuntimeError):
    """Raised when training would collide with MLX :9801 or 2-B."""


def port_open(host: str = "127.0.0.1", port: int = MLX_PORT, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def assert_safe_to_train(*, i_know_2b_is_idle: bool, host: str = "127.0.0.1") -> None:
    if not i_know_2b_is_idle:
        raise MlxGuardError(
            "Refuse to train without --i-know-2b-is-idle "
            "(Prototype 2-B / MLX :9801 must be idle). "
            "This flag does not kill anything."
        )
    if port_open(host, MLX_PORT):
        raise MlxGuardError(
            f"MLX/2-B still listening on {host}:{MLX_PORT}. "
            "Stop it yourself if it is safe; train_rec will never kill :9801."
        )


def forbidden_kill_tokens() -> tuple[str, ...]:
    """Substrings that must not appear in train_rec process-control code."""
    return (
        "pkill",
        "kill -",
        "kill -9",
        "os.kill",
        "SIGKILL",
        f"kill {MLX_PORT}",
        f":{MLX_PORT}",  # used only in messages / connect, checked separately
    )
