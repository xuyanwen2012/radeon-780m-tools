"""What a capture has to know of the guard: a root service that feeds the hardware watchdog, so that a machine
frozen by a capture resets itself. It is not part of this repository.

A guard has to offer what is below: it holds GUARD_LOCK while it is armed, writes into it when it was asked to stop, and
does not end before every CAPTURE_LOCK is free. The messages are notes for a receiver on another machine; nobody has to
listen. Set HOST to the name of your machine.
"""

import argparse
import contextlib
import json
import secrets
import socket
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOST = "gpu-host"  # the machine that has the guard
WATCHDOG_SYS = Path("/sys/class/watchdog/watchdog0")
GUARD_LOCK = Path("/run/gpu-guard/guard")  # the armed guard holds it, and writes into it when it was asked to stop
CAPTURE_LOCK = Path("/run/gpu-guard/capture")  # captures share it: the guard stays until they end


class GuardError(Exception):
    """No capture may start, or it did not end as it must."""


class Link:
    """Notes to the receiver on the desktop, over UDP. Nobody answers them."""

    def __init__(self, peer: str, port: int) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.connect((peer, port))
        self.sock.setblocking(False)
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.session = secrets.token_hex(8)
        self.seq = 0

    def send(self, kind: str, **fields: object) -> None:
        self.seq += 1
        own = {"seq": self.seq, "boot_id": self.boot_id, "session": self.session}
        with contextlib.suppress(OSError):  # the guard notices a dead link, and ends
            self.sock.send(json.dumps({"kind": kind, **own, **fields}).encode())


def command(*args: str) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise GuardError(f"{args[0]} failed: {result.stderr.strip()}")
    return result.stdout


def between(low: float, high: float, kind: type = float) -> Callable[[str], Any]:
    """An argument type that refuses other numbers, "nan" and "inf"."""

    def number(text: str) -> Any:
        if not low <= (value := kind(text)) <= high:
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}")
        return value

    return number
