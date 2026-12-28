"""What the tools beside this file give to programs and agents: one JSON document, with --json.

Every document has a "schema", radeon_780m.NAME.v1. Within v1, fields are added, never renamed or removed. A number that
does not exist is null. "missing" and "warnings" are lists of sentences. "kernel" is the driver's checksum of the machine
code and its size, "Hash-Code size", as in the results of igpu-roofline; "wave" is the number of threads in a wave.
"""

import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

NOT_AN_ORDINARY_RUN = "Shares and counts are those of the capture, at its low clock. Measure speed in an ordinary run."
OLD_COUNTS = (
    "Nothing says when and with which driver this was counted. Before 2026-12-24 the driver counted LDS Instructions and "
    "SALU Instructions far too low once sampled counters (SPM) had been used: do not trust these two."
)


@dataclass
class Capture:
    """A counters.csv and what capture.py wrote beside it. Captures from before 2026-12-28 have only the counters."""

    counters: Path
    rows: list[dict[str, str]]
    run: dict = field(default_factory=dict)
    codes: dict[str, list[dict[str, str]]] = field(default_factory=dict)  # by shader
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def code(self, shader: str) -> dict[str, str] | None:
        """The compiler's statistics of the machine code, if there is only one with this name."""
        found = self.codes.get(shader, [])
        return found[0] if len(found) == 1 else None

    def names(self, shader: str) -> dict:
        code = self.code(shader)
        return {"kernel": code and kernel(code), "wave": code and int(code["subgroup size"]), "shader": shader}

    def unknown_code(self, shader: str) -> str | None:
        if self.code(shader):
            return None
        found = len(self.codes.get(shader, []))
        return f"machine code of {shader}: " + (
            f"the name stands for {found} different programs" if found else f"no code.csv beside {self.counters} has it"
        )

    def head(self) -> dict:
        return {
            "run": self.run.get("run"),
            "driver": self.run.get("driver"),
            "clock_mhz": self.run.get("clock_mhz"),
            "evidence": str(self.counters),
        }


def kernel(code: dict[str, str]) -> str:
    return f"{code['Hash']}-{code['Code size']}"


def read_run(file: Path) -> dict:
    """What a run says about itself. The counters of a run that failed, or that counted nothing, are not used."""
    if not file.exists():
        return {}
    try:
        run = json.loads(file.read_text())
    except ValueError:
        sys.exit(f"{file} is damaged")
    if (kind := run.get("kind", "counting")) != "counting":
        sys.exit(f"{file} is from a {kind} run, so the counters beside it are not its own")
    if code := run.get("exit_code"):
        sys.exit(f"the program ended with code {code}, says {file}: do not use its counters")
    return run


def read_capture(counters: Path) -> Capture:
    with counters.open(newline="") as file:
        capture = Capture(counters, list(csv.DictReader(file)))
    table = counters.with_name("code.csv")
    capture.run = read_run(counters.with_name("run.json"))
    capture.warnings += capture.run.get("warnings", [])
    if not capture.run and "LDS Instructions" in (capture.rows or [{}])[0]:
        capture.warnings.append(OLD_COUNTS)
    if not capture.run.get("driver"):
        capture.missing.append(f"driver and clock: no run.json beside {counters} names them")
    if table.exists():
        with table.open(newline="") as file:
            for row in csv.DictReader(file):
                capture.codes.setdefault(row["shader"], []).append(row)
    else:
        capture.missing.append(f"machine code: there is no code.csv beside {counters}")
    return capture


def kinds(rows: list[dict[str, str]]) -> dict[tuple[tuple[int, int, int], str], list[dict[str, str]]]:
    """Equal dispatches together: same number of workgroups, same shader."""
    found = defaultdict(list)
    for row in rows:
        found[(int(row["x"]), int(row["y"]), int(row["z"])), row["shader"]].append(row)
    return found


def tidy(value):
    """JSON knows no nan. Counts stay exact, and 6 digits are more than any other of these numbers has."""
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return int(value) if value.is_integer() else float(f"{value:.6g}")
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    return [tidy(item) for item in value] if isinstance(value, list | tuple) else value


def document(name: str, **fields) -> dict:
    return tidy({"schema": f"radeon_780m.{name}.v1"} | fields)


def show(what: dict | list) -> None:
    print(json.dumps(what, indent=1, allow_nan=False))
