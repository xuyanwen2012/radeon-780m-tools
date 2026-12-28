"""The facts of the GPU that the tools beside this file need. They are read from the JSON file that GPU_FACTS names.

There are no default values: a tool that needs a fact which the file lacks stops and names it. Fill the file from a document
or a measurement of the GPU that you study, never from another GPU. tests/example-gpu.json shows the names. Its values are
those of a Radeon 780M and serve only to test the tools.
"""

import json
import os
import sys
from pathlib import Path


def facts() -> dict:
    file = os.environ.get("GPU_FACTS") or sys.exit("GPU_FACTS must name the file with the facts of the GPU, see gpu.py")
    return json.loads(Path(file).read_text())


FACTS = facts()


def fact(name: str):
    value = FACTS.get(name)
    if value is None:
        sys.exit(f"{os.environ['GPU_FACTS']} does not say {name}, which this tool needs")
    return value
