"""Names for the shaders in traces: our Mesa calls them spirv-CHECKSUM-SIZE, after their .spv file."""

import zlib
from pathlib import Path


def label(checksum: int, size: int) -> str:
    return f"spirv-{checksum:08x}-{size}"


def names_in(folder: Path | None) -> dict[str, str]:
    """From these labels to the names of the files. Equal files: always the same name."""
    names: dict[str, str] = {}
    for file in sorted(folder.rglob("*.spv"), reverse=True) if folder else ():
        code = file.read_bytes()
        names[label(~zlib.crc32(code) & 0xFFFFFFFF, len(code))] = file.stem  # Mesa keeps the checksum inverted
    return names
