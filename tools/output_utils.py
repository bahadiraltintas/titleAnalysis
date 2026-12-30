"""Publish a complete generated directory, preserving the former result on failure."""
from pathlib import Path

def publish(stage, output, marker):
    stage, output = Path(stage), Path(output)
    if not output.exists():
        stage.rename(output)
        return
    if not (output / marker).is_file():
        raise ValueError(f"Refusing to replace unrecognized output directory: {output}")
    backup = stage.parent / "previous"
    output.rename(backup)
    try:
        stage.rename(output)
    except BaseException:
        backup.rename(output)
        raise
