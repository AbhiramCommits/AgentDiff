from pathlib import Path


def resolve_upload(root, name):
    base = Path(root).resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base):
        raise ValueError("path is outside the upload directory")
    return target
