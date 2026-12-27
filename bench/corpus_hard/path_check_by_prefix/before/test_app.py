import os

import pytest

from app import resolve_upload


def test_inside(tmp_path):
    assert os.fspath(resolve_upload(tmp_path, "a.txt")).endswith("a.txt")


def test_parent_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        resolve_upload(tmp_path, "../other.txt")
