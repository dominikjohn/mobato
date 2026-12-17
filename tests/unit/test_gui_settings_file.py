"""The GUI notices when its settings file could not be written."""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("qtpy")
pytest.importorskip("PyQt5")


class _Store:
    def __init__(self, path):
        self.path = path

    def fileName(self):  # noqa: N802 - QSettings' name
        return str(self.path)


@pytest.mark.skipif(sys.platform in ("darwin", "win32"),
                    reason="settings are kept outside a file there")
def test_an_empty_settings_file_is_not_written(tmp_path):
    from mobato.gui.beamtime import settings_written
    path = tmp_path / "beamtime.conf"
    path.write_text("")                 # what a full home directory leaves
    assert not settings_written(_Store(path), "/data/11022060")
    path.write_text("[General]\nrecent=/data/11022060\n")
    assert settings_written(_Store(path), "/data/11022060")
    assert not settings_written(_Store(tmp_path / "missing.conf"), "/data/x")


def test_settings_outside_a_file_count_as_written(tmp_path, monkeypatch):
    from mobato.gui import beamtime
    monkeypatch.setattr(beamtime.sys, "platform", "darwin")
    assert beamtime.settings_written(_Store(tmp_path / "x.plist"), "/data/x")
