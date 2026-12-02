"""Shared test setup.

Every test gets its own empty settings location, so nothing a test saves
(Settings window Save, theme editor, shortcut editor, ...) can reach the
real user config in ~/.config/maskfits - it used to, and running the suite
reset the user's own defaults.
"""

import pytest
from PySide6.QtCore import QSettings


@pytest.fixture(autouse=True)
def isolated_settings_store(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("qsettings"))
    for fmt in (QSettings.Format.IniFormat, QSettings.Format.NativeFormat):
        for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
            QSettings.setPath(fmt, scope, path)
    yield path


@pytest.fixture(autouse=True)
def discard_unsaved_masks_on_close(monkeypatch):
    """Closing a window with an unsaved mask asks Export/Discard/Cancel in a
    modal box, which would hang a test that just closes its window. Tests
    of that prompt patch it themselves."""
    try:
        from maskfits import gui
    except ImportError:
        return
    monkeypatch.setattr(gui, "ask_unsaved_mask", lambda *a, **k: ("discard", False))
