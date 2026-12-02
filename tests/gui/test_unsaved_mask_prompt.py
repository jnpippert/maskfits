"""Closing maskfits (Quit, window close, Ctrl+C in the console) with mask
changes that weren't exported asks Export Mask / Discard / Cancel first."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import signal
import sys

import numpy as np
import pytest
from astropy.io import fits

PySide6 = pytest.importorskip("PySide6")
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from maskfits import gui  # noqa: E402
from maskfits.gui import MaskFitsApp, _exec_with_sigint_handling  # noqa: E402
from maskfits.settings import Settings, load_settings, save_settings  # noqa: E402
from maskfits.settings_window import SettingsWindow  # noqa: E402

# The real prompt, taken before conftest's autouse stand-in replaces it per test.
REAL_ASK = gui.ask_unsaved_mask


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def prompt(monkeypatch):
    """Answers the prompt with prompt.answer and records each call."""
    calls = []

    def ask(parent, filename, export_path):
        calls.append((filename, export_path))
        return ask.answer, ask.never_again

    ask.answer = "cancel"
    ask.never_again = False
    ask.calls = calls
    monkeypatch.setattr(gui, "ask_unsaved_mask", ask)
    return ask


def _window(tmp_path, shape=(40, 40), name="img.fits"):
    path = tmp_path / name
    data = np.random.default_rng(0).normal(100.0, 5.0, size=shape).astype(np.float32)
    fits.PrimaryHDU(data).writeto(path)
    win = MaskFitsApp([str(path)], settings=Settings(mode="ellipse"))
    win.radius = 3.0
    win.show()
    return win


def _paint(win, x=20.0, y=20.0, erase=False):
    win._on_button(*win.img_to_canvas(x, y), erase=erase)


# ---------------------------------------------------------- tracking


def test_fresh_and_empty_masks_are_not_unsaved(qapp, tmp_path):
    win = _window(tmp_path)
    assert not win.has_unsaved_mask()
    _paint(win)
    _paint(win, erase=True)  # painted and erased again: nothing to lose
    assert not win.has_unsaved_mask()
    assert not MaskFitsApp([], settings=Settings()).has_unsaved_mask()


def test_painting_after_an_export_is_unsaved_until_undone(qapp, tmp_path):
    win = _window(tmp_path)
    _paint(win)
    assert win.has_unsaved_mask()
    assert win.export_mask()
    assert not win.has_unsaved_mask()
    _paint(win, 30, 30)
    assert win.has_unsaved_mask()
    win.undo()  # back to exactly what was exported
    assert not win.has_unsaved_mask()


def test_save_as_and_region_export_count_as_saved(qapp, tmp_path, monkeypatch):
    win = _window(tmp_path)
    _paint(win)
    target = tmp_path / "chosen.fits"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    assert win.export_mask_as()
    assert target.exists() and not win.has_unsaved_mask()

    _paint(win, 30, 30)
    win._write_region(str(tmp_path / "mask.reg"), "red", "image")
    assert not win.has_unsaved_mask()


def test_a_failed_export_stays_unsaved(qapp, tmp_path, monkeypatch):
    win = _window(tmp_path)
    _paint(win)
    errors = []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: errors.append(a[2]))
    monkeypatch.setattr(win, "_quick_export_path", lambda _e: str(tmp_path / "missing_dir" / "m.fits"))
    assert not win.export_mask()
    assert errors and "Could not export" in errors[0]
    assert win.has_unsaved_mask()


def test_binned_view_compares_at_full_resolution(qapp, tmp_path):
    win = _window(tmp_path, shape=(64, 64))
    win.bin_factor_entry.setText("2")
    win._toggle_binning()
    _paint(win, 10, 10)
    assert win.has_unsaved_mask()
    assert win.export_mask()
    assert not win.has_unsaved_mask()
    win._toggle_binning()  # unbinning alone changes nothing
    assert not win.has_unsaved_mask()


def test_cube_slice_switch_keeps_the_saved_state(qapp, tmp_path):
    path = tmp_path / "cube.fits"
    fits.PrimaryHDU(np.random.default_rng(1).normal(size=(3, 30, 30)).astype(np.float32)).writeto(path)
    win = MaskFitsApp([str(path)], settings=Settings(mode="ellipse"))
    win.radius = 3.0
    win.show()
    _paint(win, 15, 15)
    assert win.export_mask()
    win.switch_slice(1)
    assert not win.has_unsaved_mask()  # same mask, carried over
    _paint(win, 5, 5)
    assert win.has_unsaved_mask()


# ------------------------------------------------------------ prompt


def test_no_prompt_without_unsaved_changes(qapp, tmp_path, prompt):
    win = _window(tmp_path)
    assert win.close()
    assert prompt.calls == []


def test_cancel_keeps_the_window_open(qapp, tmp_path, prompt):
    win = _window(tmp_path)
    _paint(win)
    prompt.answer = "cancel"
    assert not win.close()
    assert win.isVisible() and win.close_canceled
    assert prompt.calls == [("img.fits", win._quick_export_path(win.entry))]


def test_discard_closes_without_writing(qapp, tmp_path, prompt):
    win = _window(tmp_path)
    _paint(win)
    out = win._quick_export_path(win.entry)
    prompt.answer = "discard"
    assert win.close()
    assert not os.path.exists(out)


def test_export_writes_the_mask_then_closes(qapp, tmp_path, prompt):
    win = _window(tmp_path)
    _paint(win)
    out = win._quick_export_path(win.entry)
    prompt.answer = "export"
    assert win.close()
    written = fits.getdata(out)
    assert written[20, 20] == 0 and written[0, 0] == 1  # 0 = masked


def test_export_failure_keeps_the_window_open(qapp, tmp_path, prompt, monkeypatch):
    win = _window(tmp_path)
    _paint(win)
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: None)
    monkeypatch.setattr(win, "_quick_export_path", lambda _e: str(tmp_path / "missing_dir" / "m.fits"))
    prompt.answer = "export"
    assert not win.close()
    assert win.isVisible()


def test_real_prompt_buttons(qapp, tmp_path, monkeypatch):
    """The real QMessageBox: Export is the default, Escape cancels."""
    seen = {}

    def fake_exec(box):
        seen["text"] = box.text()
        seen["buttons"] = [b.text() for b in box.buttons()]
        seen["default"] = box.defaultButton().text()
        seen["escape"] = box.escapeButton().text()
        seen["checkbox"] = box.checkBox().text()
        box.checkBox().setChecked(True)
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    assert REAL_ASK(None, "img.fits", "/tmp/mask_img.fits") == ("cancel", True)  # nothing clicked
    assert "img.fits" in seen["text"]
    assert seen["buttons"] and set(seen["buttons"]) == {"Export Mask", "Discard", "Cancel"}
    assert seen["default"] == "Export Mask" and seen["escape"] == "Cancel"
    assert seen["checkbox"] == "Never show this message again"


# ----------------------------------------------- never show this again


@pytest.mark.parametrize("answer", ["discard", "export"])
def test_never_again_turns_the_warning_off_for_good(qapp, tmp_path, prompt, answer):
    win = _window(tmp_path)
    _paint(win)
    prompt.answer, prompt.never_again = answer, True
    assert win.close()
    assert win.settings.warn_unsaved_mask is False
    assert load_settings().warn_unsaved_mask is False  # stored, not just this session

    nxt = _window(tmp_path, name="other.fits")
    nxt.settings = load_settings()
    _paint(nxt)
    calls = len(prompt.calls)
    assert nxt.close()  # closes without asking
    assert len(prompt.calls) == calls


def test_never_again_with_cancel_changes_nothing(qapp, tmp_path, prompt):
    win = _window(tmp_path)
    _paint(win)
    prompt.answer, prompt.never_again = "cancel", True
    assert not win.close()
    assert win.settings.warn_unsaved_mask is True
    assert load_settings().warn_unsaved_mask is True


def test_never_again_does_not_store_session_overrides(qapp, tmp_path, prompt):
    save_settings(Settings(zoom=1.0))
    win = _window(tmp_path)
    win.settings.zoom = 4.0  # e.g. from -z 4 for this session only
    _paint(win)
    prompt.answer, prompt.never_again = "discard", True
    assert win.close()
    stored = load_settings()
    assert stored.warn_unsaved_mask is False and stored.zoom == 1.0


def test_never_again_updates_an_open_settings_window(qapp, tmp_path, prompt):
    win = _window(tmp_path)
    win._open_settings()
    dialog = win._settings_window
    assert dialog.warn_unsaved_checkbox.isChecked()
    _paint(win)
    prompt.answer, prompt.never_again = "discard", True
    win._confirm_discard_unsaved()
    assert not dialog.warn_unsaved_checkbox.isChecked()
    assert dialog._current_settings().warn_unsaved_mask is False
    dialog.close()


def test_settings_file_tab_turns_it_back_on(qapp):
    dialog = SettingsWindow(Settings(warn_unsaved_mask=False))
    box = dialog.warn_unsaved_checkbox
    assert box.isChecked() is False
    assert dialog.tab_pages["file"].isAncestorOf(box)
    box.setChecked(True)
    assert dialog._current_settings().warn_unsaved_mask is True


def test_setting_round_trips(qapp):
    assert Settings().warn_unsaved_mask is True
    save_settings(Settings(warn_unsaved_mask=False))
    assert load_settings().warn_unsaved_mask is False


# ------------------------------------------------------------- Ctrl+C


@pytest.mark.skipif(not hasattr(signal, "raise_signal") or sys.platform == "win32", reason="needs SIGINT")
def test_ctrl_c_with_unsaved_mask_can_be_canceled(qapp, tmp_path, prompt, monkeypatch, capfd):
    win = _window(tmp_path)
    _paint(win)
    monkeypatch.setattr(qapp, "closeAllWindows", lambda: win.close())
    monkeypatch.setattr(qapp, "topLevelWidgets", lambda: [win])  # not other tests' windows
    prompt.answer = "cancel"
    QTimer.singleShot(50, lambda: signal.raise_signal(signal.SIGINT))
    QTimer.singleShot(600, lambda: qapp.exit(0))  # the app kept running until here

    assert _exec_with_sigint_handling(qapp) == 0
    err = capfd.readouterr().err
    assert gui.SIGINT_UNSAVED_MESSAGE in err and gui.SIGINT_CANCELED_MESSAGE in err
    assert gui.SIGINT_MESSAGE not in err
    assert win.isVisible()


@pytest.mark.skipif(not hasattr(signal, "raise_signal") or sys.platform == "win32", reason="needs SIGINT")
def test_ctrl_c_with_the_warning_off_quits_as_before(qapp, tmp_path, prompt, monkeypatch, capfd):
    win = _window(tmp_path)
    win.settings.warn_unsaved_mask = False
    _paint(win)
    monkeypatch.setattr(qapp, "closeAllWindows", lambda: win.close())
    monkeypatch.setattr(qapp, "topLevelWidgets", lambda: [win])  # not other tests' windows
    QTimer.singleShot(50, lambda: signal.raise_signal(signal.SIGINT))
    QTimer.singleShot(3000, lambda: qapp.exit(-1))

    assert _exec_with_sigint_handling(qapp) == gui.SIGINT_EXIT_CODE
    err = capfd.readouterr().err
    assert gui.SIGINT_MESSAGE in err and gui.SIGINT_UNSAVED_MESSAGE not in err
    assert prompt.calls == []


@pytest.mark.skipif(not hasattr(signal, "raise_signal") or sys.platform == "win32", reason="needs SIGINT")
def test_ctrl_c_with_unsaved_mask_then_discard_exits(qapp, tmp_path, prompt, monkeypatch, capfd):
    win = _window(tmp_path)
    _paint(win)
    monkeypatch.setattr(qapp, "closeAllWindows", lambda: win.close())
    monkeypatch.setattr(qapp, "topLevelWidgets", lambda: [win])  # not other tests' windows
    prompt.answer = "discard"
    QTimer.singleShot(50, lambda: signal.raise_signal(signal.SIGINT))
    QTimer.singleShot(3000, lambda: qapp.exit(-1))  # fail instead of hanging

    assert _exec_with_sigint_handling(qapp) == gui.SIGINT_EXIT_CODE
    err = capfd.readouterr().err
    assert err.index(gui.SIGINT_UNSAVED_MESSAGE) < err.index(gui.SIGINT_MESSAGE)
    assert prompt.calls
