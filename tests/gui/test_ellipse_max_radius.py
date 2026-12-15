"""The ellipse radius limit follows the image: half its longer side (so one
ellipse can just cover it) - larger or smaller than the old fixed 500 px."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from astropy.io import fits

PySide6 = pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from maskfits.gui import MaskFitsApp  # noqa: E402
from maskfits.settings import Settings  # noqa: E402

BIG = (1200, 3000)  # ny, nx -> limit 1500
SMALL = (200, 120)  # -> limit 100


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _write(tmp_path, name, shape):
    path = tmp_path / name
    fits.PrimaryHDU(np.zeros(shape, dtype=np.float32)).writeto(path)
    return str(path)


@pytest.fixture
def win(qapp, tmp_path):
    big = _write(tmp_path, "big.fits", BIG)
    small = _write(tmp_path, "small.fits", SMALL)
    win = MaskFitsApp([big, small], settings=Settings(mode="ellipse"))
    win.show()
    qapp.processEvents()
    yield win
    win.close()


def test_big_image_allows_half_its_longer_side(win):
    assert win._max_radius() == 1500.0
    win._radius_slider.setValue(5000)
    assert win.radius == 1500.0


def test_size_hotkey_grows_past_old_limit(win):
    win.radius = 1490.0
    for _ in range(10):
        win._adjust_shape_size(1)
    assert win.radius == 1500.0


def test_entry_box_accepts_values_past_old_limit(win):
    row = win.tool_options_layout.itemAt(0).layout()  # label, stretch, entry
    entry = row.itemAt(2).widget()
    entry.setText("1200")
    entry.editingFinished.emit()
    assert win.radius == 1200.0
    entry.setText("99999")  # clamps to this image's limit, not the old 500
    entry.editingFinished.emit()
    assert win.radius == 1500.0
    assert entry.text() == win._fmt_slider_value(1500.0)


def test_small_image_limit_is_half_its_longer_side(win, qapp):
    win.next_image()
    qapp.processEvents()
    assert win._max_radius() == 100.0
    win._radius_slider.setValue(400)
    assert win.radius == 100.0
    for _ in range(10):
        win._adjust_shape_size(1)
    assert win.radius == 100.0


def test_switching_to_small_image_clamps_radius_and_slider(win, qapp):
    win._radius_slider.setValue(1400.0)
    assert win.radius == 1400.0
    win.next_image()
    qapp.processEvents()
    assert win.radius == 100.0
    assert win._radius_slider.value() == 100.0
    # and the range grows back on the big image
    win.prev_image()
    qapp.processEvents()
    win._radius_slider.setValue(1500.0)
    assert win.radius == 1500.0


def test_binning_scales_the_limit_with_the_displayed_image(win, qapp):
    win._radius_slider.setValue(1500.0)
    win.bin_factor_entry.setText("2")
    win._toggle_binning()
    qapp.processEvents()
    # 3000 px -> 1500 px displayed: half is 750, radius scales 1500 -> 750
    assert win._max_radius() == 750.0
    assert win.radius == 750.0
    assert win._radius_slider.value() == 750.0
    win._toggle_binning()  # unbin: back to the full-size limit and radius
    qapp.processEvents()
    assert win._max_radius() == 1500.0
    assert win.radius == 1500.0
    assert win._radius_slider.value() == 1500.0
