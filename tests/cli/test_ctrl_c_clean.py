"""Ctrl+C prints one clean line, never a traceback: while the window is
still starting (imports, file loading - before gui's own event-loop handler
takes over) and in the header subcommands. The running-window case is in
tests/gui/test_ctrl_c_shutdown.py."""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from maskfits import cli
from maskfits.cli import SIGINT_EXIT_CODE, SIGINT_MESSAGE

pytestmark = [
    pytest.mark.skipif(not hasattr(signal, "SIGINT"), reason="no SIGINT on this platform"),
    pytest.mark.skipif(sys.platform == "win32", reason="can't deliver SIGINT to a child on Windows"),
]

READY = "starting"


def _run_and_interrupt(startup_code: str) -> subprocess.CompletedProcess:
    """Runs cli.main([]) in a child whose GUI startup is `startup_code`,
    then sends it SIGINT once it reports it's starting."""
    body = textwrap.indent(textwrap.dedent(startup_code).strip(), "    ")
    script = (
        "import sys, time\n"
        "from maskfits import cli\n"
        "def fake_start(_args):\n"
        f"    print({READY!r}, flush=True)\n"
        f"{body}\n"
        "cli._start_gui = fake_start\n"
        "sys.exit(cli.main([]))\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    assert proc.stdout.readline().strip() == READY
    time.sleep(0.2)
    proc.send_signal(signal.SIGINT)
    out, err = proc.communicate(timeout=20)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def test_ctrl_c_during_a_long_load_is_one_clean_line():
    result = _run_and_interrupt("""
        time.sleep(30)  # stands in for loading a big file
    """)
    assert result.returncode == SIGINT_EXIT_CODE
    assert result.stderr.strip() == SIGINT_MESSAGE
    assert "Traceback" not in result.stderr


def test_ctrl_c_during_heavy_imports_is_one_clean_line():
    result = _run_and_interrupt("""
        for _ in range(300):  # importing for real, repeatedly
            for name in [m for m in sys.modules if m.startswith(("astropy", "scipy"))]:
                del sys.modules[name]
            import astropy.io.fits, scipy.optimize  # noqa: E401, F401
    """)
    assert result.returncode == SIGINT_EXIT_CODE
    assert result.stderr.strip() == SIGINT_MESSAGE
    assert "Traceback" not in result.stderr and "Error" not in result.stderr


def test_startup_handler_is_restored_after_the_gui_returns(monkeypatch):
    before = signal.getsignal(signal.SIGINT)
    seen = []
    monkeypatch.setattr(cli, "_start_gui", lambda _a: seen.append(signal.getsignal(signal.SIGINT)) or 0)
    assert cli.main([]) == 0
    assert seen == [cli._exit_on_sigint]
    assert signal.getsignal(signal.SIGINT) is before


def test_ctrl_c_in_a_subcommand_is_one_clean_line(monkeypatch, capsys, tmp_path):
    def interrupted(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_show", interrupted)
    assert cli.main(["show", str(tmp_path / "x.fits")]) == SIGINT_EXIT_CODE
    captured = capsys.readouterr()
    assert captured.err.strip() == SIGINT_MESSAGE
    assert captured.out == ""


def test_gui_uses_the_same_message():
    from maskfits import gui

    assert gui.SIGINT_MESSAGE == SIGINT_MESSAGE
    assert gui.SIGINT_EXIT_CODE == SIGINT_EXIT_CODE == 130
