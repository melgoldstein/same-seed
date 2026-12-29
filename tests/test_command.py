"""The command line: folders, wrong input, and who may talk to the demo."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from same_seed import demo
from same_seed.__main__ import find_folders, is_python

SOURCE = Path(demo.__file__).parents[1]


def test_a_folder_that_is_named_twice_counts_once_and_one_without_a_script_is_skipped(tmp_path, monkeypatch, capsys):
    for name in ("run-1", "run-2", "run-3", "run-4"):
        (tmp_path / name).mkdir()
    for name in ("run-1", "run-2", "run-3"):
        (tmp_path / name / "analysis.py").write_text("")
    monkeypatch.chdir(tmp_path)
    found = find_folders(["run-*", "run-1", str(tmp_path / "run-2")], "analysis.py")
    assert list(found) == ["run-1", "run-2", "run-3"]
    assert "Skipped: run-4 has no analysis.py" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="Found 1 folders"):
        find_folders(["run-1", "run-1", "./run-1"], "analysis.py")


def test_a_python_that_is_not_there_gives_one_sentence(tmp_path):
    command = [sys.executable, "-m", "same_seed", "check", str(tmp_path), "--number", "x", "--python", "no-such-python"]
    done = subprocess.run(command, capture_output=True, text=True, cwd=SOURCE, check=False)
    assert done.returncode == 2 and "there is no Python at no-such-python" in done.stderr
    assert is_python(sys.executable) and not is_python("hostname")


def test_strange_letters_end_no_report(tmp_path):
    for run in ("run-1", "run-2", "run-3"):
        (tmp_path / run).mkdir()
        (tmp_path / run / "analysis.py").write_text("raise ValueError('p \u2265 0.05')", encoding="utf-8")
    command = [sys.executable, "-m", "same_seed", "check", f"{tmp_path}/*", "--number", "x", "--workers", "1"]
    setting = os.environ | {"PYTHONIOENCODING": "ascii"}
    done = subprocess.run(command, capture_output=True, cwd=SOURCE, env=setting, check=False)
    assert b"run-3: ValueError: p \\u2265 0.05" in done.stdout
    assert done.returncode == 1  # no run could be judged


class NoStage:
    runs = ()

    def close(self):
        pass


def test_the_demo_listens_only_to_this_computer(monkeypatch, capsys):
    asked = []

    def server(address, handler):
        asked.append(address)
        raise OSError("taken")

    monkeypatch.setattr(demo, "Stage", NoStage)
    monkeypatch.setattr(demo, "Server", server)
    assert demo.serve(5000, open_browser=False) == 1
    assert asked == [("127.0.0.1", port) for port in range(5000, 5020)]
    assert "No free port between 5000 and 5019" in capsys.readouterr().err


def test_a_port_that_does_not_exist_gives_one_sentence(monkeypatch, capsys):
    monkeypatch.setattr(demo, "Stage", NoStage)
    assert demo.serve(65536, open_browser=False) == 1
    assert "Try --port" in capsys.readouterr().err
