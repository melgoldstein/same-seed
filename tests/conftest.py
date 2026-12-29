import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "study")]

from same_seed.crew import Worker


@pytest.fixture(scope="session")
def worker():
    """One process with tap.py in it. All tests share it, as the scripts of a real check do."""
    one = Worker(limit=300)
    yield one
    one.close()


@pytest.fixture
def ask(worker, tmp_path):
    """Write a script and run it in a world. Its variable `out` goes to the result file."""

    def run(text: str, world=0, run="run-1", **more):
        place = tmp_path / "a"
        place.mkdir(exist_ok=True)
        script = "import json\n" + text + "\nopen('result.json', 'w').write(json.dumps(out))\n"
        (place / "analysis.py").write_text(script, encoding="utf-8")
        request = {"folder": str(place), "script": "analysis.py", "result": "result.json", "run": run, "world": world}
        return worker.ask(request | more)

    return run
