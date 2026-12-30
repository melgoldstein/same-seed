"""Run a Python script again with other random seeds, without changing the script.

A script in "world" 0 runs as it was written. In world 7 the seed 42 becomes some other number, the same one for every
script that wrote 42. So scripts that share a seed go on sharing it, and scripts that do not share one stay independent.
A world can also be a swap, for example {"42": 7}: then only the seed 42 becomes 7.

A script without a fixed seed asks the operating system for randomness. Here it gets numbers that depend on the world
and on the name of the run. They differ from run to run, but the whole study can be repeated.

This file is a program of its own. It reads one request per line from its input and answers with one line of JSON:
    {"folder": ..., "script": "analysis.py", "result": "result.json", "run": "a name", "world": 7}
It needs nothing but Python. If numpy is there, numpy is changed too, and with it scikit-learn, scipy and pandas.

Two more fields of a request are free. "original" is the folder that the folder is a copy of: files that a script has
changed come back from there before its next run, and no script may write to it. "early" stops a script at its next draw
after its result file is complete. That saves time if a long extra check follows. It is wrong for a script that writes
its result again later, and "may_stop" in the answer says if this happened.
"""

import contextlib
import gc
import hashlib
import json
import logging
import os
import random
import re
import runpy
import shutil
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

_Random, _urandom = random.Random, os.urandom  # the real ones
WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
CHANGES = {"os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.truncate"}
STARTS = {"subprocess.Popen", "_winapi.CreateProcess", "os.posix_spawn", "os.exec", "os.spawn", "os.system"}
WITH_SEEDS = re.compile(r"python|\.py\b|\b(py|uv|uvx|rscript|julia)\b", re.IGNORECASE)  # programs that may hold a seed
OTHERS = (
    "torch",
    "tensorflow",
    "jax",
    "xgboost",
    "lightgbm",
    "catboost",
    "polars",
    "numba",
)  # they have random generators of their own


def plain(value: object) -> object:
    """numpy.int64(42), 42.0 and 42 are the same seed, and so are [1, 2] and (1, 2)."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return tuple(plain(item) for item in value) if isinstance(value, (list, tuple)) else value


def change_for(world: int | dict) -> Callable[[object], object]:
    """The rule of a world: what becomes of a seed that a script wrote down?"""
    if isinstance(world, dict):
        return lambda value: world.get(str(plain(value)), value)
    if world == 0:
        return lambda value: value
    return lambda value: int.from_bytes(hashlib.sha256(f"{world}|{plain(value)!r}".encode()).digest()[:4], "little")


class Finished(BaseException):
    """The result file is complete, and the script starts to draw other random numbers."""


class Tap:
    """Decides which seed every random generator really gets.

    There is one Tap for the whole process. Libraries keep the classes that they imported in the first world, so these
    classes must ask an object that goes on into the next world.
    """

    def __init__(self) -> None:
        self.leave()

    def enter(self, world: int | dict, run: str, result: Path, early: bool, original: str) -> None:
        number = 0 if isinstance(world, dict) else world
        self.change = change_for(world)
        self.system = _Random(f"{number}|{run}")  # stands in for the operating system
        self.fixed: list[object] = []  # every seed that somebody wrote down
        self.careful: set[str] = set()  # what we saw and could not change
        self.result, self.early = result, early
        self.original = os.path.normcase(original) + os.sep if original else None
        self.first: str | None = None  # the result file as it was when the script drew its next random number

    def leave(self) -> None:
        self.change = self.system = None

    def look(self) -> None:
        """Called before every draw. Is the result there already?"""
        if self.first is None:
            try:
                self.first = read_json(self.result)
            except (OSError, ValueError):
                return  # not there, or only half of it
        if self.early:
            raise Finished

    def urandom(self, size: int) -> bytes:
        if self.system is None:
            return _urandom(size)
        self.look()
        return self.system.getrandbits(8 * size).to_bytes(size, "little") if size else b""

    def fresh(self) -> int:
        """A seed for a generator that was not given one."""
        return int.from_bytes(self.urandom(4), "little")

    def seed(self, value: object) -> object:
        """What a generator gets when it is asked to start from this seed."""
        if self.change is None:
            return value
        self.look()
        if value is None:
            return self.fresh()
        self.fixed.append(plain(value))
        return self.change(value)

    def watch(self, event: str, seen: tuple) -> None:
        """Python calls this before a script opens or removes a file and before it starts another program."""
        if self.system is None:
            return
        if event == "os.fork" and (caller := sys._getframe(1)).f_code.co_name == "_spawnvef":
            event, seen = "os.spawn", (0, caller.f_locals["file"], caller.f_locals["args"])  # os.spawnl on Linux
        if event in STARTS and WITH_SEEDS.search(str(seen[: 3 if event == "os.spawn" else 2])):
            self.careful.add("starts other programs, and the seeds in them stay as they are")
        writes = event == "open" and isinstance(seen[2], int) and seen[2] & WRITES
        if self.original and (writes or event in CHANGES):
            for path in seen[: 1 if writes else 2]:
                if isinstance(path, str) and os.path.normcase(os.path.abspath(path)).startswith(self.original):
                    raise PermissionError(f"it wants to change a file outside its copy: {path}")


def patch_python(tap: Tap) -> Callable[[], None]:
    """Changes the module random. Returns a function that starts its shared generator as a new process would."""

    class Random(_Random):
        def seed(self, a=None, version=2):
            super().seed(tap.seed(a), version)

    Random.__module__, Random.__qualname__ = "random", "Random"  # so that pickle finds it
    shared = random._inst  # behind random.random(), random.shuffle() and the others
    random.Random = Random
    random.seed = lambda a=None, version=2: shared.seed(tap.seed(a), version)
    random._urandom = os.urandom = tap.urandom  # behind secrets, uuid4, SystemRandom and numpy without a seed
    return lambda: shared.seed(tap.fresh())


def patch_numpy(tap: Tap) -> Callable[[], None]:
    """The same for numpy.random. scikit-learn, scipy and pandas get all their randomness from there."""
    import numpy.random as npr

    ready = (npr.bit_generator.ISeedSequence, npr.BitGenerator)  # these got their seed before, do not change it again

    class SameKind(type):
        """isinstance(x, numpy.random.RandomState) must stay true for the generators that numpy made itself."""

        def __instancecheck__(cls, item):
            return isinstance(item, cls.__base__)

    def seeded(original: type) -> type:
        def __init__(self, seed=None, *more, **named):
            if seed is None and named.get("key") is not None:  # Philox takes a key instead of a seed
                named["key"] = tap.seed(named["key"])
            elif not isinstance(seed, ready):
                seed = tap.seed(seed)
            original.__init__(self, seed, *more, **named)

        body = {"__init__": __init__, "__module__": "numpy.random", "__qualname__": original.__name__}
        if original is npr.RandomState:
            body["seed"] = lambda self, seed=None: original.seed(self, tap.seed(seed))
        return SameKind(original.__name__, (original,), body)

    make, reseed = npr.default_rng, npr.seed

    def default_rng(seed=None):
        is_seed = seed is None or isinstance(plain(seed), (int, tuple))
        return make(tap.seed(seed) if is_seed else seed)

    class SeedSequence(npr.SeedSequence):
        def __init__(self, entropy=None, **named):
            super().__init__(tap.seed(entropy), **named)

        def spawn(self, n_children):
            change, tap.change = tap.change, None  # the children start from a seed that is changed already
            try:
                return super().spawn(n_children)
            finally:
                tap.change = change

    for name in ("RandomState", "PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        setattr(npr, name, seeded(getattr(npr, name)))
    npr.SeedSequence = SeedSequence
    npr.default_rng = default_rng
    npr.seed = npr.mtrand.seed = lambda seed=None: reseed(tap.seed(seed))
    npr.mtrand.RandomState = npr.RandomState
    return lambda: reseed(tap.fresh())


def read_json(path: Path) -> str:
    """The text of a file that holds complete JSON. Everything else is a ValueError."""
    text = path.read_text(encoding="utf-8")
    json.loads(text)
    return text


def state(folder: Path) -> dict[Path, tuple | None]:
    """Everything in a folder: the size and the time of every file, None for a folder."""
    found = {}
    for base, folders, files in os.walk(folder):
        found |= {Path(base, name): None for name in folders}
        for name in files:
            facts = os.stat(path := Path(base, name))
            found[path] = (facts.st_size, facts.st_mtime_ns)
    return found


class Runner:
    """Runs scripts, one after the other, each in the world that the request names."""

    def __init__(self) -> None:
        self.tap = Tap()
        self.restart = [patch_python(self.tap)]
        with contextlib.suppress(ImportError):
            self.restart.append(patch_numpy(self.tap))
        sys.addaudithook(self.tap.watch)
        self.home, self.path, self.environment = os.getcwd(), sys.path[1:], dict(os.environ)
        self.before: dict[Path, dict] = {}  # every folder as it was before its first run

    def answer(
        self,
        folder: str,
        script: str,
        result: str,
        run: str,
        world: int | dict,
        early: bool = False,
        original: str = "",
    ) -> dict:
        """One run of the script: its result file and the seeds that it wrote down, or the error."""
        place = Path(folder)
        out = place / result
        try:
            self.put_back(place, out, original)
        except OSError:  # the last run left a file open
            gc.collect()
            try:
                self.put_back(place, out, original)
            except OSError as problem:
                error = f"its folder cannot be cleaned for the next run: {problem}"
                return {"run": run, "world": world, "seeds": [], "careful": [], "error": error, "again": True}
        known, error = set(sys.modules), None
        os.chdir(place)
        new_streams()
        sys.argv, sys.path[:] = [script], [str((place / script).parent), *self.path]
        self.tap.enter(world, run, out, early, original)
        try:
            for restart in self.restart:
                restart()
            with warnings.catch_warnings():
                runpy.run_path(str(place / script), run_name="__main__")
        except Finished:
            pass
        except SystemExit as stop:
            error = None if stop.code in (None, 0) else f"exit {stop.code}"
        except Exception as problem:  # whatever the script does wrong is part of its answer
            error = f"{type(problem).__name__}: {problem}"
        self.tap.leave()
        os.chdir(self.home)  # Windows does not remove a folder in which a program stands
        os.environ.clear()
        os.environ.update(self.environment)
        helpers = [name for name in set(sys.modules) - known if lies_in(sys.modules[name], place)]
        for name in helpers:  # they start fresh next time
            del sys.modules[name]
        close_logs()
        new_streams()
        answer = {"run": run, "world": world, "seeds": self.tap.fixed}
        uses = [f"uses {name}, and the seeds of {name} stay as they are" for name in OTHERS if name in sys.modules]
        answer["careful"] = sorted(self.tap.careful) + uses
        text = None
        if error is None:
            text, error = self.result(out)
        return answer | ({"error": error} if error else {"result": text, "may_stop": text == self.tap.first})

    @staticmethod
    def result(out: Path) -> tuple[str | None, str | None]:
        """The text of the result file, or what is wrong with it."""
        if not out.exists():
            return None, f"wrote no {out.name}"
        with contextlib.suppress(ValueError):
            return read_json(out), None
        gc.collect()  # the script may have left the file open, then its last words are not in it yet
        try:
            return read_json(out), None
        except ValueError as problem:
            return None, f"{out.name} is not complete JSON: {problem}"

    def put_back(self, place: Path, out: Path, original: str) -> None:
        """The folder as it was before the first run: without new files, and with the old text in changed ones."""
        out.unlink(missing_ok=True)
        now = state(place)
        before = self.before.setdefault(place, now)
        for path in sorted(now.keys() - before.keys(), reverse=True):  # what is in a folder comes before the folder
            path.rmdir() if now[path] is None else path.unlink()
        for path, facts in before.items():
            if facts is None:
                path.mkdir(exist_ok=True)
            elif now.get(path) != facts and original and (old := Path(original) / path.relative_to(place)).exists():
                shutil.copy2(old, path)


def lies_in(module: object, place: Path) -> bool:
    """Is it a helper from the folder of the script? A folder without __init__.py has a __path__, but no __file__."""
    facts = getattr(module, "__dict__", {})
    return any(str(path).startswith(str(place)) for path in (facts.get("__file__"), *(facts.get("__path__") or ())))


def close_logs() -> None:
    """A log file that stays open could not be removed before the next run."""
    for logger in [logging.root, *logging.root.manager.loggerDict.values()]:
        for handler in list(getattr(logger, "handlers", ())):
            logger.removeHandler(handler)
            handler.close()


def new_streams() -> None:
    """What a script prints goes nowhere, and there is nothing to read. No run gets streams that the last one closed."""
    sys.stdin = sys.__stdin__ = open(0, encoding="utf-8", closefd=False)  # noqa: SIM115
    sys.stdout = sys.__stdout__ = open(1, "w", encoding="utf-8", errors="replace", closefd=False)  # noqa: SIM115
    sys.stderr = sys.__stderr__ = open(2, "w", encoding="utf-8", errors="replace", closefd=False)  # noqa: SIM115


def main() -> None:
    # The scripts may print, read their input or open windows. Keep our two lines to the outside away from them.
    asked = os.fdopen(os.dup(0), encoding="utf-8")
    told = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    nowhere = os.open(os.devnull, os.O_RDWR)
    for line in (0, 1, 2):
        os.dup2(nowhere, line)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["JOBLIB_MULTIPROCESSING"] = "0"  # n_jobs=2 would start new processes, and nobody would change those
    runner = Runner()
    for line in asked:
        print(json.dumps(runner.answer(**json.loads(line)), default=repr), file=told, flush=True)


if __name__ == "__main__":
    main()
