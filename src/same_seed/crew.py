"""Workers that run many scripts in many worlds. Each worker is one process with tap.py in it."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

TAP = Path(__file__).with_name("tap.py")


class Worker:
    def __init__(self, python: str = sys.executable, limit: float = 120, name: str = "") -> None:
        self.python, self.limit = python, limit
        self.process: subprocess.Popen | None = None
        # hash("a text") differs from process to process. Here it depends on the name, so that a check can be repeated.
        self.environment = os.environ | {"PYTHONHASHSEED": str(zlib.crc32(name.encode()) if name else "random")}

    def ask(self, request: dict) -> dict:
        """Run one script in one world. A script that hangs or kills its process gives an error, not a hang."""
        if self.process is None or self.process.poll() is not None:
            command = [self.python, str(TAP)]
            pipe = subprocess.PIPE
            self.process = subprocess.Popen(
                command, stdin=pipe, stdout=pipe, stderr=subprocess.DEVNULL, encoding="utf-8", env=self.environment
            )
        late = threading.Timer(self.limit, self.process.kill)
        late.start()
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (OSError, ValueError):
            line = ""
        in_time = late.is_alive()
        late.cancel()
        if line:
            return json.loads(line)
        code = self.process.wait()
        answer = {"run": request["run"], "world": request["world"], "seeds": [], "careful": []}
        if in_time:
            return answer | {"error": f"ended the whole process with the code {code}", "again": True}
        return answer | {"error": f"took longer than {self.limit:g} seconds"}

    def close(self) -> None:
        """The process ends when nobody can ask it any more, or at once if it still works on a script."""
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None


def copy_of(folder: Path, place: Path, script: str, result: str) -> Path:
    """The folder without its result file. The copy has the same name, because some scripts make a seed from it.

    AI agents like absolute paths. One that points into the folder of the script is changed to point into the copy.
    """
    copy = shutil.copytree(folder, place / folder.name, ignore=lambda base, _: [result] if Path(base) == folder else [])
    text = (copy / script).read_bytes()
    new = text
    for write in (str, Path.as_posix, lambda path: str(path).replace("\\", "\\\\")):
        old, now = (re.escape(write(folder).encode()), write(copy).encode())
        new = re.sub(old + rb"(?![\w.-])", lambda _, now=now: now, new, flags=re.IGNORECASE if os.name == "nt" else 0)
    if new != text:
        (copy / script).write_bytes(new)
    return copy


def run_all(
    folders: dict[str, Path],
    worlds: Iterable[int | dict],
    script: str,
    result: str,
    workers: int = 2,
    python: str = sys.executable,
    limit: float = 120,
    early: bool = False,
    read: Callable[[str], object] = str,
    tell: Callable[[str, list[dict]], None] = lambda run, answers: None,
) -> dict[str, list[dict]]:
    """Every script in every world. Each script works in a process of its own and in a copy of its folder.

    read gets the number out of a result file, or raises a ValueError. After its first error a script is not tried in
    other worlds, because a run counts only if it has a number in all of them. early allows to stop a script when its
    result is there (see tap.py), if the first world shows that it does not write its result again.
    """
    worlds, stop, crew = list(worlds), threading.Event(), []

    def one(run: str, folder: Path) -> list[dict]:
        folder, answers = folder.resolve(), []
        with tempfile.TemporaryDirectory(prefix="world-", ignore_cleanup_errors=True) as place:
            copy = str(copy_of(folder, Path(place).resolve(), script, result))
            request = {"folder": copy, "script": script, "result": result, "run": run, "original": str(folder)}
            worker = Worker(python, limit, run)
            crew.append(worker)
            for world in worlds:
                if stop.is_set():
                    break
                may_stop = early and bool(answers) and answers[0]["may_stop"]
                question = request | {"world": world, "early": may_stop}
                answer = worker.ask(question)
                if "again" in answer and not stop.is_set():  # a file stayed open or the process ended: try a new one
                    worker.close()
                    request["folder"] = str(
                        copy_of(folder, Path(tempfile.mkdtemp(dir=place)).resolve(), script, result)
                    )
                    answer = worker.ask(question | request)
                if "error" not in answer:
                    try:
                        answer["number"] = read(answer["result"])
                    except ValueError as problem:
                        answer["error"] = str(problem)
                answers.append(answer)
                if "error" in answer:
                    break
            worker.close()
        if not stop.is_set():
            tell(run, answers)
        return answers

    pool = ThreadPoolExecutor(workers)
    jobs = {run: pool.submit(one, run, folder) for run, folder in folders.items()}
    try:
        while wait(jobs.values(), timeout=0.3).not_done:  # short waits, because on Windows Ctrl+C cannot end a long one
            pass
        return {run: job.result() for run, job in jobs.items()}
    finally:
        stop.set()
        for worker in crew:
            if worker.process is not None:
                worker.process.kill()
        pool.shutdown(cancel_futures=True)
