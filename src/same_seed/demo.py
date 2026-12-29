"""The demo: a page in the browser that runs the recorded programs of the agents again while you watch."""

import json
import shutil
import sys
import tempfile
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue
from urllib.parse import parse_qs, urlsplit

from .crew import Worker

HERE = Path(__file__).parent
STUDY = next(place for place in (HERE.parents[1] / "study", HERE / "study") if place.exists() or place.parent == HERE)
PAGE = HERE / "page.html"


class Stage:
    """The programs of all agents that got the heart task, each in a folder of its own, and some workers."""

    def __init__(self, study: Path = STUDY, workers: int = 2) -> None:
        self.numbers = json.loads((study / "numbers.json").read_text(encoding="utf-8"))
        runs = [json.loads(line) for line in (study / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        self.runs = {
            run["run"]: run
            for run in runs
            if run["table"] == "heart" and run["arm"] == "plain" and run["run"] not in self.numbers["do_not_count"]
        }
        self.temporary = tempfile.TemporaryDirectory(prefix="same-seed-", ignore_cleanup_errors=True)
        self.place = Path(self.temporary.name).resolve()
        for run in self.runs:
            (self.place / run).mkdir()
            shutil.copy(study / "data" / "heart.csv", self.place / run / "data.csv")
            shutil.copy(study / "programs" / f"{run}.py", self.place / run / "analysis.py")
        self.locks = {run: threading.Lock() for run in self.runs}  # two worlds of one agent would share its folder
        self.crew: SimpleQueue = SimpleQueue()
        self.workers = [Worker(limit=300) for _ in range(workers)]
        for worker in self.workers:
            self.crew.put(worker)

    def again(self, run: str, world: int | dict) -> dict:
        """The program of this agent, once more. Only the numbers that its random generators start from change."""
        request = {"folder": str(self.place / run), "script": "analysis.py", "result": "result.json", "run": run}
        with self.locks[run]:
            worker = self.crew.get()
            try:
                answer = worker.ask(request | {"world": world, "early": self.numbers["programs"][run]["early"]})
            finally:
                self.crew.put(worker)
        return {"error": answer["error"]} if "error" in answer else short(json.loads(answer["result"]))

    def warm_up(self) -> None:
        """Start the workers and load scikit-learn, so that the first click is fast."""
        some = list(self.runs)[: len(self.workers)]
        with ThreadPoolExecutor(len(self.workers)) as pool:
            list(pool.map(lambda run: self.again(run, 0), some))

    def page(self) -> bytes:
        runs = []
        for name, run in self.runs.items():
            seeds = self.numbers["programs"][name]["seeds"]
            runs.append({"run": name, "model": run["model"], "seeds": seeds, **short(run["result"])})
        data = json.dumps({"runs": runs, "note": self.numbers["note"]}).replace("</", "<\\/")
        return PAGE.read_text(encoding="utf-8").replace("/*DATA*/ null", data).encode()

    def close(self) -> None:
        for worker in self.workers:
            worker.close()
        self.temporary.cleanup()


def short(result: dict) -> dict:
    difference = round(result["naive_bayes"] - result["logistic_regression"], 9)
    return {"rows": sorted(map(int, result["test_rows"])), "side": (difference > 0) - (difference < 0)}


def handler(stage: Stage) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            asked = {key: values[0] for key, values in parse_qs(url.query).items()}
            if url.path == "/":
                self.send(200, "text/html; charset=utf-8", stage.page())
            elif (
                url.path == "/again"
                and asked.get("run") in stage.runs
                and read_world(asked.get("world", "")) is not None
            ):
                answer = stage.again(asked["run"], read_world(asked["world"]))
                self.send(200, "application/json", json.dumps(answer).encode())
            else:
                self.send(404, "text/plain", b"not here")

        def send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, True would let two programs share one port
    daemon_threads = True


def read_world(text: str) -> int | dict | None:
    """ "7" is world 7. "42:7,0:1" is the world in which 42 becomes 7 and 0 becomes 1. None if it is neither."""
    if is_seed(text):
        return int(text)
    pairs = [pair.split(":") for pair in text.split(",")]
    if all(len(pair) == 2 and is_seed(pair[0]) and is_seed(pair[1]) for pair in pairs):
        return {old: int(new) for old, new in pairs}
    return None


def is_seed(text: str) -> bool:
    """numpy takes whole numbers from 0 to 2**32 - 1."""
    return text.isascii() and text.isdigit() and len(text) <= 10 and int(text) < 2**32


def serve(port: int, open_browser: bool = True) -> int:
    stage = Stage()
    server = None
    for number in range(port, port + 20):  # another program may use the first one
        try:
            server = Server(("127.0.0.1", number), handler(stage))
            break
        except (OSError, OverflowError):  # taken, or above 65535
            continue
    if server is None:
        stage.close()
        print(f"No free port between {port} and {port + 19}. Try --port.", file=sys.stderr)
        return 1
    address = f"http://127.0.0.1:{server.server_port}/"
    print(
        f"{len(stage.runs)} programs, written by AI agents, are ready to run again.\nOpen {address}  (Ctrl+C ends it)"
    )
    threading.Thread(target=stage.warm_up, daemon=True).start()
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        server.server_close()
        stage.close()
    return 0
