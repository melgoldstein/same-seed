"""The page and its small server, with a study of three agents."""

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

import pytest

from same_seed.demo import Server, Stage, handler, read_world

PROGRAM = """import json
from sklearn.model_selection import train_test_split
rows = train_test_split(range(303), test_size=0.25, random_state={seed})[1]
json.dump({{"naive_bayes": rows[0] / 303, "logistic_regression": 0.5, "test_rows": rows}}, open("result.json", "w"))
"""
DATA = Path(__file__).parents[1] / "study" / "data" / "heart.csv"


@pytest.fixture(scope="module")
def address(tmp_path_factory):
    study = tmp_path_factory.mktemp("study")
    (study / "data").mkdir()
    (study / "programs").mkdir()
    (study / "data" / "heart.csv").write_bytes(DATA.read_bytes())
    runs = []
    for name, seed in (("opus-1", 42), ("sonnet-1", 42), ("haiku-1", 0), ("haiku-2", 42)):
        (study / "programs" / f"{name}.py").write_text(PROGRAM.format(seed=seed))
        result = {"naive_bayes": 0.8, "logistic_regression": 0.7, "test_rows": [3, 1]}
        runs.append({"run": name, "model": name[:-2], "table": "heart", "arm": "plain", "result": result})
    (study / "runs.jsonl").write_text("\n".join(map(json.dumps, runs)))
    programs = {run["run"]: {"seeds": [42], "early": True} for run in runs}
    note = "a note with </script><b> in it"
    numbers = {"do_not_count": {"haiku-2": "left its folder"}, "programs": programs, "note": note}
    (study / "numbers.json").write_text(json.dumps(numbers))
    stage = Stage(study, workers=2)
    server = Server(("127.0.0.1", 0), handler(stage))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    stage.close()


def get(url):
    with urllib.request.urlopen(url, timeout=60) as answer:
        return answer.read().decode()


def test_the_page_holds_the_runs_that_count(address):
    page = get(address + "/")
    data = json.loads(page.split("const DATA = ")[1].split(";\n")[0].replace("<\\/", "</"))
    assert [run["run"] for run in data["runs"]] == ["opus-1", "sonnet-1", "haiku-1"]
    assert data["runs"][0] == {"run": "opus-1", "model": "opus", "seeds": [42], "rows": [1, 3], "side": 1}
    assert "</script><b>" not in page


def test_a_press_on_the_button_runs_the_program_with_the_other_number(address):
    from sklearn.model_selection import train_test_split

    def rows(run, world):
        return json.loads(get(f"{address}/again?run={run}&world={world}"))["rows"]

    drawn = {seed: sorted(train_test_split(range(303), test_size=0.25, random_state=seed)[1]) for seed in (0, 1, 7, 42)}
    assert rows("opus-1", "42:7,0:1") == rows("sonnet-1", "42:7,0:1") == drawn[7]
    assert rows("haiku-1", "42:7,0:1") == drawn[1]
    assert rows("opus-1", "0") == drawn[42]
    assert rows("opus-1", "5") == rows("sonnet-1", "5") != drawn[42]


def test_two_presses_at_the_same_moment_do_not_mix_their_worlds(address):
    urls = [f"{address}/again?run=opus-1&world={world}" for world in range(1, 5)] * 3
    alone = [get(url) for url in urls[:4]]
    with ThreadPoolExecutor(12) as pool:
        assert list(pool.map(get, urls)) == alone * 3


class SlowWorker:
    """Writes down when two of them work in the same folder at the same moment."""

    busy, mixed = set(), []

    def ask(self, request):
        self.mixed += [request["world"]] if request["folder"] in self.busy else []
        self.busy.add(request["folder"])
        time.sleep(0.3)
        self.busy.discard(request["folder"])
        return {"result": '{"naive_bayes": 1, "logistic_regression": 0, "test_rows": [1]}'}


def test_two_worlds_of_one_agent_wait_for_each_other(tmp_path):
    stage = Stage.__new__(Stage)  # without its programs and its processes
    stage.place, stage.locks, stage.crew = tmp_path, {"one": threading.Lock()}, SimpleQueue()
    stage.numbers = {"programs": {"one": {"early": True}}}
    for _ in range(2):
        stage.crew.put(SlowWorker())
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda world: stage.again("one", world), (1, 2)))
    assert answers == [{"rows": [1], "side": 1}] * 2 and SlowWorker.mixed == []


@pytest.mark.parametrize(
    "path",
    ["/again?run=opus-1", "/again?run=../x&world=1", "/again?run=opus-1&world=x", "/again?run=haiku-2&world=1", "/x"],
)
def test_anything_else_is_refused(address, path):
    with pytest.raises(urllib.error.HTTPError) as refused:
        get(address + path)
    assert refused.value.code == 404


def test_worlds_in_the_address():
    assert read_world("12") == 12
    assert read_world("42:7,0:1") == {"42": 7, "0": 1}
    assert [read_world(text) for text in ("", "-1", "42", "42:", "42:x", "4294967296", "1:2:3", "٣", "9" * 5000)] == [
        None, None, 42, None, None, None, None, None, None
    ]  # fmt: skip


def test_two_servers_never_share_a_port(address):
    port = int(address.rsplit(":", 1)[1])
    with pytest.raises(OSError):
        Server(("127.0.0.1", port), None)
