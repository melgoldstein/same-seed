"""The workers must survive whatever the scripts do, and must not touch the folders."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from same_seed import crew
from same_seed.crew import Worker, run_all

GOOD = "import json, random\nrandom.seed(42)\njson.dump({'x': random.random()}, open('result.json', 'w'))\n"


def folders(tmp_path, **scripts):
    for name, text in scripts.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "analysis.py").write_text(text)
    return {name: tmp_path / name for name in scripts}


def request(folder):
    return {"folder": str(folder), "script": "analysis.py", "result": "result.json", "run": "r", "world": 1}


def test_a_script_that_hangs_is_stopped_and_the_next_one_runs(tmp_path):
    places = folders(tmp_path, slow="while True: pass\n", good=GOOD)
    worker = Worker(limit=8)
    start = time.monotonic()
    assert worker.ask(request(places["slow"]))["error"] == "took longer than 8 seconds"
    assert time.monotonic() - start < 30
    assert "result" in worker.ask(request(places["good"]))
    worker.close()


def test_a_script_that_ends_the_process_is_an_error_and_the_next_one_runs(tmp_path):
    places = folders(tmp_path, bad="import os\nos._exit(7)\n", good=GOOD)
    worker = Worker(limit=30)
    assert worker.ask(request(places["bad"]))["error"] == "ended the whole process with the code 7"
    assert "result" in worker.ask(request(places["good"]))
    worker.close()


def test_a_python_without_numpy_is_enough_for_scripts_that_need_none(tmp_path):
    (tmp_path / "numpy.py").write_text("raise ImportError('not installed')\n")
    places = folders(tmp_path, plain=GOOD)
    worker = Worker(limit=30)
    worker.environment["PYTHONPATH"] = str(tmp_path)
    answers = [worker.ask(request(places["plain"]) | {"world": world}) for world in (0, 1)]
    assert answers[0]["result"] != answers[1]["result"]
    worker.close()


def test_a_process_that_dies_once_gets_a_second_try(tmp_path):
    mark = str(tmp_path / "mark")
    once = f"import os\nif not os.path.exists({mark!r}):\n    os.mkdir({mark!r})\n    os._exit(3)\n"
    places = folders(tmp_path, once=once + GOOD, always="import os\nos._exit(3)\n")
    answers = run_all(places, range(2), "analysis.py", "result.json")
    assert all("result" in answer for answer in answers["once"]) and len(answers["once"]) == 2
    assert answers["always"][0]["error"] == "ended the whole process with the code 3"


def test_every_run_gets_every_world_and_the_folders_stay_as_they_were(tmp_path):
    places = folders(tmp_path, a=GOOD, b=GOOD, c="raise ValueError('no')\n")
    (tmp_path / "a" / "result.json").write_text("mine")
    answers = run_all(places, range(4), "analysis.py", "result.json")
    assert list(answers) == ["a", "b", "c"]
    numbers = {run: [json.loads(x["result"])["x"] for x in answers[run]] for run in "ab"}
    assert numbers["a"] == numbers["b"] and len(set(numbers["a"])) == 4
    assert [answer["error"] for answer in answers["c"]] == ["ValueError: no"]  # one error is enough
    assert (tmp_path / "a" / "result.json").read_text() == "mine"
    assert not (tmp_path / "b" / "result.json").exists()


def test_every_world_starts_with_the_original_files_and_the_original_folder_is_safe(tmp_path):
    text = (
        "import json\njson.dump(open('data.txt').read(), open('result.json', 'w'))\nopen('data.txt', 'w').write('x')\n"
    )
    evil = "open('/'.join([{!r}, 'evil', 'data.txt']), 'w')\n"  # put together, so nobody finds the path in the text
    places = folders(tmp_path, changes=text, evil="")
    (places["evil"] / "analysis.py").write_text(evil.format(tmp_path.as_posix()))
    for place in places.values():
        (place / "data.txt").write_text("mine")
    answers = run_all(places, range(3), "analysis.py", "result.json")
    assert [answer["result"] for answer in answers["changes"]] == ['"mine"'] * 3
    assert "outside its copy" in answers["evil"][0]["error"]
    assert all((place / "data.txt").read_text() == "mine" for place in places.values())


def test_a_file_that_stays_open_costs_a_new_process_and_not_the_run(tmp_path):
    text = GOOD + "import builtins\nbuiltins.kept = open('open.txt', 'w')\n"  # nobody ever closes it
    answers = run_all(folders(tmp_path, a=text), range(3), "analysis.py", "result.json")["a"]
    assert len({answer["result"] for answer in answers}) == 3


def test_an_absolute_path_to_the_own_folder_leads_into_the_copy(tmp_path):
    text = "import json\nx = open({0!r} + '/data.txt').read()\njson.dump(x, open({0!r} + '/result.json', 'w'))\n"
    ways = {"slash": Path.as_posix, "back": str, "lower": lambda path: str(path).lower()}
    places = folders(tmp_path, **{way: "" for way in ways if way != "lower" or os.name == "nt"})
    for way, place in places.items():
        (place / "analysis.py").write_text(text.format(ways[way](place)))
        (place / "data.txt").write_text(way)
    neighbour = folders(tmp_path, **{"slash-2": ""})["slash-2"] / "note.txt"  # its name starts with the name of a run
    neighbour.write_text("next door")
    with (places["slash"] / "analysis.py").open("a") as script:
        script.write(f"assert open({neighbour.as_posix()!r}).read() == 'next door'\n")
    answers = run_all(places, [0, 1], "analysis.py", "result.json")
    assert {way: [json.loads(x["result"]) for x in lines] for way, lines in answers.items()} == {
        way: [way, way] for way in places
    }
    assert not any((place / "result.json").exists() for place in places.values())


def test_a_seed_from_the_name_of_the_folder_or_from_hash_can_be_repeated(tmp_path):
    text = "import json, os\njson.dump([os.path.basename(os.getcwd()), hash('a')], open('result.json', 'w'))\n"
    places = folders(tmp_path, one=text, two=text)
    first, again = (run_all(places, [0], "analysis.py", "result.json") for _ in range(2))
    assert first == again
    results = {run: json.loads(lines[0]["result"]) for run, lines in first.items()}
    assert [name for name, _ in results.values()] == ["one", "two"]
    assert results["one"][1] != results["two"][1]


def test_only_a_script_that_never_writes_its_result_again_is_stopped_early(tmp_path):
    end = f"random.seed(1)\nopen('{tmp_path.as_posix()}/{{}}', 'a').write('x')\n"
    again = "json.dump({'x': 'final'}, open('result.json', 'w'))\n"
    places = folders(tmp_path, once=GOOD + end.format(1), twice=GOOD + end.format(2) + again)
    answers = run_all(places, range(4), "analysis.py", "result.json", early=True)
    assert (tmp_path / "1").read_text() == "x" and (tmp_path / "2").read_text() == "xxxx"
    assert {x["result"] for x in answers["twice"]} == {'{"x": "final"}'}


def test_ctrl_c_stops_everything_at_once(tmp_path):
    file = (tmp_path / "file").as_posix()
    slow = f"import time\nopen({file!r} + '1', 'w').close()\ntime.sleep(20)\nopen({file!r} + '2', 'w').close()\n"
    folders(tmp_path, a=slow, b=slow, c=slow)
    code = (
        "import sys, threading, time, _thread\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(crew.__file__).parents[1])!r})\n"
        "from same_seed.crew import run_all\n"
        f"started = Path({file!r} + '1')\n"
        "def stop():\n    while not started.exists(): time.sleep(0.1)\n    _thread.interrupt_main()\n"
        "threading.Thread(target=stop, daemon=True).start()\n"
        f"run_all({{k: Path({str(tmp_path)!r}) / k for k in 'abc'}}, range(9), 'analysis.py', 'result.json')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    assert "KeyboardInterrupt" in done.stderr
    time.sleep(3)
    assert not Path(file + "2").exists()
