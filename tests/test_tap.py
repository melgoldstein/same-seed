"""Does a script really get the random numbers of its world, and nothing else?"""

import json
import subprocess
import sys

import pytest

from same_seed.crew import Worker

WAYS = {  # every usual way to write a seed into a script
    "random.seed": "import random\nrandom.seed(42)\nout = [random.random(), random.sample(range(99), 5)]",
    "random.Random": "import random\nout = random.Random(42).sample(range(99), 5)",
    "numpy.seed": "import numpy as np\nnp.random.seed(42)\nout = np.random.rand(3).tolist()",
    "RandomState": "import numpy as np\nout = np.random.RandomState(42).permutation(9).tolist()",
    "default_rng": "import numpy as np\nout = np.random.default_rng(42).permutation(9).tolist()",
    "keyword": "import numpy as np\nout = np.random.default_rng(seed=42).random(2).tolist()",
    "RandomState, seeded later": "import numpy as np\nr = np.random.RandomState()\nr.seed(42)\nout = r.rand()",
    "the older module": "import numpy as np\nout = np.random.mtrand.RandomState(42).rand()",
    "a whole float": "import random\nrandom.seed(42.0)\nout = random.random()",
    "a key": "import numpy as np\nout = np.random.Generator(np.random.Philox(key=42)).random(2).tolist()",
    "after a pickle": "import pickle, random, numpy as np\n"
    "r = np.random.Generator(np.random.PCG64(42)), random.Random(42)\n"
    "a, b = pickle.loads(pickle.dumps(r))\nout = [a.random(), b.random()]",
    "two jobs": "import numpy as np\nfrom sklearn.dummy import DummyClassifier\n"
    "from sklearn.ensemble import BaggingClassifier\n"
    "b = BaggingClassifier(DummyClassifier(), n_estimators=2, random_state=42, n_jobs=2)\n"
    "b.fit(np.arange(30).reshape(-1, 1), [0, 1] * 15)\nout = [np.sort(s)[:9].tolist() for s in b.estimators_samples_]",
    "numpy number": "import numpy as np\nout = np.random.default_rng(np.int64(42)).random(2).tolist()",
    "bit generator": "import numpy as np\nout = np.random.Generator(np.random.PCG64(42)).random(2).tolist()",
    "seed sequence": "import numpy as np\nout = np.random.default_rng(np.random.SeedSequence(42)).random(2).tolist()",
    "scikit-learn": "from sklearn.model_selection import train_test_split\n"
    "out = train_test_split(list(range(40)), random_state=42)[1]",
    "shuffled folds": "from sklearn.model_selection import KFold\n"
    "out = [t.tolist() for _, t in KFold(4, shuffle=True, random_state=42).split(list(range(20)))]",
    "scipy": "from scipy import stats\nout = stats.norm.rvs(size=3, random_state=42).tolist()",
    "pandas": "import pandas as pd\nout = pd.DataFrame({'a': range(30)}).sample(5, random_state=42).index.tolist()",
}


def draw(answer):
    assert "error" not in answer, answer
    return json.loads(answer["result"])


@pytest.mark.parametrize("way", WAYS)
def test_world_0_is_the_script_as_it_was_written(ask, tmp_path, way):
    here = draw(ask(WAYS[way]))
    subprocess.run([sys.executable, "analysis.py"], cwd=tmp_path / "a", check=True)
    assert here == json.loads((tmp_path / "a" / "result.json").read_text())


@pytest.mark.parametrize("way", WAYS)
def test_a_swap_is_the_same_as_writing_another_number(ask, way):
    assert draw(ask(WAYS[way], {"42": 7})) == draw(ask(WAYS[way].replace("42", "7")))


@pytest.mark.parametrize("way", WAYS)
def test_another_world_gives_another_draw_and_the_same_one_every_time(ask, way):
    first, again, other = (draw(ask(WAYS[way], world)) for world in (1, 1, 2))
    assert first == again
    assert len({json.dumps(x) for x in (draw(ask(WAYS[way])), first, other)}) == 3


def test_scripts_that_share_a_seed_go_on_sharing_it(ask):
    text = "import numpy as np\nout = np.random.default_rng({}).random(3).tolist()"
    in_world_5 = [draw(ask(text.format(seed), 5, run)) for run, seed in (("x", 42), ("y", 42), ("z", 43))]
    assert in_world_5[0] == in_world_5[1] != in_world_5[2]


@pytest.mark.parametrize(
    "text",
    [
        "import secrets\nout = secrets.randbelow(2**32)",
        "import os\nout = os.urandom(8).hex()",
        "import random\nout = random.random()",
        "import random\nout = random.Random().random()",
        "import random\nout = random.SystemRandom().random()",
        "import uuid\nout = str(uuid.uuid4())",
        "import numpy as np\nout = np.random.rand()",
        "import numpy as np\nout = np.random.default_rng().random()",
        "import numpy as np\nout = np.random.RandomState().rand()",
        "import numpy as np\nout = np.random.default_rng(np.random.SeedSequence()).random()",
    ],
)
def test_without_a_fixed_seed_every_run_has_its_own_luck_and_it_can_be_repeated(ask, text):
    here, again, other_run, other_world = (
        draw(ask(text, world, run)) for world, run in ((3, "x"), (3, "x"), (3, "y"), (4, "x"))
    )
    assert here == again
    assert len({here, other_run, other_world}) == 3


def test_seeds_are_changed_only_once_on_their_way_into_a_generator(ask):
    long_way = "import numpy as np\nr = np.random\nout = r.Generator(r.PCG64(r.SeedSequence(42))).random(3).tolist()"
    short_way = "import numpy as np\nout = np.random.default_rng(42).random(3).tolist()"
    assert draw(ask(long_way, 6)) == draw(ask(short_way, 6))
    assert ask(long_way, 6)["seeds"] == [42]


def test_children_of_a_seed_are_the_same_on_every_way(ask):
    ways = (
        "[np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]",
        "np.random.default_rng(42).spawn(2)",
    )
    for world in (0, 1):
        one, other = (draw(ask(f"import numpy as np\nout = [r.random() for r in {way}]", world)) for way in ways)
        assert one == other


def test_a_library_that_keeps_an_imported_class_gets_the_seeds_of_the_next_world_too(ask, tmp_path):
    (tmp_path / "library.py").write_text(
        "from numpy.random import RandomState, default_rng\nfrom random import Random\n"
        "def draw(): return [RandomState(1).rand(), default_rng(1).random(), Random(1).random()]\n"
    )
    text = f"import sys\nsys.path.append({str(tmp_path)!r})\nimport library\nout = library.draw()"
    draws = [draw(ask(text, world)) for world in (0, 1, 2)]
    assert all(len(set(column)) == 3 for column in zip(*draws, strict=True))


@pytest.mark.parametrize("line", ["import helper", "from src import helper", "import src.deep.helper as helper"])
def test_helpers_in_the_folder_start_fresh_in_every_world(ask, tmp_path, line):
    for place in ("a", "a/src", "a/src/deep"):  # a folder needs no __init__.py
        (tmp_path / place).mkdir()
        (tmp_path / place / "helper.py").write_text("import numpy as np\nLUCK = np.random.default_rng(42).random()\n")
    assert len({draw(ask(f"{line}\nout = helper.LUCK", world)) for world in (0, 1, 2)}) == 3


def test_a_script_in_a_subfolder_finds_the_helper_beside_it(ask, tmp_path):
    (tmp_path / "a" / "code").mkdir(parents=True)
    (tmp_path / "a" / "code" / "beside.py").write_text("X = 5\n")
    (tmp_path / "a" / "code" / "run.py").write_text(
        "import json, beside\njson.dump(beside.X, open('result.json', 'w'))\n"
    )
    assert draw(ask("", script="code/run.py")) == 5


def test_the_shared_generator_of_scikit_learn_still_counts_as_a_generator(ask):
    text = (
        "from numpy.random import RandomState as R\nfrom sklearn.utils import check_random_state as c\n"
        "out = [isinstance(c(None), R), isinstance(R(1), R)]"
    )
    assert draw(ask(text, 3)) == [True, True]


def test_what_a_script_prints_or_reads_does_not_disturb_the_answers(ask):
    text = "import sys, os\nprint('{\"run\": 1}', flush=True)\nos.write(1, b'x\\n')\nout = [sys.stdin.read()]"
    assert draw(ask(text)) == [""]


def test_errors_are_answers(ask):
    assert ask("out = 1 / 0")["error"].startswith("ZeroDivisionError")
    assert ask("import sys\nsys.exit(3)")["error"] == "exit 3"
    assert ask("import sys\nout = 1\nopen('result.json', 'w').write('5')\nsys.exit(0)")["result"] == "5"


def test_an_old_result_file_is_never_taken_for_a_new_one(ask, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "result.json").write_text("7")
    assert ask("raise SystemExit")["error"] == "wrote no result.json"
    draw(ask("out = 1"))
    assert ask("raise SystemExit")["error"] == "wrote no result.json"


def test_seeds_that_are_lists_texts_or_bytes(ask):
    text = (
        "import random, numpy as np\nrandom.seed({})\nout = [random.random(), np.random.default_rng([42, 1]).random()]"
    )
    for seed in ("'one'", "b'one'"):
        draws = [draw(ask(text.format(seed), world)) for world in (0, 1, 2)]
        assert all(len(set(column)) == 3 for column in zip(*draws, strict=True))
    assert ask(text.format("'one'"), 1)["seeds"] == ["one", [42, 1]]


def test_a_script_may_change_its_streams_and_the_next_run_is_fine(ask):
    text = (
        "import io, sys\nsys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')\n"
        "print('done \u2705')\nout = 1"
    )
    assert [draw(ask(text)), draw(ask(text)), draw(ask("print('fine \u2705')\nout = 2"))] == [1, 1, 2]


def test_what_a_script_sets_for_the_whole_process_is_gone_in_the_next_run(ask):
    text = "import os, sys, warnings\nos.environ['SEED'] = '7'\nsys.path.insert(0, 'x')\nwarnings.simplefilter('error')"
    assert draw(ask(text + "\nout = 1")) == 1
    text = "import os, sys, warnings\nwarnings.warn('old')\nout = [os.environ.get('SEED'), 'x' in sys.path]"
    assert draw(ask(text)) == [None, False]


def test_a_result_file_that_was_left_open(ask):
    text = (
        "import random\nfile = open('result.json', 'w')\njson.dump(random.Random(42).random(), file)\nraise SystemExit"
    )
    assert draw(ask(text)) != draw(ask(text, 1))


def test_every_run_starts_in_the_folder_as_it_was(ask, tmp_path):
    for folder in ("original", "a"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "data.txt").write_text("1234")
    text = (
        "import os, random\nold = open('data.txt').read()\nopen('data.txt', 'w').write('x')\n"
        "os.makedirs('new/deep')\nopen('new/deep/cache', 'w').write('x')\nout = [old, random.random()]"
    )
    draws = [draw(ask(text, world, original=str(tmp_path / "original"))) for world in (1, 2, 3)]
    assert [old for old, _ in draws] == ["1234"] * 3
    assert len({number for _, number in draws}) == 3


def test_a_script_may_read_its_original_folder_but_never_change_it(ask, tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    (original / "mine.txt").write_text("mine")
    path = (original / "mine.txt").as_posix()
    assert draw(ask(f"out = open({path!r}).read()", original=str(original))) == "mine"
    for change in (
        f"open({path!r}, 'w')",
        f"import os\nos.remove({path!r})",
        f"import os\nopen('x', 'w').close()\nos.replace('x', {path!r})",
    ):
        assert "outside its copy" in ask(f"{change}\nout = 1", original=str(original))["error"]
    assert (original / "mine.txt").read_text() == "mine"


@pytest.mark.parametrize(
    "start",
    [
        "subprocess.run([sys.executable, '-c', 'pass'])",
        "subprocess.run('py -c pass', shell=True)",
        "os.system(sys.executable + ' -c pass')",
        "os.spawnl(os.P_WAIT, sys.executable, 'x', '-c', 'pass')",
    ],
)
def test_a_script_that_starts_another_python_is_named(ask, start):
    assert "starts other programs" in ask(f"import os, subprocess, sys\n{start}\nout = 1")["careful"][0]
    assert ask("out = 1")["careful"] == []


def test_work_in_two_processes_stays_in_this_one(ask):
    text = """
import numpy as np
from joblib import Parallel, delayed
out = Parallel(n_jobs=2)(delayed(lambda seed: np.random.default_rng(seed).random())(seed) for seed in (42, 42))
"""
    assert draw(ask(text, 1)) != draw(ask(text, 0))


def test_a_script_that_draws_a_picture_opens_no_window(ask):
    assert draw(ask("import os\nout = os.environ['MPLBACKEND']")) == "Agg"


def test_a_library_with_random_generators_of_its_own_is_named(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "torch.py").write_text("")
    text = f"import sys\nsys.path.append({str(tmp_path)!r})\nimport torch\nopen('result.json', 'w').write('1')\n"
    (tmp_path / "run" / "analysis.py").write_text(text)
    worker = Worker(limit=300)
    request = {
        "folder": str(tmp_path / "run"),
        "script": "analysis.py",
        "result": "result.json",
        "run": "r",
        "world": 1,
    }
    assert worker.ask(request)["careful"] == ["uses torch, and the seeds of torch stay as they are"]
    worker.close()


@pytest.mark.parametrize(
    "log",
    [
        "import logging\nlogging.basicConfig(filename='run.log')\nlogging.warning('x')",
        "import logging\nlogging.getLogger('mine').addHandler(logging.FileHandler('run.log'))",
        "import sys\nsys.stdout = open('run.log', 'w')\nprint('x')",
    ],
)
def test_a_script_may_write_a_log_file(ask, log):
    assert [draw(ask(f"{log}\nimport os\nout = len(os.listdir())", world)) for world in (0, 1, 2)] == [2, 2, 2]


EXTRA = """import random
random.seed(42)
out = random.random()
open("result.json", "w").write(json.dumps(out))
for k in range(5):
    random.seed(k)
{more}
raise SystemExit"""


def test_the_answer_says_if_a_script_may_be_stopped_when_its_result_is_there(ask):
    assert ask(EXTRA.format(more=""))["may_stop"] is True
    assert ask(EXTRA.format(more='open("result.json", "w").write("[1]")'))["may_stop"] is False
    assert ask("out = 1")["may_stop"] is False


def test_an_early_stop_gives_the_same_result_without_the_rest(ask, tmp_path):
    text = EXTRA.format(more=f"open({(tmp_path / 'end').as_posix()!r}, 'a').write('x')")
    whole, short = ask(text, 3), ask(text, 3, early=True)
    assert whole["result"] == short["result"]
    assert (tmp_path / "end").read_text() == "x"


def test_a_half_written_result_is_not_taken_for_a_result(ask):
    text = (
        "import random\nf = open('result.json', 'w')\nf.write('[1, ')\nf.flush()\nrandom.seed(42)\n"
        "f.write('2]')\nf.close()\nrandom.seed(43)\nraise SystemExit"
    )
    assert [draw(ask(text, world, early=True)) for world in (0, 5)] == [[1, 2], [1, 2]]
    assert "not complete JSON" in ask("open('result.json', 'w').write('[1, ')\nraise SystemExit")["error"]
