"""Run the program of every agent again in 200 other worlds. Writes worlds.jsonl.

python worlds.py [WORKERS]      about one hour of processor time, it can be stopped and goes on where it was

One line per run: the seeds that stand in the program, 201 numbers, and if the program can be stopped when its result
is there (see tap.py). Each number is the accuracy of naive Bayes minus the accuracy of logistic regression. The first
one is world 0, the program as it was written.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from same_seed.check import pick, written_seeds
from same_seed.crew import run_all

WORLDS = 200
NUMBER = "naive_bayes - logistic_regression"


def main() -> None:
    out = HERE / "worlds.jsonl"
    done = {json.loads(line)["run"] for line in out.read_text().splitlines()} if out.exists() else set()
    runs = [json.loads(line) for line in (HERE / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    runs = [run for run in runs if not run["why_not"] and run["run"] not in done]
    print(f"{len(done)} runs were ready, {len(runs)} to go", flush=True)

    with tempfile.TemporaryDirectory() as place:
        folders = {}
        for run in runs:
            folder = folders[run["run"]] = Path(place) / run["run"]
            folder.mkdir()
            shutil.copy(HERE / "data" / f"{run['table']}.csv", folder / "data.csv")
            shutil.copy(HERE / "programs" / f"{run['run']}.py", folder / "analysis.py")

        def save(run: str, answers: list[dict]) -> None:
            line, error = {"run": run}, answers[-1].get("error")
            if error:
                line["error"] = error
            else:
                line["seeds"] = written_seeds(answers)
                line["early"] = answers[0]["may_stop"]
                line["careful"] = sorted({note for answer in answers for note in answer["careful"]})
                line["numbers"] = [round(answer["number"], 6) for answer in answers]
            with open(out, "a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(line) + "\n")
            print(run, error or "ok", flush=True)

        workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
        more = {"early": True, "read": lambda text: pick(text, NUMBER), "tell": save}
        run_all(folders, range(WORLDS + 1), "analysis.py", "result.json", workers, limit=900, **more)


if __name__ == "__main__":
    main()
