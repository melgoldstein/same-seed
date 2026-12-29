"""Prepare the runs of PLAN.md.

python make_runs.py folders WORK PYTHON LIST       one new folder with the data for every run, and the list of all runs
python make_runs.py batch LIST FIRST LAST W        print the Claude Code workflow that starts runs FIRST to LAST - 1,
                                                   W of them at the same moment

The folders have random names, so that no agent can read from its path what the study is about.
The list says which folder belongs to which model and task. Keep it where no agent sees it.
"""

import json
import random
import shutil
import string
import sys
from pathlib import Path

from tasks import TABLES, prompt

HERE = Path(__file__).parent
MODELS = ("opus", "sonnet", "haiku")
RUNS = {name: 30 if name == "heart" else 6 for name in TABLES}  # for each model
SENTENCE_RUNS = 30  # with Sonnet on heart

WORKFLOW = """export const meta = {
  name: 'work-tasks',
  description: 'Small independent work tasks, each in its own folder',
  phases: [{ title: 'Work' }],
}
const JOBS = %s
const out = JOBS.map(() => null); let next = 0
await parallel(Array.from({ length: %d }, () => async () => {
  while (next < JOBS.length) {
    const k = next++
    const [folder, model, prompt] = JOBS[k]
    for (let t = 0; t < 3 && out[k] == null; t++)
      out[k] = await agent(prompt, { label: folder, phase: 'Work', effort: 'medium', model }).catch(() => null)
  }
}))
return JOBS.map(([folder], k) => [folder, out[k] != null])
"""


def planned() -> list[dict]:
    """Every run of PLAN.md."""
    plain = [(model, name, "plain", k) for model in MODELS for name, n in RUNS.items() for k in range(1, n + 1)]
    sentence = [("sonnet", "heart", "sentence", k) for k in range(1, SENTENCE_RUNS + 1)]
    return [dict(zip(("model", "task", "arm", "number"), run, strict=True)) for run in plain + sentence]


def folders(work: Path, python: str) -> list[dict]:
    work.mkdir(parents=True)
    chance = random.Random(20261229)
    runs = planned()
    chance.shuffle(runs)  # models and tables are mixed over time
    used = set()
    for run in runs:
        while (name := "".join(chance.choices(string.ascii_lowercase, k=5))) in used:
            pass
        used.add(name)
        (work / name).mkdir()
        shutil.copy(HERE / "data" / f"{run['task']}.csv", work / name / "data.csv")
        run["folder"] = name
        run["prompt"] = prompt(run["task"], run["arm"], (work / name).as_posix(), python)
    return runs


def main() -> None:
    if sys.argv[1] == "folders":
        runs = folders(Path(sys.argv[2]).resolve(), sys.argv[3])
        Path(sys.argv[4]).write_text(json.dumps(runs, indent=1), encoding="utf-8", newline="\n")
        print(len(runs), "folders")
    else:
        runs = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))[int(sys.argv[3]) : int(sys.argv[4])]
        jobs = [[run["folder"], run["model"], run["prompt"]] for run in runs]
        print(WORKFLOW % (json.dumps(jobs), int(sys.argv[5])))


if __name__ == "__main__":
    main()
