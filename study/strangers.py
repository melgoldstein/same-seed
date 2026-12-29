"""Do agents that we did not order have favourite numbers too? Counts the seeds in public records of other agents.

Terminal-Bench 2 is a public test for coding agents. An agent does every task five times. In the task bn-fit-modify it
must find a Bayesian network in a table, change it, and draw 10,000 random rows from it. The task names no seed. We read
what the agents wrote. The records (Apache-2.0) stay where they are, we keep only the numbers.

python strangers.py         about ten minutes, because the site asks for slow downloads. Writes strangers.jsonl
"""

import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

DATASET = "datasets/harborframework/terminal-bench-2-leaderboard"
VERSION = "572b2614be2c0cb2527e14f5b1e4026f1072e6c1"
AGENTS, TASK = "submissions/terminal-bench/2.0", "bn-fit-modify"
SEED = re.compile(r"(?:seed|random_state|default_rng)\w*[\"']?\s*[=(:]+\s*(?:int\()?(\d+)", re.IGNORECASE)


def get(url: str) -> tuple[bytes, str | None] | None:
    """The answer and the address of its next page. None if there is no such file."""
    for wait in (0.8, 60, 120, 240):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                more = re.search(r'<([^>]+)>; rel="next"', answer.headers.get("Link") or "")
                return answer.read(), more[1] if more else None
        except urllib.error.HTTPError as problem:
            if problem.code == 404:
                return None
        except OSError:
            pass
    raise SystemExit(f"The site does not answer: {url}")


def folders(path: str) -> list[str]:
    url, found = f"https://huggingface.co/api/{DATASET}/tree/{VERSION}/{quote(path)}", []
    while url:
        text, url = get(url)
        found += [item["path"] for item in json.loads(text) if item["type"] == "directory"]
    return found


def runs_of(agent: str) -> Iterator[str]:
    """The folders of this task. They stand in the folder of the agent or in one of its parts."""
    parts = folders(agent)
    here = [path for path in parts if path.split("/")[-1].startswith(TASK)]
    for part in [] if here else parts:
        here += [path for path in folders(part) if path.split("/")[-1].startswith(TASK)]
    yield from here


def seeds(record: dict) -> list[str] | None:
    """Every seed that the agent wrote, in its order. None if the record does not show what the agent wrote."""
    calls = [call.get("arguments") for step in record.get("steps", []) for call in step.get("tool_calls") or []]
    return [seed for call in calls for seed in SEED.findall(json.dumps(call))] if calls else None


def main() -> None:
    lines, looked = [], 0
    for agent in folders(AGENTS):
        for run in runs_of(agent):
            looked += 1
            answer = get(f"https://huggingface.co/{DATASET}/resolve/{VERSION}/{quote(run)}/agent/trajectory.json")
            written = seeds(json.loads(answer[0])) if answer else None
            if written is not None:
                lines.append({"agent": agent.split("/")[-1], "run": run[len(agent) + 1 :], "seeds": written})
        print(
            f"\r{looked} runs looked at, {len(lines)} show what the agent wrote ", end="", file=sys.stderr, flush=True
        )
    text = "\n".join(json.dumps(line) for line in lines) + "\n"
    Path(__file__).with_name("strangers.jsonl").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
