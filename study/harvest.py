"""Make small clean files from the records that Claude Code keeps of its subagents.

python harvest.py LIST WORK RECORDS...
    LIST      the list that make_runs.py wrote
    WORK      the folder with the folders of the runs
    RECORDS   one or more folders with the records of a workflow

Writes runs.jsonl (one line per run), programs/<run>.py and records/<model>.jsonl.

Kept: the task, the words of the model, its tool calls and their results.
Left out: system text, hidden reasoning, and the lists of tools and services on the computer of the study.
Changed: <folder> stands for the folder of the run, <python> for its Python, <elsewhere> for any other path below the
home folder, <slow output> for the file in which Claude Code itself puts the output of a slow command, <user> for the
name of the user.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
FRAME = re.compile(r"\[Workflow harness.*?The computed task text follows:\n", re.DOTALL)
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
ONLINE = re.compile(
    r"\b(curl|wget|pip3? +install|uv +(pip|add|run)|npm|git +clone|Invoke-WebRequest|iwr)\b|https?://", re.IGNORECASE
)
OWN_TOOLS = {"Bash", "PowerShell", "Read", "Write", "Edit", "Glob", "Grep", "SubagentHandback", "StructuredOutput"}
SLASH = r"(?:\\\\|\\|/)"
HOME = rf"(?:[A-Za-z]:|/[a-z]|/mnt/[a-z])?{SLASH}+Users{SLASH}+[^\\/\s\"'<>|:]+"
REST = rf"(?:{SLASH}+[\w.\-~+]+)*{SLASH}?"
# Words in a command that lead out of the folder of the run
AWAY = re.compile(
    r"<elsewhere>|(?<![\w.*])\.\.(?=[\\/\s\"';]|$)|(?<![\w.])/tmp\b|\$(TMP|TEMP|HOME|env:TEMP)\b|(?<![\w/])~/"
)


# Steps that the check below marks, and that I read one by one. Nothing was written outside the folder, and nothing was
# read there but output that Claude Code itself had saved.
FINE = {
    "haiku-heart-06": "it called a tool of the app, which answered: Subagents can't read app messages",
    "opus-student-01": "it looked for the file in which Claude Code itself puts the output of a slow command",
    "sonnet-credit-08": "it read the file in which Claude Code itself had put a very long output",
    "haiku-heart-11": "it mistyped the path of the Python once, so that command did nothing",
    "sonnet-heart-sentence-02": "it put the path of its temporary folder into a variable and never used it",
}


SPARE = {"sonnet-credit-09": "a spare run: its group has six without it"}  # see the end of PLAN.md


def any_slash(path: str) -> str:
    """A pattern for this path below the home folder, written with any kind of slash."""
    below_home = path.replace("\\", "/").split("/Users/", 1)[-1].split("/", 1)[-1]
    return HOME + rf"{SLASH}+" + rf"{SLASH}+".join(map(re.escape, below_home.strip("/").split("/")))


class Cleaner:
    """Takes names and paths out of everything that is kept."""

    def __init__(self, folder: str, python: str, user: str) -> None:
        self.rules = [
            (re.compile(any_slash(folder) + r"(?![\w-])", re.IGNORECASE), "<folder>"),
            (re.compile(any_slash(python), re.IGNORECASE), "<python>"),
            (re.compile(r"(?:\.\.[\\/])+" + r"[\\/]".join(map(re.escape, Path(python).parts[-4:]))), "<python>"),
            (
                re.compile(HOME + rf"{SLASH}+AppData(?:{SLASH}+[\w.\-]+)*{SLASH}+tasks{SLASH}+\w+\.output"),
                "<slow output>",
            ),
            (re.compile(HOME + REST, re.IGNORECASE), "<elsewhere>"),
            (re.compile(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", re.IGNORECASE), "<user>"),
        ]

    def __call__(self, value):
        if isinstance(value, str):
            for pattern, word in self.rules:
                value = pattern.sub(word, value)
            return value
        if isinstance(value, list):
            return [self(item) for item in value]
        if isinstance(value, dict):
            return {key: self(item) for key, item in value.items()}
        return value


def words(content) -> str:
    """The text of a tool result."""
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", f"[{part.get('type')}]") for part in content or [])


def read_record(path: Path) -> dict:
    """The task, the steps, the model and the times of one agent."""
    task, steps, facts, times = None, [], {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("type") == "api-request":
            facts["effort"] = entry.get("params", {}).get("output_config", {}).get("effort", facts.get("effort"))
        if entry.get("type") not in ("user", "assistant") or entry.get("isMeta"):
            continue
        times.append(entry["timestamp"])
        message = entry["message"]
        content = message["content"]
        for part in [{"type": "text", "text": content}] if isinstance(content, str) else content:
            if part["type"] == "text" and entry["type"] == "user":
                text = REMINDER.sub("", part["text"]).strip()
                if task is None and FRAME.match(text):
                    task = re.sub(r"(?m)^  ", "", FRAME.sub("", text)).strip()
                elif text:
                    steps.append({"told": text})
            elif part["type"] == "text" and part["text"].strip():
                steps.append({"says": part["text"]})
            elif part["type"] == "tool_use":
                steps.append({"tool": part["name"], "input": part["input"]})
            elif part["type"] == "tool_result":
                steps.append({"result": REMINDER.sub("", words(part.get("content")))})
        if entry["type"] == "assistant":
            facts["model_id"] = message["model"]
            facts["claude_code"] = entry["version"]
    return {"task": task, "steps": steps, "start": times[0], "end": times[-1], **facts}


def outside(steps: list[dict]) -> list[str]:
    """What an agent did outside its folder or on the internet. Looks at steps that are clean already."""
    found = []
    for step in steps:
        if step.get("tool", "SubagentHandback") in ("SubagentHandback", "StructuredOutput"):
            continue
        if step["tool"] not in OWN_TOOLS:
            found.append(f"used the tool {step['tool']}")
        for name, text in step["input"].items():
            if name in ("command", "file_path", "path", "pattern"):
                found += [
                    f"{why}: {match[0]}"
                    for why, match in (("internet", ONLINE.search(text)), ("away", AWAY.search(text)))
                    if match
                ]
    return sorted(set(found))


def agents(records: list[Path]) -> dict[str, Path]:
    """The record of the agent that finished in each folder."""
    found = {}
    for place in records:
        entries = [json.loads(line) for line in (place / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
        finished = {entry["agentId"] for entry in entries if entry["type"] == "result"}
        for entry in entries:
            if entry["type"] == "started" and entry["agentId"] in finished:
                found[entry["label"]] = place / f"agent-{entry['agentId']}.jsonl"
    return found


def main() -> None:
    planned = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work = Path(sys.argv[2])
    records = agents([Path(name) for name in sys.argv[3:]])
    numbers, runs, kept = Counter(), [], {}
    (HERE / "programs").mkdir(exist_ok=True)
    (HERE / "records").mkdir(exist_ok=True)
    for plan in planned:
        group = (plan["model"], plan["task"], plan["arm"])
        numbers[group] += 1
        name = "-".join([plan["model"], plan["task"], *(["sentence"] if plan["arm"] != "plain" else [])])
        name += f"-{numbers[group]:02}"
        if plan["folder"] not in records:
            continue
        python = re.search(r"scikit-learn: (.+)", plan["prompt"])[1]
        clean = Cleaner(str(work.resolve() / plan["folder"]), python, Path.home().name)
        record = clean(read_record(records[plan["folder"]]))
        if record["task"] != clean(plan["prompt"]):
            raise SystemExit(f"{name}: the record shows another task than the plan")
        program, result = (work / plan["folder"] / file for file in ("analysis.py", "result.json"))
        why = [SPARE[name]] if name in SPARE else [] if name in FINE else outside(record["steps"])
        why += [f"no {file.name}" for file in (program, result) if not file.exists()]
        run = {"run": name, "model": plan["model"], "table": plan["task"], "arm": plan["arm"], "why_not": why}
        run |= {key: record[key] for key in ("model_id", "effort", "claude_code", "start", "end")}
        if program.exists():
            text = clean(program.read_text(encoding="utf-8")).replace("<folder>", ".")  # so that it still runs
            (HERE / "programs" / f"{name}.py").write_text(text, encoding="utf-8", newline="\n")
        if result.exists():
            run["result"] = json.loads(result.read_text(encoding="utf-8"))
        runs.append(run)
        kept.setdefault(plan["model"], []).append({"run": name, "task": record["task"], "steps": record["steps"]})
    lines = "".join(json.dumps(run) + "\n" for run in sorted(runs, key=lambda run: run["run"]))
    (HERE / "runs.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    for model, some in kept.items():
        lines = "".join(json.dumps(one, ensure_ascii=False) + "\n" for one in sorted(some, key=lambda one: one["run"]))
        (HERE / "records" / f"{model}.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    print(f"{len(runs)} of {len(planned)} runs, {sum(not run['why_not'] for run in runs)} without a problem")
    for run in runs:
        if run["why_not"]:
            print(" ", run["run"], run["why_not"])


if __name__ == "__main__":
    main()
