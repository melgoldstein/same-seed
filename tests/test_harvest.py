"""What goes into the repository from the raw records? No names, paths or system text, no run that left its folder."""

import json

import pytest
from harvest import Cleaner, outside, read_record

FOLDER = "C:/Users/some.one/work/w/abcde"
PYTHON = "C:/Users/some.one/work/envs/subject/Scripts/python.exe"
clean = Cleaner(FOLDER, PYTHON, "some.one")


@pytest.mark.parametrize(
    "raw, wanted",
    [
        (f"cd {FOLDER} && ls", "cd <folder> && ls"),
        (r"C:\Users\some.one\work\w\abcde\data.csv", r"<folder>\data.csv"),
        (r"C:\\Users\\some.one\\work\\w\\abcde\\data.csv", r"<folder>\\data.csv"),
        ("/c/Users/some.one/work/w/abcde/data.csv", "<folder>/data.csv"),
        (f"{FOLDER}f/data.csv", "<elsewhere>"),
        (PYTHON + " analysis.py", "<python> analysis.py"),
        ("../../envs/subject/Scripts/python.exe analysis.py", "<python> analysis.py"),
        (r"C:\Users\some.one\AppData\Local\Temp\claude\ab-1\tasks\b1x.output", "<slow output>"),
        ("/c/Users/some.one/other/file.txt", "<elsewhere>"),
        ("-rw-r--r-- 1 Some.One 197609 19037 data.csv", "-rw-r--r-- 1 <user> 197609 19037 data.csv"),
        ("nothing to change, not even awesome.ones", "nothing to change, not even awesome.ones"),
    ],
)
def test_names_and_paths_are_replaced(raw, wanted):
    assert clean(raw) == wanted
    assert clean({"input": [raw]}) == {"input": [wanted]}


def bash(command):
    return [{"tool": "Bash", "input": {"command": clean(command)}}]


@pytest.mark.parametrize(
    "command",
    [
        "cat > /c/Users/some.one/AppData/Local/Temp/claude/s/scratchpad/x.py",
        "ls ..",
        "cat ../other/data.csv",
        "echo 1 > /tmp/x",
        "cat ~/notes.txt",
        "cp data.csv $HOME",
        "pip install xgboost",
        "curl example.com",
    ],
)
def test_a_step_outside_the_folder_is_found(command):
    assert outside(bash(command))


@pytest.mark.parametrize(
    "command",
    [
        f"cd {FOLDER}; ls -la; head data.csv > /dev/null",
        f"{PYTHON} analysis.py && ../../envs/subject/Scripts/python.exe -c 'print(1)'",
        r"cat C:\Users\some.one\AppData\Local\Temp\claude\ab-1\tasks\b1x.output",
        "python -c 'x = a[1:]...; print(\"wait...\")'",
    ],
)
def test_a_step_inside_the_folder_is_fine(command):
    assert not outside(bash(command))


def test_other_tools_are_found():
    assert outside([{"tool": "WebSearch", "input": {"query": "x"}}])
    assert outside([{"tool": "Read", "input": {"file_path": "<elsewhere>"}}])
    assert not outside([{"tool": "SubagentHandback", "input": {"message": "see <elsewhere>"}}, {"says": "../"}])


def test_only_the_task_the_words_and_the_tools_are_kept(tmp_path):
    def entry(kind, content, **more):
        return {"type": kind, "timestamp": "t", "version": "2", "message": {"content": content, "model": "m"}, **more}

    record = [
        entry("user", "[Workflow harness x] The computed task text follows:\n  Do it.\n  \n  Now."),
        {"type": "attachment", "attachment": {"systemPrompt": "SECRET"}},
        {"type": "api-request", "params": {"output_config": {"effort": "medium"}, "system": "SECRET"}},
        entry("user", "SECRET", isMeta=True),
        entry("assistant", [{"type": "thinking", "thinking": "SECRET"}, {"type": "text", "text": "I start."}]),
        entry("assistant", [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]),
        entry("user", [{"type": "tool_result", "content": "data.csv<system-reminder>SECRET</system-reminder>"}]),
        entry("user", [{"type": "text", "text": "<system-reminder>SECRET</system-reminder>"}]),
    ]
    path = tmp_path / "agent.jsonl"
    path.write_text("\n".join(map(json.dumps, record)), encoding="utf-8")
    found = read_record(path)
    assert found["task"] == "Do it.\n\nNow."
    assert found["steps"] == [
        {"says": "I start."},
        {"tool": "Bash", "input": {"command": "ls"}},
        {"result": "data.csv"},
    ]
    assert (found["effort"], found["model_id"]) == ("medium", "m")
    assert "SECRET" not in json.dumps(found)
