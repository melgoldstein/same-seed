"""Do the tests notice when a safeguard is gone? Takes out one safeguard at a time and runs the test that must fail.

python tests/without_safeguards.py          some minutes, prints one line for each safeguard
python tests/without_safeguards.py WORD     only the safeguards with this word in their name
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
TESTS = [f"tests/test_{part}.py" for part in ("tap", "crew", "check", "count", "demo", "command")]
SAFEGUARDS = [  # what it does, file, the code, the code without it, the test
    ("a seed is changed only once", "tap", "elif not isinstance(seed, ready):", "else:", "changed_only_once"),
    ("RandomState().seed(42) counts", "tap", "if original is npr.RandomState:", "if False:", "a_swap and later"),
    ("42.0 is 42", "tap", "if isinstance(value, float) and value.is_integer():", "if False:", "a_swap and whole"),
    ("n_jobs=2 stays in the process", "tap", 'os.environ["JOBLIB_MULTIPROCESSING"] = "0"', "pass", "two_processes"),
    (
        "a run without a seed can be repeated",
        "tap",
        "random._urandom = os.urandom = tap.urandom",
        "pass",
        "without_a_fixed",
    ),
    ("new files are removed", "tap", "in sorted(now.keys() - before.keys(), reverse=True):", "in ():", "as_it_was"),
    ("changed files come back", "tap", "shutil.copy2(old, path)", "pass", "folder_as_it_was"),
    ("an old result is never taken", "tap", "out.unlink(missing_ok=True)", "pass", "old_result_file"),
    ("half a result is no result", "tap", "read_json(self.result)", 'self.result.read_text("utf-8")', "half_written"),
    (
        "your own folder is never changed",
        "tap",
        "if self.original and (writes or event in CHANGES):",
        "if False:",
        "never_change",
    ),
    ("other programs are named", "tap", "if event in STARTS and", "if False and", "starts_another_python"),
    ("torch is named", "tap", '    "torch",', '    "tortch",', "generators_of_its_own"),
    ("helper files start fresh", "tap", "del sys.modules[name]", "pass", "helpers_in_the_folder"),
    ("a helper folder starts fresh", "tap", ', *(facts.get("__path__") or ())', ",", "helpers_in_the_folder"),
    (
        "children of a seed are changed once",
        "tap",
        "change, tap.change = tap.change, None",
        "change = tap.change",
        "every_way",
    ),
    ("log files are closed", "tap", "logger.removeHandler(handler)", "continue", "log_file"),
    (
        "pictures open no window",
        "tap",
        'os.environ["MPLBACKEND"] = "Agg"',
        'os.environ["MPLBACKEND"] = ""',
        "no_window",
    ),
    ("the environment starts fresh", "tap", "os.environ.clear()", "pass", "sets_for_the_whole"),
    ("hash('a') can be repeated", "crew", '"PYTHONHASHSEED": str(zlib', '"UNUSED": str(zlib', "from_hash"),
    ("numpy is not needed", "tap", "contextlib.suppress(ImportError)", "contextlib.nullcontext()", "without_numpy"),
    ("absolute paths lead into the copy", "crew", "if new != text:", "if False:", "absolute_path"),
    ("paths to other folders stay", "crew", 'rb"(?![\\w.-])"', 'b""', "absolute_path"),
    ("the tap knows the original folder", "crew", ', "original": str(folder)', "", "original_folder_is_safe"),
    ("a locked copy is given up", "crew", 'if "again" in answer and not', "if False and not", "stays_open"),
    ("Ctrl+C is the end", "crew", "in answer and not stop.is_set():", "in answer:", "ctrl_c"),
    ("a process that dies gets a second try", "crew", ', "again": True}', "}", "second_try"),
    (
        "an early stop needs a proof",
        "crew",
        'bool(answers) and answers[0]["may_stop"]',
        "bool(answers)",
        "stopped_early",
    ),
    ("runs without luck are left out", "check", "moving = group.table[~still]", "moving = group.table", "without_luck"),
    (
        "the notes of the tap are shown",
        "check",
        'notes = {note for answer in answers for note in answer["careful"]}',
        "notes = set()",
        "stand_in_the_report",
    ),
    (
        "own seeds are drawn many times",
        "check",
        "own_worlds(group.table, 1000,",
        "own_worlds(group.table, 1,",
        "many_draws",
    ),
    ("NaN is an error", "check", "if not math.isfinite(total):", "if False:", "not_a_number"),
    ("many seeds are not mixed up", "check", "Counter((seeds, bool(", "Counter((seeds[:4], bool(", "not_mixed_up"),
    ("a run without a seed may change", "check", "is not None and seeds[-1] and", "is not None and", "need_not_give"),
    ("few runs are called rough", "check", "if len(moving) < 10:", "if False:", "report_warns"),
    ("no less than nothing is shared", "count", "max(self.shared, 0), 1))", "self.shared, 1))", "between_nothing"),
    ("the range counts the worlds", "count", "1.96 * self.worlds_error", "0", "range_holds"),
    ("every run draws its own world", "count", "size=(n, crowds))", "size=(1, crowds)).repeat(n, axis=0)", "its_own"),
    ("strange letters end no report", "__main__", 'errors="backslashreplace"', "", "strange_letters"),
    ("one agent, one world at a time", "demo", "with self.locks[run]:", "if True:", "for_each_other"),
    (
        "only this computer may ask",
        "demo",
        'Server(("127.0.0.1", number)',
        'Server(("0.0.0.0", number)',
        "only_to_this",
    ),
    ("a note cannot end the script of the page", "demo", '.replace("</", "<\\\\/")', "", "the_page_holds"),
]


def main() -> int:
    unnoticed = 0
    chosen = [one for one in SAFEGUARDS if not sys.argv[1:] or sys.argv[1] in one[0]]
    for what, file, code, without, test in chosen:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as place:
            for folder in ("src", "tests", "study", "examples"):
                skip = shutil.ignore_patterns("records", "__pycache__")
                shutil.copytree(ROOT / folder, Path(place) / folder, ignore=skip)
            path = Path(place) / "src" / "same_seed" / f"{file}.py"
            text = path.read_text(encoding="utf-8")
            if text.count(code) != 1:
                raise SystemExit(f"{file}.py has {text.count(code)} times: {code}")
            path.write_text(text.replace(code, without), encoding="utf-8")
            command = [sys.executable, "-m", "pytest", "-x", "-q", *TESTS, "-k", test]
            done = subprocess.run(command, cwd=place, capture_output=True, text=True, check=False)
        noticed = done.returncode == 1  # 0: all passed, 5: no such test
        unnoticed += not noticed
        print("noticed    " if noticed else "UNNOTICED  ", what, flush=True)
    print(f"{len(chosen) - unnoticed} of {len(chosen)} safeguards are protected by a test")
    return min(unnoticed, 1)


if __name__ == "__main__":
    sys.exit(main())
