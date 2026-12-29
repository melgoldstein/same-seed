"""same-seed demo             a page in the browser: ninety AI agents and their favourite numbers
same-seed check FOLDER...  your own runs: how many repetitions are they worth?"""

import argparse
import glob
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path


def find_folders(patterns: list[str], script: str) -> dict[str, Path]:
    """The Windows shells hand over runs/* as it is, so we look for the folders ourselves."""
    folders: dict[Path, str] = {}  # the same folder in two spellings counts once
    for pattern in patterns:
        names = [pattern] if Path(pattern).is_dir() else sorted(glob.glob(pattern)) or [pattern]
        for folder in map(Path, names):
            if (folder / script).is_file():
                folders.setdefault(folder.resolve(), folder.as_posix())
            else:
                print(f"Skipped: {folder.as_posix()} has no {script}", file=sys.stderr)
    if len(folders) < 3:
        raise SystemExit(f"Found {len(folders)} folders with the file {script}. At least 3 are needed.")
    return {name: folder for folder, name in folders.items()}


def is_python(program: str) -> bool:
    try:
        done = subprocess.run([program, "-c", "print(6 * 7)"], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.stdout.strip() == b"42"


def at_least(least: int) -> Callable[[str], int]:
    def number(text: str) -> int:
        if not text.isdigit() or int(text) < least:
            raise argparse.ArgumentTypeError(f"it must be {least} or more")
        return int(text)

    return number


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # a file on Windows does not take every letter of an error message
        stream.reconfigure(errors="backslashreplace")
    try:
        return command()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


def command() -> int:
    parser = argparse.ArgumentParser(
        prog="same-seed", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="open the page")
    demo.add_argument("--port", type=int, default=21742)
    demo.add_argument("--no-browser", action="store_true", help="only print the address")
    check = commands.add_parser("check", help="measure your own runs")
    check.add_argument("folder", nargs="+", help="one folder for each run, for example runs/*")
    check.add_argument("--script", default="analysis.py", help="the Python file in each folder")
    check.add_argument("--result", default="result.json", help="the JSON file that the script writes")
    check.add_argument("--number", required=True, help='a field of it, "accuracy", or a difference, "new - old"')
    check.add_argument("--worlds", type=at_least(20), default=200, help="how many other worlds, 200 if not given")
    check.add_argument("--workers", type=at_least(1), default=2, help="how many scripts run at the same moment")
    check.add_argument("--python", default=sys.executable, help="the Python that has the libraries of the scripts")
    check.add_argument(
        "--limit", type=at_least(1), default=120, help="seconds for one run of one script, with its imports"
    )
    check.add_argument(
        "--early",
        action="store_true",
        help="stop a script when its result file is there and it draws again. "
        "Faster, but only right for scripts that never write their result a second time",
    )
    asked = parser.parse_args()

    if asked.command == "demo":
        from .demo import serve

        return serve(asked.port, not asked.no_browser)

    from .check import gather, report, show_progress

    if not is_python(asked.python):
        parser.error(f"there is no Python at {asked.python}")
    folders = find_folders(asked.folder, asked.script)
    group = gather(
        folders,
        asked.worlds,
        asked.script,
        asked.result,
        asked.number,
        workers=asked.workers,
        python=asked.python,
        limit=asked.limit,
        early=asked.early,
        tell=show_progress(len(folders)),
    )
    print(report(group, asked.number))
    return 0 if len(group.names) >= 3 else 1


if __name__ == "__main__":
    sys.exit(main())
