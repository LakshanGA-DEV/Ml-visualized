"""Run every lesson script and save what it really prints.

    python scripts/run_lessons.py            run all scripts and rewrite src/content/outputs.json
    python scripts/run_lessons.py M057 M061  run only these
    python scripts/run_lessons.py --check    run all and fail if any output differs from the saved one

The lines after "# --- checks" in a script assert the numbers quoted in the lesson text.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "src/content/python"
SAVED = ROOT / "src/content/outputs.json"


def run(path):
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "OMP_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, encoding="utf-8", env=env)
    return path.stem, r.returncode, "\n".join(line.rstrip() for line in r.stdout.rstrip().splitlines()), r.stderr


def main():
    args = sys.argv[1:]
    check = "--check" in args
    only = {a for a in args if a != "--check"}
    files = [p for p in sorted(SCRIPTS.glob("M*.py")) if not only or p.stem in only]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(run, files))
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    bad = 0
    for code, status, out, err in results:
        if status:
            bad += 1
            print(f"{code} FAILED\n{err}")
        elif check and saved.get(code) != out:
            bad += 1
            print(f"{code} prints something else than the saved output")
        else:
            saved[code] = out
    if not check and not bad:
        SAVED.write_text(json.dumps(dict(sorted(saved.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(files) - bad} of {len(files)} scripts fine")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
