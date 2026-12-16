"""One command: python run_all.py

Downloads and checks the data, then rebuilds every table in results/ and writes
results/summary.md. CPU only; about 5 minutes on a laptop or a Colab CPU runtime.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
STEPS = ["get_data.py", "repro_tables.py", "h1_bootstrap.py", "h2_reliablebench.py", "h3_bands.py",
         "llamaguard_compare.py"]


def main():
    sys.path.insert(0, str(SRC))
    log = []
    for step in STEPS:
        t = time.time()
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / step)], cwd=SRC, check=True)
        log.append((step, round(time.time() - t, 1)))
    from common import check_behavior_recovery  # noqa: E402
    rec = check_behavior_recovery()
    (ROOT / "results" / "behavior_recovery.json").write_text(json.dumps(rec, indent=2))
    subprocess.run([sys.executable, str(SRC / "summary.py")], cwd=SRC, check=True)
    print("\nDone.", ", ".join(f"{s} {t}s" for s, t in log))
    print("Behavior-ID recovery:", rec)


if __name__ == "__main__":
    main()
