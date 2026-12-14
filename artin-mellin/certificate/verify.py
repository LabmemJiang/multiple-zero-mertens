"""Run all checks in fresh Python processes. No network or intermediate files."""

from pathlib import Path
import subprocess
import sys
import flint


if __name__ == "__main__":
    print(
        "Python",
        sys.version.split()[0],
        "python-flint",
        flint.__version__,
        "FLINT",
        flint.__FLINT_VERSION__,
        flush=True,
    )
    for file in ("rotated.py", "unrotated.py", "s4.py", "polar.py", "joint.py"):
        print(f"\n== {file} ==", flush=True)
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name(file))], check=True)
    print("\nAll checks passed.")
