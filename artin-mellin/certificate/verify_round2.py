"""Run the second-round checks in fresh Python processes. No network or intermediate files."""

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
    for file in ("signed_zeros.py", "quaternion_sum.py", "audit_again.py"):
        print(f"\n== {file} ==", flush=True)
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name(file))], check=True)
    print("\nAll second-round checks passed.")
