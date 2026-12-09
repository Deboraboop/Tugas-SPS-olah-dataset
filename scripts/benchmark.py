import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from enose_sps.dsp import moving_average, estimate_tau


def main():
    x = np.sin(np.linspace(0, 20*np.pi, 100000))
    start = time.perf_counter()
    for _ in range(20):
        moving_average(x, 31)
    elapsed = time.perf_counter()-start
    step = np.linspace(0, 1, 100)
    print(f"python_moving_average_100k_x20={elapsed:.6f}s")
    print(f"python_tau={estimate_tau(step, 100):.6f}s")


if __name__ == "__main__":
    main()
