import sys
import subprocess
from pathlib import Path

from PySide6.QtCore import QObject, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from enose_sps.dsp import estimate_tau


class Backend(QObject):
    @Slot(str, float, str, result=float)
    def estimateTau(self, text, fs, engine):
        values = [float(v.strip()) for v in text.split(",") if v.strip()] 
        if engine == "Rust":
            binary = ROOT / "rust" / "enose-dsp" / "target" / "x86_64-pc-windows-gnu" / "debug" / "enose-dsp.exe"
            if binary.exists():
                completed = subprocess.run([str(binary), "tau", str(fs), *[str(v) for v in values]], capture_output=True, text=True, check=True)
                return float(completed.stdout.strip())
            cargo = subprocess.run(["cargo", "run", "--quiet", "--target", "x86_64-pc-windows-gnu", "--manifest-path", str(ROOT / "rust" / "enose-dsp" / "Cargo.toml"), "--", "tau", str(fs), *[str(v) for v in values]], capture_output=True, text=True, check=True)
            return float(cargo.stdout.strip())
        return estimate_tau(values, fs)


def main():
    app = QGuiApplication(sys.argv)
    engine = QQmlApplicationEngine()
    backend = Backend()
    engine.rootContext().setContextProperty("backend", backend)
    engine.load(str(ROOT / "qml" / "Main.qml"))
    if not engine.rootObjects():
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
