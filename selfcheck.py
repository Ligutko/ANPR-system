"""Self-check: PASS / FAIL per part, written to report.txt. Exit code 1 if anything failed.

  python selfcheck.py            check everything, including the real camera from config.toml
  python selfcheck.py --no-camera   skip the camera (PC without a webcam)
"""
import json
import platform
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
results: list[tuple[str, bool, str]] = []


def check(name):
    def wrap(fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception as e:  # noqa: BLE001
            results.append((name, False, f"{type(e).__name__}: {e}"))
            if "--debug" in sys.argv:
                traceback.print_exc()
        return fn
    return wrap


@check("python 3.11")
def _():
    v = sys.version_info
    assert (v.major, v.minor) == (3, 11), f"running {platform.python_version()}"
    return platform.python_version()


@check("system")
def _():
    info = f"{platform.system()} {platform.machine()}"
    mem = Path("/proc/meminfo")
    if mem.exists():
        kv = {l.split(":")[0]: int(l.split()[1]) for l in mem.read_text().splitlines() if l.split()[1].isdigit()}
        info += f", RAM total {kv['MemTotal'] // 1024} MB, available {kv['MemAvailable'] // 1024} MB"
        info += f", swap/zram {kv.get('SwapTotal', 0) // 1024} MB"
    temp = Path("/sys/class/thermal/thermal_zone0/temp")
    if temp.exists():
        info += f", CPU {int(temp.read_text()) / 1000:.0f} C"
    return info


@check("libraries")
def _():
    import cv2
    import fast_alpr  # noqa: F401
    import numpy
    import onnxruntime
    return f"opencv {cv2.__version__}, onnxruntime {onnxruntime.__version__}, numpy {numpy.__version__}"


@check("config + allowed list")
def _():
    from anpr import config
    from anpr.store import Store
    cfg = config.load()
    n = Store(cfg["data"]["db"]).import_csv(cfg["data"]["allowed_csv"])
    assert n > 0, "allowed list is empty"
    return f"{n} plates"


PIPE = {}


@check("models load")
def _():
    from anpr import config
    from anpr.main import Pipeline
    t0 = time.perf_counter()
    PIPE["p"] = Pipeline(config.load())
    return f"{time.perf_counter() - t0:.1f} s"


@check("recognition on 5 sample photos")
def _():
    import cv2
    pipe = PIPE["p"]
    folder = ROOT / "samples" / "selfcheck"
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    ok, times = 0, []
    pipe.check_frames([cv2.imread(str(folder / next(iter(truth))))])  # warm-up
    for name, (plate,) in truth.items():
        r = pipe.check_frames([cv2.imread(str(folder / name))])
        times.append(r["ms"])
        ok += r["plate"] == plate or r["matched"] == plate
    avg = sum(times) / len(times)
    assert ok >= 4, f"only {ok}/5 read correctly"
    assert avg <= 3000, f"too slow: {avg:.0f} ms per frame"
    return f"{ok}/5 correct, {avg:.0f} ms per frame (max {max(times)} ms)"


@check("camera")
def _():
    if "--no-camera" in sys.argv:
        return "skipped (--no-camera)"
    import cv2
    from anpr import config
    from anpr.camera import open_camera
    cfg = config.load()["camera"]
    cam = open_camera(cfg)
    t0 = time.perf_counter()
    frames = cam.grab(cfg["frames"])
    ms = (time.perf_counter() - t0) * 1000
    h, w = frames[0].shape[:2]
    cv2.imwrite(str(ROOT / "selfcheck_frame.jpg"), frames[0])
    cam.release()
    return f"{len(frames)} frames {w}x{h} in {ms:.0f} ms, saved selfcheck_frame.jpg"


@check("gpio")
def _():
    if not Path("/dev/gpiochip0").exists():
        return "no /dev/gpiochip0 (PC) - console signal only"
    import gpiod
    chips = sorted(str(p) for p in Path("/dev").glob("gpiochip*"))
    info = [f"{c}: {gpiod.Chip(c).get_info().num_lines} lines" for c in chips]
    return "; ".join(info)


def main() -> int:
    lines = [f"ANPR self-check {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    for name, ok, detail in results:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    failed = [r for r in results if not r[1]]
    lines.append(f"RESULT: {'ALL PASS' if not failed else f'{len(failed)} FAILED'}")
    text = "\n".join(lines)
    print(text)
    (ROOT / "report.txt").write_text(text + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
