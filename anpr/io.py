"""Triggers (when to take a picture) and signals (how to show the result).

GPIO uses the libgpiod v2 Python bindings (`gpiod`), imported only when GPIO mode is chosen,
so the PC and a board without LEDs work in console mode.
"""
import queue
import re
import time
from pathlib import Path

COLORS = {"allowed": "\033[42;30m", "denied": "\033[41;37m", "unreadable": "\033[43;30m"}
WORDS = {"allowed": "СВІЙ — ПРОПУСКАТИ", "denied": "ЧУЖИЙ — НЕ ПРОПУСКАТИ", "unreadable": "НЕ ЧИТАЄТЬСЯ — ПЕРЕВІР ОЧИМА"}
RESET = "\033[0m"


# ---------- triggers ----------
class EnterTrigger:
    def wait(self) -> bool:
        try:
            cmd = input("\n[Enter] = знімок, q = вихід > ").strip().lower()
        except EOFError:
            return False
        return cmd != "q"


class IntervalTrigger:
    def __init__(self, seconds: float):
        self.seconds = seconds

    def wait(self) -> bool:
        time.sleep(self.seconds)
        return True


class GpioTrigger:
    """Waits for a button press (falling edge, pull-up) on one GPIO line."""

    def __init__(self, chip: str, line: int):
        import gpiod
        from gpiod.line import Bias, Edge

        self.req = gpiod.request_lines(
            chip, consumer="anpr-button",
            config={line: gpiod.LineSettings(edge_detection=Edge.FALLING, bias=Bias.PULL_UP,
                                             debounce_period=__import__("datetime").timedelta(milliseconds=50))},
        )

    def wait(self) -> bool:
        self.req.wait_edge_events()
        self.req.read_edge_events()
        return True


class WebTrigger:
    """Waits for the 'take a picture' button on the status page (anpr/web.py)."""

    def __init__(self, state, auto_s: float = 0.0):
        self.state = state
        self.auto_s = auto_s  # > 0: also take a picture by itself every auto_s seconds

    def wait(self) -> bool:
        deadline = time.monotonic() + self.auto_s if self.auto_s > 0 else None
        while True:  # short timeouts so Ctrl+C and SIGTERM are handled
            try:
                self.state.requests.get(timeout=0.5)
                return True
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    return True


def make_trigger(cfg: dict, web=None):
    mode = cfg["mode"]
    if mode == "enter":
        return EnterTrigger()
    if mode == "interval":
        return IntervalTrigger(cfg["interval_s"])
    if mode == "web":
        if web is None:
            raise ValueError('trigger mode "web" needs [web] enabled = true')
        return WebTrigger(web, float(cfg.get("auto_s", 0)))
    if mode == "gpio":
        return GpioTrigger(cfg["gpio_chip"], cfg["gpio_line"])
    raise ValueError(f"unknown trigger mode {mode}")


# ---------- signals ----------
class ConsoleSignal:
    def show(self, status: str, plate: str, note: str = "") -> None:
        line = f"  {WORDS[status]}   {plate or '—'}   {note}  "
        print(f"{COLORS[status]}{line}{RESET}", flush=True)

    def close(self) -> None:
        pass


class GpioSignal(ConsoleSignal):
    """Console output plus one LED per status; the LED stays on for hold_s seconds."""

    def __init__(self, cfg: dict):
        import gpiod
        from gpiod.line import Direction, Value

        self.Value = Value
        self.lines = {"allowed": cfg["green_line"], "denied": cfg["red_line"], "unreadable": cfg["yellow_line"]}
        self.hold = cfg["hold_s"]
        self.req = gpiod.request_lines(
            cfg["gpio_chip"], consumer="anpr-leds",
            config={tuple(set(self.lines.values())): gpiod.LineSettings(direction=Direction.OUTPUT,
                                                                       output_value=Value.INACTIVE)},
        )

    def show(self, status: str, plate: str, note: str = "") -> None:
        super().show(status, plate, note)
        line = self.lines[status]
        self.req.set_value(line, self.Value.ACTIVE)
        time.sleep(self.hold)
        self.req.set_value(line, self.Value.INACTIVE)

    def close(self) -> None:
        self.req.release()


class LedSignal(ConsoleSignal):
    """Console output plus the board's own LED through sysfs (/sys/class/leds/<name>).

    allowed = steady on for hold_s, denied = fast blinking for deny_s (default hold_s), unreadable = three slow blinks.
    The LED's previous trigger (the stock "heartbeat") is put back on close().
    """

    def __init__(self, cfg: dict):
        self.dir = Path(cfg["led_path"])
        self.hold = cfg["hold_s"]
        self.quiet_unreadable = cfg.get("quiet_unreadable", False)  # no light and no console line for "no plate"
        self.deny_hold = cfg.get("deny_s", self.hold)  # the "denied" blinking may last longer than the steady "allowed"
        current = (self.dir / "trigger").read_text()
        m = re.search(r"\[(\S+)\]", current)
        self.restore = m.group(1) if m else "none"
        self._write("trigger", "none")
        self._write("brightness", "0")

    def _write(self, name: str, value: str) -> None:
        (self.dir / name).write_text(value)

    def _steps(self, status: str) -> list[tuple[int, float]]:
        if status == "allowed":
            return [(1, self.hold)]
        if status == "denied":
            return [(1, 0.15), (0, 0.15)] * max(1, int(self.deny_hold / 0.3))
        return [(1, 0.5), (0, 0.5)] * 3

    def show(self, status: str, plate: str, note: str = "") -> None:
        if status == "unreadable" and self.quiet_unreadable:
            return
        super().show(status, plate, note)
        try:
            for on, seconds in self._steps(status):
                self._write("brightness", str(on))
                time.sleep(seconds)
        finally:
            self._write("brightness", "0")

    def close(self) -> None:
        self._write("trigger", self.restore)


def make_signal(cfg: dict):
    mode = cfg["mode"]
    if mode == "gpio":
        return GpioSignal(cfg)
    if mode == "led":
        return LedSignal(cfg)
    return ConsoleSignal()
