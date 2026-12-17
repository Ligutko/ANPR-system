"""Status page, web trigger, board-LED signal and the local config overlay. No models needed."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from anpr import config
from anpr.io import LedSignal, WebTrigger, make_signal, make_trigger
from anpr.web import WebState, start_server


@pytest.fixture()
def server():
    state = WebState()
    srv = start_server(state, "127.0.0.1", 0)
    yield state, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read()


def _post(url):
    req = urllib.request.Request(url, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_page_and_empty_state(server):
    state, base = server
    code, body = _get(base + "/")
    assert code == 200 and "Зробити знімок".encode() in body
    s = json.loads(_get(base + "/state.json")[1])
    assert s == {"busy": False, "result": None, "has_image": False}


def test_unknown_path_is_404_and_no_picture_is_404(server):
    _, base = server
    for path in ("/nope", "/last.jpg"):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + path)
        assert e.value.code == 404


def test_publish_is_visible_with_picture(server):
    state, base = server
    state.publish({"status": "allowed", "plate": "AI5255EI", "matched": "AI5255EI", "note": "x",
                   "confidence": 0.9, "votes": 3, "frames": 3, "ms": 500}, b"\xff\xd8jpeg")
    s = json.loads(_get(base + "/state.json")[1])
    assert s["result"]["status"] == "allowed" and s["result"]["seq"] == 1 and s["has_image"]
    assert _get(base + "/last.jpg")[1] == b"\xff\xd8jpeg"


def test_shot_button_wakes_trigger_once(server):
    state, base = server
    assert _post(base + "/shot") == {"ok": True}
    assert _post(base + "/shot") == {"ok": False}  # one request waits already
    assert make_trigger({"mode": "web"}, state).wait() is True
    state.set_busy(True)
    assert _post(base + "/shot") == {"ok": False}  # busy: refused
    state.set_busy(False)
    assert _post(base + "/shot") == {"ok": True}


def test_web_trigger_needs_web():
    with pytest.raises(ValueError):
        make_trigger({"mode": "web"})


def test_web_trigger_blocks_until_click():
    state = WebState()
    got = []
    t = threading.Thread(target=lambda: got.append(WebTrigger(state).wait()), daemon=True)
    t.start()
    t.join(0.8)
    assert t.is_alive() and not got  # nothing clicked: still waiting
    state.request_shot()
    t.join(2)
    assert got == [True]


@pytest.fixture()
def led(tmp_path):
    (tmp_path / "trigger").write_text("none rfkill-any [heartbeat] timer\n")
    (tmp_path / "brightness").write_text("1")
    return tmp_path


def _led_signal(path, hold=0.6):
    return make_signal({"mode": "led", "led_path": str(path), "hold_s": hold})


def test_led_takes_over_and_gives_back_the_stock_trigger(led):
    sig = _led_signal(led)
    assert isinstance(sig, LedSignal)
    assert (led / "trigger").read_text() == "none" and (led / "brightness").read_text() == "0"
    sig.close()
    assert (led / "trigger").read_text() == "heartbeat"


def test_led_patterns(led):
    sig = _led_signal(led, hold=0.6)
    assert sig._steps("allowed") == [(1, 0.6)]
    denied = sig._steps("denied")
    assert len(denied) == 4 and denied[0] == (1, 0.15) and denied[1] == (0, 0.15)  # fast blinks
    assert sum(on for on, _ in sig._steps("unreadable")) == 3                       # three slow blinks
    sig.show("allowed", "AI5255EI")
    assert (led / "brightness").read_text() == "0"  # always off after the pattern


def test_led_missing_path_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        _led_signal(tmp_path / "no_such_led")


def test_local_config_overrides_single_keys(tmp_path):
    base = tmp_path / "config.toml"
    base.write_text('[camera]\nsource = "0"\nwidth = 1280\n[data]\nallowed_csv = "a"\ndb = "b"\nphotos_dir = "c"\n',
                    encoding="utf-8")
    (tmp_path / "config.local.toml").write_text('[camera]\nsource = "http://192.168.0.5:8080/video"\n',
                                                encoding="utf-8")
    cfg = config.load(base)
    assert cfg["camera"] == {"source": "http://192.168.0.5:8080/video", "width": 1280}


def test_denied_blinks_for_deny_s_allowed_stays_hold_s(led):
    sig = make_signal({"mode": "led", "led_path": str(led), "hold_s": 5.0, "deny_s": 10.0})
    assert sig._steps("allowed") == [(1, 5.0)]
    denied = sig._steps("denied")
    assert sum(seconds for _, seconds in denied) == pytest.approx(10.0, abs=0.3)
    # without deny_s the blinking lasts hold_s as before
    sig2 = make_signal({"mode": "led", "led_path": str(led), "hold_s": 5.0})
    assert sum(seconds for _, seconds in sig2._steps("denied")) == pytest.approx(5.0, abs=0.3)


def test_web_trigger_fires_by_itself_when_auto_s_is_set():
    state = WebState()
    got = []
    t = threading.Thread(target=lambda: got.append(WebTrigger(state, auto_s=0.6).wait()), daemon=True)
    t.start()
    t.join(3)
    assert got == [True]  # nobody clicked


def test_make_trigger_passes_auto_s():
    state = WebState()
    assert make_trigger({"mode": "web", "auto_s": 3}, state).auto_s == 3.0
    assert make_trigger({"mode": "web"}, state).auto_s == 0.0


def test_quiet_unreadable_keeps_the_led_dark(led):
    sig = make_signal({"mode": "led", "led_path": str(led), "hold_s": 0.3, "quiet_unreadable": True})
    import time
    t0 = time.monotonic()
    sig.show("unreadable", "")
    assert time.monotonic() - t0 < 0.3  # the 3-blink pattern would take 3 s
    assert (led / "brightness").read_text() == "0"
    t0 = time.monotonic()
    sig.show("allowed", "AI5255EI")  # other results still light it (hold_s = 0.3 s), ends dark again
    assert time.monotonic() - t0 >= 0.2
    assert (led / "brightness").read_text() == "0"
    loud = make_signal({"mode": "led", "led_path": str(led), "hold_s": 0.3})
    assert loud._steps("unreadable")[0] == (1, 0.5)


def test_save_photos_denied_mode_keeps_only_denied(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from anpr.main import Pipeline
    fake = SimpleNamespace(cfg={"data": {"save_photos": "denied", "photos_dir": str(tmp_path)}})
    frame = np.zeros((20, 20, 3), dtype="uint8")
    assert Pipeline._save_photo(fake, frame, "allowed") is None
    assert Pipeline._save_photo(fake, frame, "unreadable") is None
    assert Pipeline._save_photo(fake, frame, "denied") is not None
