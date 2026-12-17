"""Status page + "take a picture" button, served over the tailnet. Standard library only.

There is no password: bind it to the Tailscale address of the board (web.host), never to 0.0.0.0 on a shared LAN.
Routes: GET / (page), GET /state.json, GET /last.jpg, POST /shot (ask for one picture).
"""
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html>
<html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Шлагбаум: розпізнавання</title>
<style>
:root{--bg:#14171c;--fg:#f2f4f7;--mute:#9aa4b2;--idle:#2b313a;--ok:#1b9e3e;--no:#c62828;--warn:#d99a00;--err:#5b6472}
@media (prefers-color-scheme:light){:root{--bg:#f4f6f9;--fg:#14171c;--mute:#566070;--idle:#d9dee6}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.4 system-ui,sans-serif}
main{max-width:720px;margin:0 auto;padding:16px}
#box{border-radius:14px;padding:28px 16px;text-align:center;background:var(--idle);color:#fff;transition:background .2s}
#box.allowed{background:var(--ok)}#box.denied{background:var(--no)}#box.unreadable{background:var(--warn);color:#14171c}#box.error{background:var(--err)}
#word{font-size:1.5rem;font-weight:700}#plate{font-size:3rem;font-weight:800;letter-spacing:.06em;margin:.3em 0;word-break:break-all}
#note{font-size:1.1rem;min-height:1.4em}
button{width:100%;margin:14px 0;padding:18px;font-size:1.3rem;font-weight:700;border:0;border-radius:12px;background:#2f6fed;color:#fff}
button:disabled{opacity:.5}
#meta{color:var(--mute);font-size:.9rem}img{width:100%;border-radius:10px;margin-top:12px;display:none}
</style></head><body><main>
<div id="box"><div id="word">Чекаю знімок</div><div id="plate">—</div><div id="note"></div></div>
<button id="shot">Зробити знімок</button>
<div id="meta"></div>
<img id="img" alt="останній кадр">
</main><script>
const W={allowed:"СВІЙ — ПРОПУСКАТИ",denied:"ЧУЖИЙ — НЕ ПРОПУСКАТИ",unreadable:"НЕ ЧИТАЄТЬСЯ — ПЕРЕВІР ОЧИМА",error:"ПОМИЛКА"};
const $=id=>document.getElementById(id);let seq=-1;
async function poll(){
  try{
    const s=await (await fetch("state.json",{cache:"no-store"})).json();
    $("shot").disabled=s.busy;$("shot").textContent=s.busy?"Обробляю…":"Зробити знімок";
    const r=s.result;
    if(r){
      $("box").className=r.status;$("word").textContent=W[r.status]||r.status;
      $("plate").textContent=r.matched||r.plate||"—";$("note").textContent=r.note||"";
      $("meta").textContent=r.status==="error"?r.at:`прочитано: ${r.plate||"—"} · збіг кадрів ${r.votes}/${r.frames} · впевненість ${(r.confidence||0).toFixed(2)} · ${r.ms} мс · ${r.at}`;
      if(r.seq!==seq&&s.has_image){seq=r.seq;$("img").src="last.jpg?n="+r.seq;$("img").style.display="block";}
    }
  }catch(e){$("meta").textContent="немає зв'язку з платою"}
}
$("shot").onclick=async()=>{$("shot").disabled=true;try{await fetch("shot",{method:"POST"})}catch(e){}poll()};
poll();setInterval(poll,1000);
</script></body></html>
"""


class WebState:
    """Shared between the stand loop (writes) and the HTTP threads (read)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._result = None
        self._jpeg = None
        self._busy = False
        self._seq = 0
        self.requests: queue.Queue = queue.Queue(maxsize=1)

    def set_busy(self, busy: bool) -> None:
        with self._lock:
            self._busy = busy

    def publish(self, result: dict, jpeg: bytes | None = None) -> None:
        with self._lock:
            self._seq += 1
            self._result = {**result, "seq": self._seq, "at": time.strftime("%H:%M:%S")}
            if jpeg is not None:
                self._jpeg = jpeg

    def snapshot(self) -> dict:
        with self._lock:
            return {"busy": self._busy, "result": self._result, "has_image": self._jpeg is not None}

    def jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    def request_shot(self) -> bool:
        """Queue one picture request. False if a picture is already being processed or waiting."""
        with self._lock:
            if self._busy:
                return False
        try:
            self.requests.put_nowait(1)
        except queue.Full:
            return False
        return True


def _handler(state: WebState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the service log quiet
            pass

        def handle(self):  # a browser or curl that gives up mid-download is not an error
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/state.json":
                self._send(200, json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
            elif path == "/last.jpg":
                data = state.jpeg()
                if data is None:
                    self._send(404, b"no picture yet", "text/plain")
                else:
                    self._send(200, data, "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/shot":
                self._send(404, b"not found", "text/plain")
                return
            ok = state.request_shot()
            self._send(200, json.dumps({"ok": ok}).encode("utf-8"), "application/json")

    return Handler


def start_server(state: WebState, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _handler(state))
    threading.Thread(target=server.serve_forever, daemon=True, name="anpr-web").start()
    return server
