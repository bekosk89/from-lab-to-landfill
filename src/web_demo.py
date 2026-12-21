"""Audience demo: classmates photograph waste with their phones, the projector
shows every decision live. Uses only Python's standard library + OpenCV.

    python src/web_demo.py            # then open the "board" URL on the projector
    python src/web_demo.py --fast     # MobileNetV2 + LogReg model (faster on old laptops)

1. Laptop and phones must be on the same network. University Wi-Fi often blocks
   device-to-device traffic: turn on the laptop's (or a phone's) hotspot instead.
2. Open  http://<laptop-ip>:8000/board  on the projector. It shows a QR code.
3. Phones scan the QR code -> page with a "Take a photo" button -> photo is sorted,
   the phone shows the result and the board adds it to the wall + tally.
"""
import argparse
import base64
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from predict import WasteSorter, find_model  # noqa: E402

HEX = {c: "#%02x%02x%02x" % tuple(reversed(bgr)) for c, bgr in C.BIN_COLORS.items()}
LOCK = threading.Lock()
STATE = {"tally": {}, "recent": [], "pending": {}}  # tally keys are set from the model's bins in main()
MAX_UPLOAD = 15 * 1024 * 1024

PHONE_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waste sorter</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#F6F5EF;color:#15241E;text-align:center}
h1{font-size:26px;margin:22px 12px 6px} p{color:#46524C;margin:6px 16px}
label.btn{display:inline-block;margin:18px auto;padding:18px 28px;font-size:22px;font-weight:600;
background:#17734B;color:#fff;border-radius:14px}
input{display:none} #res{margin:10px auto;max-width:520px;padding:0 12px}
#big{font-size:40px;font-weight:800;padding:14px;border-radius:12px;color:#fff;margin:10px 0}
img{max-width:100%;border-radius:12px} .bar{display:flex;align-items:center;gap:8px;margin:4px 0;font-size:16px}
.bar span{display:inline-block;height:14px;border-radius:7px}
button.fx{margin:4px;padding:12px 16px;font-size:17px;font-weight:600;color:#fff;border:0;border-radius:10px}
</style></head><body>
<h1>Automatic waste sorter</h1><p>Photograph ONE item, close up, on a plain surface.</p>
<label class="btn">Take a photo<input id="f" type="file" accept="image/*" capture="environment"></label>
<div id="res"></div>
<script>
const COL=%COLORS%;
document.getElementById('f').onchange=async e=>{
 const file=e.target.files[0]; if(!file) return;
 const res=document.getElementById('res'); res.innerHTML='<p>Sorting...</p>';
 const img=await createImageBitmap(file); const s=Math.min(1,800/Math.max(img.width,img.height));
 const c=document.createElement('canvas'); c.width=img.width*s; c.height=img.height*s;
 c.getContext('2d').drawImage(img,0,0,c.width,c.height);
 const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',0.85));
 const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'image/jpeg'},body:blob});
 const j=await r.json(); if(j.error){res.innerHTML='<p>'+j.error+'</p>';return;}
 let bars=''; for(const [k,v] of Object.entries(j.probs)) bars+=`<div class="bar"><span style="width:${Math.round(v*200)}px;background:${COL[k]}"></span>${k} ${(v*100).toFixed(0)}%</div>`;
 res.innerHTML=`<div id="big" style="background:${COL[j.label]}">${j.label.toUpperCase()}</div>`+
  (j.why?`<p><i>${j.why}</i></p>`:'')+
  (j.label==='MANUAL CHECK'?'<p>Not sure enough, or a wrong bin would be costly: a person should check.</p>':'')+
  (j.label==='other'?'<p>Not one of the recyclable bins: general waste.</p>':'')+
  bars+`<p style="font-size:13px">${j.ms} ms on the laptop</p>`+
  `<div id="fix"><p><b>Wrong bin? Tap the right one:</b></p>`+
  j.bins.filter(b=>b!==j.label).map(b=>`<button class="fx" style="background:${COL[b]};color:${['plastic','metal','other'].includes(b)?'#1b1b1b':'#fff'}" onclick="fix('${j.id}','${b}')">${b}</button>`).join('')+`</div>`;
 e.target.value='';
};
async function fix(id,bin){
 const r=await fetch('/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:id,label:bin})});
 const j=await r.json();
 document.getElementById('fix').innerHTML=j.ok?`<p>✔ Thanks! Learned: this is <b>${bin}</b>. Similar photos will now go to ${bin}. (${j.learned} corrections so far)</p>`:`<p>${j.error}</p>`;
}
</script></body></html>"""

BOARD_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Live sorting board</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#15241E;color:#F6F5EF}
.wrap{display:flex;gap:40px;padding:36px 48px} .left{width:360px;flex:none}
h1{font-size:44px;margin:0 0 10px} .url{font-size:22px;color:#6FD3A0;word-break:break-all}
.qr{background:#fff;padding:12px;border-radius:12px;width:300px;margin:18px 0}
.t{display:flex;align-items:center;gap:12px;font-size:28px;margin:8px 0}
.dot{width:22px;height:22px;border-radius:11px;display:inline-block}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;flex:1;align-content:start;align-items:start}
.card{background:#1E322A;border-radius:14px;overflow:hidden}
.card img{width:100%;height:220px;object-fit:cover;display:block}
.lab{font-size:26px;font-weight:700;padding:10px 14px;color:#fff}
.sub{font-size:16px;color:#BFD3C8;padding:0 14px 12px}
</style></head><body><div class="wrap"><div class="left">
<h1>Scan &amp; sort</h1><div class="url">%URL%</div><img class="qr" src="/qr.png" alt="QR code">
<div id="tally"></div><div class="url" id="learned" style="margin-top:18px"></div></div><div class="grid" id="grid"></div></div>
<script>
const COL=%COLORS%;
async function tick(){
 try{const s=await (await fetch('/api/state')).json();
 document.getElementById('tally').innerHTML=Object.entries(s.tally).map(([k,v])=>
  `<div class="t"><span class="dot" style="background:${COL[k]}"></span>${k}: <b>${v}</b></div>`).join('');
 document.getElementById('grid').innerHTML=s.recent.map(r=>
  `<div class="card"><img src="data:image/jpeg;base64,${r.thumb}"><div class="lab" style="background:${COL[r.label]}">${r.label}${r.corrected?' ✔ corrected':''}</div><div class="sub">${r.corrected?'was '+r.was+' · ':''}${r.why?r.why+' · ':''}${Math.round(r.p*100)}% · ${r.ago}s ago</div></div>`).join('');
 document.getElementById('learned').textContent = s.learned ? `Learned from ${s.learned} correction${s.learned>1?'s':''}` : 'Tap "wrong bin?" on your phone to teach it';
 }catch(e){}
 setTimeout(tick,1000);}
tick();
</script></body></html>"""


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def qr_png(text):
    q = cv2.QRCodeEncoder.create().encode(text)
    q = cv2.resize(q, (q.shape[1] * 10, q.shape[0] * 10), interpolation=cv2.INTER_NEAREST)
    q = cv2.copyMakeBorder(q, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return cv2.imencode(".png", q)[1].tobytes()


def make_handler(sorter, url):
    colors = json.dumps(HEX)
    phone = PHONE_PAGE.replace("%COLORS%", colors).encode()
    board = BOARD_PAGE.replace("%COLORS%", colors).replace("%URL%", url).encode()
    qr = qr_png(url)

    class H(BaseHTTPRequestHandler):
        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # quieter console
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(phone, "text/html; charset=utf-8")
            elif self.path == "/board":
                self._send(board, "text/html; charset=utf-8")
            elif self.path == "/qr.png":
                self._send(qr, "image/png")
            elif self.path == "/api/state":
                now = time.time()
                with LOCK:
                    s = {"tally": STATE["tally"], "learned": len(sorter.memory) if sorter.memory else 0,
                         "recent": [{k: v for k, v in dict(r, ago=int(now - r["t"])).items() if k != "id"}
                                    for r in STATE["recent"]]}
                self._send(json.dumps(s).encode(), "application/json")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path == "/feedback":
                return self.feedback()
            if self.path != "/predict":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_UPLOAD:
                return self._send(json.dumps({"error": "image missing or too large"}).encode(), "application/json", 400)
            data = np.frombuffer(self.rfile.read(n), np.uint8)
            im = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if im is None:
                return self._send(json.dumps({"error": "could not read the image"}).encode(), "application/json", 400)
            t0 = time.time()
            with LOCK:
                res = sorter.analyse([im])
            ms = int((time.time() - t0) * 1000)
            label, p, why = res["labels"][0], res["proba"][0], res["why"][0]
            pid = f"{time.time():.6f}"
            thumb = cv2.resize(im, (320, int(320 * im.shape[0] / im.shape[1])))
            rec = {"id": pid, "label": label, "p": float(p.max()), "t": time.time(), "why": why,
                   "thumb": base64.b64encode(cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()}
            with LOCK:
                STATE["tally"][label] += 1
                STATE["recent"] = [rec] + STATE["recent"][:11]
                STATE["pending"][pid] = (res["X"][0], cv2.resize(im, (min(800, im.shape[1]), int(min(800, im.shape[1]) * im.shape[0] / im.shape[1]))))
                for old in list(STATE["pending"])[:-30]:  # keep the last 30 photos correctable
                    STATE["pending"].pop(old)
            print(f"{time.strftime('%H:%M:%S')}  {label:13s} p={p.max():.2f}  {ms} ms")
            probs = {c: round(float(v), 3) for c, v in sorted(zip(sorter.classes, p), key=lambda t: -t[1])}
            self._send(json.dumps({"label": label, "probs": probs, "ms": ms, "id": pid, "why": why,
                                   "bins": [str(c) for c in sorter.classes]}).encode(), "application/json")

        def feedback(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                j = json.loads(self.rfile.read(min(n, 10000)))
                pid, label = str(j["id"]), str(j["label"])
            except (ValueError, KeyError):
                return self._send(json.dumps({"ok": False, "error": "bad request"}).encode(), "application/json", 400)
            with LOCK:
                item = STATE["pending"].get(pid)
                if item is None or label not in sorter.classes:
                    return self._send(json.dumps({"ok": False, "error": "photo expired, please retake"}).encode(),
                                      "application/json")
                sorter.learn(item[0], label, item[1])
                for r in STATE["recent"]:
                    if r["id"] == pid and r["label"] != label:
                        STATE["tally"][r["label"]] -= 1
                        STATE["tally"][label] += 1
                        r.update(was=r.get("was", r["label"]), label=label, corrected=True)
                learned = len(sorter.memory)
            print(f"{time.strftime('%H:%M:%S')}  correction -> {label}  (memory: {learned})")
            self._send(json.dumps({"ok": True, "learned": learned}).encode(), "application/json")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--five-bins", action="store_true", help="use the five-class model (no 'other' bin)")
    ap.add_argument("--forget", action="store_true", help="start with an empty correction memory")
    ap.add_argument("--lan", action="store_true", help="share with other devices on a trusted local network")
    a = ap.parse_args()
    sorter = WasteSorter(find_model(a.fast, a.five_bins), reset_memory=a.forget)
    STATE["tally"] = {str(c): 0 for c in list(sorter.classes) + ["MANUAL CHECK"]}
    print("bins:", ", ".join(sorter.classes), "| gadget detector:", "on" if sorter.gate else "off",
          "| corrections remembered:", len(sorter.memory) if sorter.memory else 0)
    host = lan_ip() if a.lan else "127.0.0.1"
    url = f"http://{host}:{a.port}/"
    srv = ThreadingHTTPServer((host, a.port), make_handler(sorter, url))
    print(f"Phones:    {url}\nProjector: {url}board\n(Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
