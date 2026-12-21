"""Real-time waste sorting demo (webcam, phone camera or video file).

    python src/live_demo.py                       # laptop webcam, 6-class logistic regression
    python src/live_demo.py --fast                # MobileNetV2 + LogReg, ~3x faster
    python src/live_demo.py --source 1            # second camera (e.g. USB webcam)
    python src/live_demo.py --source http://192.168.1.23:8080/video
                                                  # Android phone with the free "IP Webcam" app
    python src/live_demo.py --record demo.mp4     # also save the annotated video (backup!)
    python src/live_demo.py --source clip.mp4 --headless --record out.mp4   # offline, no window

How it behaves (a small "sorting station"):
  * Hold ONE item inside the white box.
  * Press B once while the box is EMPTY: the demo learns the empty background and
    afterwards shows "place an item" when nothing is there, and auto-counts each
    new item once its decision is stable.
  * Predictions are smoothed over frames; the label "locks" after 7 frames of agreement.
  * Uncertain / costly cases show MANUAL CHECK (same cost-aware rule as the report).

Keys: Q quit · B learn empty background · SPACE count current item · S screenshot
      F switch fast/accurate model · R reset tally · + / - change manual-check cost
      1..6 the current item is in the WRONG bin: teach it the right one (1=food 2=glass
           3=metal 4=other 5=paper 6=plastic); similar items are then sorted correctly
"""
import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from predict import WasteSorter, find_model  # noqa: E402
from reject_option import DEFAULT_R, decide  # noqa: E402

GREY = (150, 150, 150)
WHITE = (245, 245, 245)
DARK = (25, 30, 28)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Station:
    def __init__(self, fast=False, R=DEFAULT_R, roi_frac=0.62, alpha=0.45, stable_n=7,
                 empty_thr=10.0, five_bins=False, forget=False):
        self.models = {}
        self.five_bins = five_bins
        self.forget = forget
        self.last = None  # (feature row, crop) of the current item, for corrections
        self.fast = fast
        self.R = R
        self.roi_frac, self.alpha, self.stable_n, self.empty_thr = roi_frac, alpha, stable_n, empty_thr
        self.bg = None
        self.seen = 0
        self.p_smooth = None
        self.hist = deque(maxlen=stable_n)
        self.locked = None
        self.counted = False
        self.tally = {str(c): 0 for c in list(self.sorter.classes) + ["MANUAL CHECK"]}  # loads the model

    @property
    def sorter(self):
        name = "fast" if self.fast else "accurate"
        if name not in self.models:
            self.models[name] = WasteSorter(find_model(self.fast, self.five_bins), R=self.R,
                                            reset_memory=self.forget)
            self.forget = False  # only wipe once, not again when switching fast/accurate
        return self.models[name]

    def roi(self, frame):
        h, w = frame.shape[:2]
        s = int(min(h, w) * self.roi_frac)
        y0, x0 = (h - s) // 2, (w - s) // 2
        return (x0, y0, s), frame[y0:y0 + s, x0:x0 + s]

    @staticmethod
    def _small(img):
        g = cv2.cvtColor(cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)

    def learn_background(self, frame):
        self.bg = self._small(self.roi(frame)[1])
        self.reset_item()

    def reset_item(self):
        self.last = None
        self.seen = 0
        self.p_smooth, self.locked, self.counted = None, None, False
        self.hist.clear()

    def is_empty(self, crop):
        if self.bg is None:
            return False
        return float(np.abs(self._small(crop) - self.bg).mean()) < self.empty_thr

    def step(self, frame):
        """Returns a dict describing the current state for drawing/logging."""
        box, crop = self.roi(frame)
        if self.is_empty(crop):
            self.reset_item()
            return dict(state="empty", box=box)
        s = self.sorter
        res = s.analyse([crop])
        p = res["proba"][0]
        self.last = (res["X"][0], crop.copy())
        self.p_smooth = p if self.p_smooth is None else self.alpha * p + (1 - self.alpha) * self.p_smooth
        d = decide(self.p_smooth[None], s.classes, self.R)[0]
        label = s.classes[d] if d >= 0 else "MANUAL CHECK"
        self.hist.append(label)
        stable = len(self.hist) == self.hist.maxlen and len(set(self.hist)) == 1
        self.seen += 1
        # With background calibration, keep the first stable decision until removal.
        # A persistently unstable item is sent to review, never forced into a bin.
        if self.bg is not None and self.locked is not None:
            stable, label = True, self.locked
            self.p_smooth = self.locked_scores.copy()
            res["why"][0] = self.locked_reason
        elif self.bg is not None and not stable and self.seen >= 3 * self.hist.maxlen:
            stable, label = True, "MANUAL CHECK"
            res["why"][0] = "Unstable decision after 21 frames"
        if stable:
            self.locked = label
            self.locked_scores = self.p_smooth.copy()
            self.locked_reason = res["why"][0]
            if self.bg is not None and not self.counted:  # auto-count once per item
                self.tally[label] += 1
                self.counted = True
        return dict(state="locked" if stable else "thinking", box=box, label=label,
                    proba=self.p_smooth, classes=s.classes, raw=p, why=res["why"][0])

    def correct(self, k):
        """Key k (1..n): the current item really belongs to bin number k."""
        classes = list(self.sorter.classes)
        if self.last is None or not 1 <= k <= len(classes):
            return None
        label = classes[k - 1]
        if not self.sorter.learn(self.last[0], label, self.last[1]):
            return None
        if self.counted and self.locked in self.tally:  # fix the tally too
            self.tally[self.locked] -= 1
        self.tally[label] += 1
        # the other (fast/accurate) model re-reads the saved photos when it is next used
        self.models = {k: m for k, m in self.models.items() if m is self.sorter}
        self.reset_item()
        self.counted = True
        self.locked = label
        self.locked_scores = np.eye(len(classes))[k - 1]
        self.locked_reason = "Operator correction"
        return label


def draw(frame, st, fps, station):
    h, w = frame.shape[:2]
    scale = max(1., 1280/w, 720/h)
    out = cv2.resize(frame, (round(w*scale), round(h*scale))) if scale > 1 else frame.copy()
    h,w = out.shape[:2]
    x0, y0, s = (round(v*scale) for v in st["box"])
    label = st.get("label")
    col = C.BIN_COLORS.get(label, WHITE) if st["state"] == "locked" else (WHITE if st["state"] == "thinking" else GREY)
    cv2.rectangle(out, (x0, y0), (x0 + s, y0 + s), col, 6 if st["state"] == "locked" else 2)
    # top banner
    cv2.rectangle(out, (0, 0), (w, 70), col if st["state"] == "locked" else DARK, -1)
    if st["state"] == "empty":
        text, tc = "Place ONE item in the box", WHITE
    elif st["state"] == "thinking":
        text, tc = f"Analysing...  {label}?", WHITE
    else:
        text = label.upper()
        if label != "MANUAL CHECK" and st.get("why") != "Operator correction":
            text += f"  {st['proba'][list(st['classes']).index(label)]:.0%}"
        tc = WHITE if label in ("glass", "paper", "food", "other", "MANUAL CHECK") else DARK
    cv2.putText(out, text, (20, 50), FONT, min(1.3, (w - 410)/cv2.getTextSize(text,FONT,1,3)[0][0]), tc, 3, cv2.LINE_AA)
    model = "Fast" if station.fast else "Fusion"
    cv2.putText(out, f"{fps:4.1f} fps | {model} | R={station.R:.2f}", (w - 380, 50), FONT, 0.7,
                tc if st["state"] == "locked" else WHITE, 2, cv2.LINE_AA)
    # probability bars (left)
    if "proba" in st:
        ph = 30 * len(st["classes"]) + 20
        out[85:85 + ph, 10:300] = (out[85:85 + ph, 10:300] * 0.35).astype(out.dtype)
        for i, (c, p) in enumerate(sorted(zip(st["classes"], st["proba"]), key=lambda t: -t[1])):
            y = 112 + 30 * i
            cv2.rectangle(out, (20, y - 16), (20 + int(150 * p), y + 4), C.BIN_COLORS[c], -1)
            cv2.putText(out, f"{c} {p:.2f}", (180, y), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
    # tally (right)
    tx = w - 230
    th = 30 * len(station.tally) + 50
    out[85:85 + th, tx - 10:w - 10] = (out[85:85 + th, tx - 10:w - 10] * 0.35).astype(out.dtype)
    cv2.putText(out, "sorted so far", (tx, 112), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
    for i, (c, n) in enumerate(station.tally.items()):
        y = 145 + 30 * i
        cv2.circle(out, (tx + 8, y - 6), 8, C.BIN_COLORS[c], -1)
        cv2.putText(out, f"{c}: {n}", (tx + 25, y), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
    keys = "  ".join(f"{i + 1}={c}" for i, c in enumerate(station.sorter.classes))
    hint = ("B: learn empty box   " if station.bg is None else "") + f"Wrong? press {keys}   Q: quit"
    bar = out[h - 75:h].astype(np.float32)
    out[h - 75:h] = (0.35 * bar + 0.65 * np.array(DARK, np.float32)).astype(np.uint8)  # dark strip for the hints

    def note(txt, org):
        cv2.putText(out, txt, org, FONT, 0.62, DARK, 5, cv2.LINE_AA)
        cv2.putText(out, txt, org, FONT, 0.62, (120, 230, 170), 2, cv2.LINE_AA)
    if st.get("why"):
        note(st["why"], (20, h - 50))
    mem = station.sorter.memory
    if mem is not None and len(mem):
        note(f"learned from {len(mem)} correction{'s' if len(mem) > 1 else ''}", (w - 330, h - 50))
    cv2.putText(out, hint, (20, h - 20), FONT, 0.6, DARK, 5, cv2.LINE_AA)
    cv2.putText(out, hint, (20, h - 20), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
    return out


def open_source(src):
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source {src!r}")
    if str(src).isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index, video file or stream URL")
    ap.add_argument("--fast", action="store_true", help="MobileNetV2 + LogReg model (faster)")
    ap.add_argument("--five-bins", action="store_true", help="use the five-class model (bundled NPZ is logistic regression)")
    ap.add_argument("--forget", action="store_true", help="start with an empty correction memory")
    ap.add_argument("--R", type=float, default=DEFAULT_R, help="cost of a manual check")
    ap.add_argument("--record", default=None, help="save annotated video to this .mp4")
    ap.add_argument("--headless", action="store_true", help="no window (testing / recording only)")
    ap.add_argument("--bg-first", action="store_true", help="learn the background from the first frame")
    ap.add_argument("--log", default=str(C.RESULTS / "live_log.csv"))
    a = ap.parse_args()

    station = Station(fast=a.fast, R=a.R, five_bins=a.five_bins, forget=a.forget)
    cap = open_source(a.source)
    writer = None
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)  # results/ may not exist in the demo package
    logf = open(a.log, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["time", "state", "decision", "confidence"])
    t_prev, fps, n = time.time(), 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n == 0 and a.bg_first:
            station.learn_background(frame)
        n += 1
        st = station.step(frame)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if n > 1 else 0.0
        t_prev = now
        vis = draw(frame, st, fps, station)
        log.writerow([f"{now:.3f}", st["state"], st.get("label", ""),
                      f"{st['proba'].max():.3f}" if "proba" in st else ""])
        if a.record:
            if writer is None:
                writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 15, (vis.shape[1], vis.shape[0]))
            if not writer.isOpened():
                raise SystemExit("Cannot initialise video writer")
            writer.write(vis)
        if a.headless:
            continue
        cv2.imshow("Automatic waste sorting - live demo", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("b"):
            station.learn_background(frame)
        elif k == ord(" ") and station.bg is None and st["state"] == "locked":
            station.tally[st["label"]] += 1
        elif k == ord("s"):
            fn = f"live_{int(now)}.png"
            cv2.imwrite(fn, vis)
            print("saved", fn)
        elif k == ord("f"):
            if station.bg is not None and st["state"] != "empty":
                continue
            station.fast = not station.fast
            station.reset_item()
        elif k == ord("r"):
            if station.bg is not None and st["state"] != "empty":
                continue
            station.tally = {c: 0 for c in station.tally}
        elif ord("1") <= k <= ord("9"):
            lab = station.correct(k - ord("0"))
            if lab:
                print(f"correction -> {lab} (memory: {len(station.sorter.memory)})")
        elif k in (ord("+"), ord("=")):
            station.R = min(station.R + 0.05, 1.5)
        elif k == ord("-"):
            station.R = max(station.R - 0.05, 0.0)
        for m in station.models.values():
            m.R = station.R
    cap.release()
    if writer:
        writer.release()
    logf.close()
    if not a.headless:
        cv2.destroyAllWindows()
    if not n:
        raise SystemExit("No frames received from camera or file")
    print("tally:", station.tally)


if __name__ == "__main__":
    main()
