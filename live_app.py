#!/usr/bin/env python3
"""Live sign recognition from a webcam (or a video file for testing).

    python live_app.py                 # default webcam
    python live_app.py --camera 1      # another webcam
    python live_app.py --video clip.mp4

How to use: stand/sit facing the camera with upper body visible, hands down.
Raise your hands and sign, then lower your hands (the "pause") -> the sign is shown.
Keys:  SPACE  manual mode: start/stop a recording     M  toggle auto/manual
       Q/ESC  quit
"""
import argparse
import threading
import time

import cv2
import numpy as np

from features import FPS
from pipeline import SIZE, LandmarkDetector, Segmenter, SignClassifier, hands_active, letterbox

CONF_OK = 0.50     # below this the result is shown as uncertain
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class LatestFrame:
    """Reads the camera in a background thread and keeps only the newest frame (no lag build-up)."""

    def __init__(self, cap):
        self.cap, self.frame, self.ok = cap, None, True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            self.frame = f

    def read(self):
        return self.frame


def draw(view, lm, state, result, fps, manual):
    pose, left, right = lm
    s = SIZE
    for hand, col in ((left, (80, 200, 255)), (right, (255, 160, 80))):
        if np.isnan(hand[0, 0]):
            continue
        pts = (hand[:, :2] * s).astype(int)
        for a, b in HAND_LINKS:
            cv2.line(view, tuple(pts[a]), tuple(pts[b]), col, 2)
    for i in (11, 12, 13, 14, 15, 16):
        if not np.isnan(pose[i, 0]):
            cv2.circle(view, (int(pose[i, 0] * s), int(pose[i, 1] * s)), 4, (200, 200, 200), -1)
    view = cv2.flip(view, 1)  # mirror for display only (the model saw the unmirrored frame)
    panel = np.full((SIZE, 300, 3), 30, np.uint8)
    colour = (0, 0, 255) if state == "RECORDING" else (0, 200, 0)
    cv2.putText(panel, state, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    cv2.putText(panel, f"{'MANUAL (SPACE)' if manual else 'AUTO'}  {fps:4.1f} fps", (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    if fps and fps < 7:
        cv2.putText(panel, "slow: accuracy may drop", (15, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
    if result:
        (label, p), rest = result[0], result[1:]
        sure = p >= CONF_OK
        cv2.putText(panel, label if sure else f"{label}?", (15, 160), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (255, 255, 255) if sure else (0, 200, 255), 2)
        cv2.putText(panel, f"{p:.0%}" + ("" if sure else "  (not sure)"), (15, 192),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        for i, (l, q) in enumerate(rest):
            cv2.putText(panel, f"{l}  {q:.0%}", (15, 240 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(panel, "Q quit  M auto/manual", (15, SIZE - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    return np.hstack([view, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="use a video file instead of the camera")
    ap.add_argument("--model", default=None, help="path to model.pt (default: runs/final_83signs/model.pt)")
    ap.add_argument("--manual", action="store_true", help="start in manual (SPACE) mode")
    a = ap.parse_args()

    detector = LandmarkDetector()
    classifier = SignClassifier(a.model) if a.model else SignClassifier()
    seg = Segmenter(manual=a.manual)
    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open {'video ' + a.video if a.video else 'camera %d' % a.camera}")
    cam = None if a.video else LatestFrame(cap)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    print(f"{len(classifier.classes)} signs loaded. Raise your hands to sign, lower them to finish. Q quits.")

    result, last_t, fps, n_video = None, 0.0, 0.0, 0
    while True:
        if cam:  # camera: sample the newest frame every 1/FPS s
            wait = last_t + 1 / FPS - time.time()
            if wait > 0:
                time.sleep(wait)
            frame = cam.read()
            if frame is None:
                if not cam.ok:
                    break
                continue
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(now - last_t, 1e-3) if last_t else FPS
            last_t = now
        else:    # video file: take frames at 10 fps of video time
            ok, frame = cap.read()
            if not ok:
                clip = seg.flush()
                if clip is not None:
                    print("->", ", ".join(f"{l} {p:.0%}" for l, p in classifier(*zip(*clip))), flush=True)
                break
            idx, n_video = n_video, n_video + 1
            if idx and int(idx * FPS / video_fps) == int((idx - 1) * FPS / video_fps):
                continue  # drop frames to get 10 fps from higher-fps videos
            fps = FPS
        img = letterbox(frame)
        lm = detector(img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            seg = Segmenter(manual=not seg.manual)
        clip = seg.push(lm, toggle=(key == ord(" ")))
        if clip is not None:
            result = classifier(*zip(*clip))
            print("->", ", ".join(f"{l} {p:.0%}" for l, p in result), flush=True)
        state = "RECORDING" if seg.recording else ("ready" if not hands_active(*lm) else "hands up")
        cv2.imshow("SSL sign recognition", draw(img.copy(), lm, state, result, fps, seg.manual))
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
