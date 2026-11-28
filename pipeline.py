"""Live recognition pipeline: frame -> landmarks -> sign segment -> prediction.

Everything here deliberately matches how the training data was produced:
  * frames letterboxed to 512x512 and sampled at 10 fps (like the dataset videos)
  * frames are NOT mirrored before MediaPipe (mirror only for display)
  * same MediaPipe models / thresholds / hand-selection rule as extract_landmarks.py
  * same feature code (features.py) as train.py
"""
import collections
import os

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

from features import FPS, T, clip_features, fix_length
from train import SignGRU

SIZE = 512
HERE = os.path.dirname(os.path.abspath(__file__))


def letterbox(frame, size=SIZE):
    """Fit the frame into a black size x size square, keeping aspect ratio (as the dataset videos)."""
    h, w = frame.shape[:2]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


class LandmarkDetector:
    """Same settings as extract_landmarks.py (IMAGE mode, 2 hands, 0.3 thresholds)."""

    def __init__(self, model_dir=os.path.join(HERE, "mp_models")):
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "hand_landmarker.task")),
            num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "pose_landmarker_full.task"))))

    def __call__(self, frame_bgr):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        p = np.full((33, 4), np.nan, np.float32)
        pr = self.pose.detect(img)
        if pr.pose_landmarks:
            p[:] = [[l.x, l.y, l.z, l.visibility] for l in pr.pose_landmarks[0]]
        left = np.full((21, 3), np.nan, np.float32)
        right = np.full((21, 3), np.nan, np.float32)
        hr = self.hand.detect(img)
        best = {}
        for lms, hd in zip(hr.hand_landmarks, hr.handedness):
            side, score = hd[0].category_name, hd[0].score
            if side not in best or score > best[side][0]:
                best[side] = (score, lms)
        if "Left" in best:
            left[:] = [[q.x, q.y, q.z] for q in best["Left"][1]]
        if "Right" in best:
            right[:] = [[q.x, q.y, q.z] for q in best["Right"][1]]
        return p, left, right


class SignClassifier:
    def __init__(self, model_path=os.path.join(HERE, "runs", "final_83signs", "model.pt")):
        ck = torch.load(model_path, map_location="cpu")
        self.classes = ck["classes"]
        self.model = SignGRU(len(self.classes), ck["feat_dim"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def __call__(self, pose, left, right, k=3):
        x = clip_features(np.stack(pose), np.stack(left), np.stack(right))
        if len(x) > T:  # slower than the dataset signer: compress time rather than cut the sign
            src = np.linspace(0, len(x) - 1, T)
            lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, len(x) - 1); w = (src - lo)[:, None]
            x = x[lo] * (1 - w) + x[hi] * w
        x = fix_length(x)
        probs = torch.softmax(self.model(torch.tensor(x[None], dtype=torch.float32)), 1)[0].numpy()
        top = np.argsort(-probs)[:k]
        return [(self.classes[i], float(probs[i])) for i in top]


def hands_active(pose, left, right):
    """True when a hand is raised into the signing space (above a 'rest line' below the shoulders).
    Works for standing and seated users (does not need the hips to be visible)."""
    if np.isnan(pose[11, 0]) or np.isnan(pose[12, 0]):
        return False
    sh_y = (pose[11, 1] + pose[12, 1]) / 2
    width = abs(pose[11, 0] - pose[12, 0])
    rest_line = sh_y + 0.9 * width
    for h in (left, right):
        if not np.isnan(h[0, 0]) and h[0, 1] < rest_line:
            return True
    for wi in (15, 16):  # pose wrists as a backup when the hand model misses
        if pose[wi, 3] > 0.5 and pose[wi, 1] < rest_line:
            return True
    return False


class Segmenter:
    """Cuts the frame stream into single-sign clips.

    IDLE      -> keep a short pre-roll; a hand raised for START frames starts recording
    RECORDING -> collect frames; hands down for END frames ("the pause") ends the sign
    A finished clip is returned from push() once; otherwise push() returns None.
    Dataset clips are ~3.2 s with rest pose at both ends; pre/post-roll reproduces that.
    """
    PRE, START, END, MAX, MIN_ACTIVE = 6, 2, 4, 6 * FPS, 4

    def __init__(self, manual=False):
        self.manual = manual  # manual: SPACE starts/stops a recording; auto: hand raise / hands down
        self.pre = collections.deque(maxlen=self.PRE)
        self.reset()

    def reset(self):
        self.recording = False
        self.frames, self.active_run, self.idle_run, self.n_active = [], 0, 0, 0

    def push(self, lm, toggle=False):
        """lm = (pose, left, right); toggle = SPACE pressed (manual mode only)."""
        active = hands_active(*lm)
        if not self.recording:
            self.pre.append(lm)
            self.active_run = self.active_run + 1 if active else 0
            if (toggle if self.manual else self.active_run >= self.START):
                self.recording = True
                self.frames = list(self.pre)          # includes the current frame
                self.n_active = self.MIN_ACTIVE if self.manual else self.active_run
            return None
        self.frames.append(lm)
        self.n_active += active
        self.idle_run = 0 if active else self.idle_run + 1
        end = toggle if self.manual else self.idle_run >= self.END
        if not (end or len(self.frames) >= self.MAX):
            return None
        return self.flush()

    def flush(self):
        """End the current recording now (e.g. end of a video). Returns the clip or None."""
        if not self.recording:
            return None
        clip, ok = self.frames, self.n_active >= self.MIN_ACTIVE
        self.reset(); self.pre.clear()
        return clip if ok else None
