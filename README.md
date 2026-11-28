# SSL-400 Sign Recognition (live webcam)

Recognises **83 Sri Lankan Sign Language signs** from a webcam: raise your hands, sign,
lower your hands — the sign is shown with its confidence and the next two guesses.

- Model: small BiGRU on MediaPipe pose + hand landmarks, trained on the SSL-400 dataset
- Accuracy (5-fold cross-validation): **91.5% top-1, 98.0% top-5** — on signers seen in the dataset;
  expect lower on new people (see [docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md))
- Runs in real time on an ordinary CPU; no GPU needed

The trained model and MediaPipe model files are included — **no dataset download or training
is needed to run the app.**

## Quick start

Requires **Python 3.11 or 3.12** (both tested) and a webcam.

**Linux / macOS**
```bash
git clone https://github.com/inushaPeiris/gesture-recognition-module-ssl400.git
cd gesture-recognition-module-ssl400
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python selftest.py      # should end with: ALL CHECKS PASSED
.venv/bin/python live_app.py
```

**Windows (PowerShell)**
```powershell
git clone https://github.com/inushaPeiris/gesture-recognition-module-ssl400.git
cd gesture-recognition-module-ssl400
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python selftest.py
.venv\Scripts\python live_app.py
```

> **WSL2 users:** WSL cannot see USB webcams. Create the venv and run `live_app.py` with
> **Windows** Python (as above). The Windows venv can point at the repo inside WSL
> (`\\wsl.localhost\<distro>\...`), but keep the venv itself on the Windows drive.

`selftest.py` checks that MediaPipe works and that the model gives the **same predictions as on the
machine it was trained on** (6 sample clips). If it passes, the app will behave the same.

## Using the app

1. Upper body in view, hands down → panel shows `ready`.
2. Raise your hands and sign → `RECORDING`.
3. Lower your hands (≈0.4 s) → result. Below 50% confidence it is shown in orange as "not sure".

| Key | Action |
|---|---|
| `M` | toggle auto / manual mode |
| `SPACE` | manual mode: start / stop a recording |
| `Q` / `Esc` | quit |

Options: `--camera 1` (another webcam), `--video file.mp4` (test on a recording), `--manual`.

Recognised signs: see [vocabulary.json](vocabulary.json).

## Repository layout

| Path | Purpose |
|---|---|
| `live_app.py` | Webcam / video app |
| `pipeline.py` | Letterbox → MediaPipe → sign segmentation → classifier (shared by app and tests) |
| `features.py` | Landmarks → model input (shared by training and app) |
| `runs/final_83signs/model.pt` | **Trained model** used by the app |
| `mp_models/` | MediaPipe pose + hand models (Apache-2.0, from Google) |
| `selftest.py`, `tests/` | Install check with sample landmark clips and expected outputs |
| `train.py` | Cross-validation and final training (needs the dataset) |
| `extract_landmarks.py` | Videos → landmark files (needs the dataset) |
| `eval_pipeline.py` | End-to-end test of the live path on dataset videos |
| `vocabulary.json`, `vocabulary_candidates.csv` | Chosen vocabulary and the per-sign evidence behind it |
| `runs/cv1_83signs/` | Cross-validation report (`per_sign.csv`, `metrics.json`, `log.txt`) |
| `analysis/` | Feasibility-study scripts |
| `docs/PROJECT_NOTES.md` | **Everything we did, decisions, assumptions, limitations, how to retrain** |
