# 🎯 YOLO Ensemble Object Detection

A Streamlit application that runs **two YOLOv8 models in parallel**
(YOLOv8n + YOLOv8s), fuses their predictions using **Weighted Box Fusion
(WBF)**, and displays the result with live statistics, FPS, and inference
timing.

## Project Structure

```
YOLO_Ensemble_Detection/
│
├── app.py                  # Streamlit UI (image / video / webcam)
├── ensemble.py              # Weighted Box Fusion logic
├── detector.py               # Model loading + dual inference
├── utils.py                  # Drawing, class counts, FPS tracker
├── requirements.txt
├── README.md
├── models/
│   ├── best_n.pt             # <- put your YOLOv8n model here
│   └── best_s.pt             # <- put your YOLOv8s model here
├── outputs/
└── sample_images/
```

## Setup

1. **Add your trained weights**

   Copy your two `.pt` files into the `models/` folder and rename them
   (or just update the paths in the app sidebar):

   ```
   models/best_n.pt   <- your "best.pt"
   models/best_s.pt   <- your "best (1).pt"
   ```

2. **Install dependencies**

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the app**

   ```bash
   streamlit run app.py
   ```

   Open the URL Streamlit prints (usually `http://localhost:8501`).

## Features

- ✅ Dual-model ensemble: YOLOv8n + YOLOv8s
- ✅ Weighted Box Fusion (via `ensemble-boxes`)
- ✅ Adjustable confidence & IoU thresholds
- ✅ Per-model trust weighting for WBF
- ✅ Image upload with side-by-side comparison
- ✅ Video upload with frame-by-frame processing + progress bar
- ✅ Webcam snapshot capture (works on Streamlit Cloud, no extra config)
- ✅ Live FPS counter & per-model inference timing
- ✅ Class-wise detection counts
- ✅ Download annotated image / video
- ✅ Professional dark UI

## Notes on Webcam Support

This app uses Streamlit's built-in `st.camera_input`, which captures a
**single snapshot** from the browser's webcam through a normal HTTP
request. This works reliably on Streamlit Community Cloud and any other
host with zero extra setup.

For **continuous live-stream** webcam detection (frame-by-frame video),
you would need `streamlit-webrtc`, which requires a STUN/TURN server for
reliable connectivity outside of `localhost`. That's a good "v2" upgrade
once you're ready to deploy something more real-time — happy to build
that version too if you want it.

## Deployment (Streamlit Community Cloud)

1. Push this folder to a GitHub repo (make sure `models/*.pt` are
   included, or use Git LFS if they're large).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the
   repo, and set the main file to `app.py`.
3. Done — Streamlit Cloud installs `requirements.txt` automatically.

**Tip:** YOLO `.pt` files can be large. If your repo/model exceeds
GitHub's normal size limits, use [Git LFS](https://git-lfs.com/) or load
weights from a URL (e.g. Hugging Face Hub / cloud storage) inside
`detector.py` instead of a local path.

## How the Ensemble Works

1. Both models run inference independently on the same frame.
2. Each model's boxes are normalized to `[0, 1]` coordinates.
3. `ensemble.py` runs **Weighted Box Fusion**, which — unlike NMS —
   averages overlapping boxes weighted by confidence rather than
   discarding one of them, typically producing tighter, more accurate
   boxes than either model alone.
4. Fused boxes are converted back to pixel coordinates and drawn on the
   original image.

## Requirements

See `requirements.txt`. Key dependencies:
- `streamlit`
- `ultralytics` (YOLOv8)
- `ensemble-boxes` (WBF implementation)
- `opencv-python-headless`
- `torch` / `torchvision`
