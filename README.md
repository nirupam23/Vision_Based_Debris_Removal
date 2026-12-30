# Vision-Based Relative Navigation for Active Debris Removal


Each task has its own folder with a written explanation (`.md`, `.docx` and `.pdf`), the code for that task, and its results, figures and video.

| Folder | Brief section | What is inside |
|---|---|---|
| `Detection/` | Detection | classical and YOLO detectors, held-out evaluation, detection figures, trained model, test predictions; `PIPELINE_V2.md`: the improved detector (5-fold ensemble, no rotation augmentation, flip TTA, box calibration) |
| `Tracking/` | Tracking | KLT feature tracker started from the detector, SuperPoint + LightGlue cross-check and recovery, plots, stress test, `video/tracking.mp4` |
| `test_predictions.json` | Detection | **submission file** (COCO results format, starter notebook Section 8) |
| `Colab_Run_All.ipynb`, `COLAB_GUIDE.md` | all | run everything on a Google Colab T4 GPU, step by step |
| `run_all.py`, `run_and_view_all.ipynb` | all | run everything on your own computer |

## Results in brief

- **Detection:** On 120 held-out images degraded to match the test set, the fine-tuned YOLOv8n reaches mean IoU 0.68, a 90.0 % detection rate (IoU ≥ 0.5) and an 18 px median centroid error. The classical pipeline reaches 0.57, 69.2 % and 21 px.
- **Tracking:** All 300 frames tracked with no re-initialisation. Rotation was 0.6 deg per frame, consistent between the 2D and two 3D estimates. KLT alone fails beyond about 3-6 deg of rotation between frames, but not at high noise. With LightGlue as the recovery step, the detector was never needed again, up to 25 deg between frames. LightGlue also held up under the lighting change where ORB lost up to 75 % of its matches.

## Running on Google Colab (GPU)

Open `Colab_Run_All.ipynb` in Colab with a T4 GPU. `COLAB_GUIDE.md` has the step-by-step instructions. On the GPU:

- **YOLO11s** is trained at the full 1024 px, which takes about 1 hour.
- **SuperPoint + LightGlue** matching is added to the tracker.

## Setup on your own computer

Python 3.9 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install ultralytics           # only needed for the YOLO detector
```

The data folder (`data_pack/`, the one the starter notebook extracts, containing `camera.json`, `detection/` and `tracking/`) is found automatically if it sits next to this folder or at the path in `config.py`. Otherwise:

```bash
set CV_DATA_ROOT=C:\path\to\data_pack
```

## Running

From this folder:

```bash
python run_all.py              # everything; YOLO is evaluated with the trained model in Detection/weights
python run_all.py --quick      # faster: skips the parameter search and the tracking stress test
python run_all.py --train-yolo # also retrains YOLO (GPU: YOLO11s at 1024 px; CPU: YOLOv8n at 512 px)
```

Or run the steps one by one:

```bash
python Detection/scripts/analyze_dataset.py
python Detection/scripts/run_detection.py --tune-mode learned --tune-configs 16 --tune-images 120
python Detection/scripts/train_yolo.py --skip-train                     # or train: --preset gpu / --preset cpu
python Detection/scripts/train_yolo_v2.py --device 0                    # optional: detector v2 (GPU, ~50 min on a T4)
python Detection/scripts/compare_detectors.py                           # best of classical / v1 / v2 -> test_predictions.json
python Detection/scripts/visualize_yolo_val.py
python Detection/scripts/benchmark_t4.py                               # speed of every part
python Tracking/code/run_tracking.py --video                    # add --deep superpoint for LightGlue
python Tracking/code/tracking_stress.py
```

`run_and_view_all.ipynb` runs the same steps and shows every figure.

Approximate run times on a 2-core laptop CPU:

| Step | Time |
|---|---|
| Classical detector, with tuning | about 15 min |
| YOLO evaluation | about 5 min |
| Tracking | about 1 min |
| Tracking stress test | about 3 min |
| YOLO training | 1.7 h on that CPU; much faster on a GPU |

## Dependencies

numpy, opencv-python, scikit-learn, joblib, matplotlib; ultralytics (PyTorch) for YOLO; LightGlue (`pip install git+https://github.com/cvg/LightGlue.git`) for the learned feature matching in Tracking.

## Notes and assumptions

- **Centroid error** is the distance between the predicted and ground-truth box centres, because the labels contain boxes only.
- **Detection rate** is the fraction of images with IoU ≥ 0.5.
- **Validation:** 20 % of the training images are held out (seed 42) and never used for training or tuning. Their degraded copies use a degradation fitted to the real test images.
- **Tracking:** the frame rate of the sequence is not given, so motion is reported per frame. Lens distortion is neglected, as the starter notebook allows.
- **Not included:** the YOLO training run folder (`Detection/yolo_run/`, about 450 MB of generated images and checkpoints) is not included, because it can be rebuilt with `train_yolo.py`. The trained model is included in `Detection/weights/`.

## AI tool declaration

I used Claude (Anthropic) as an assistant while working on this assessment: for discussing the approach, drafting and debugging code, and drafting parts of the written explanations. I ran every experiment, checked the results against the output files, and made and can explain the design decisions.

## Data attribution

Detection images: SPARK 2022 dataset, Stream 1. Tracking images: SPARK 2024 dataset, Stream 2. Both are by CVI2, SnT, University of Luxembourg, licensed CC BY 4.0. Subsets were selected and modified by the assessment team (see `ATTRIBUTION.txt` in the data pack).
