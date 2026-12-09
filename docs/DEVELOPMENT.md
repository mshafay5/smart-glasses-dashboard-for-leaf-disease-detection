# Development

## Repository scope

This release contains the local inspection dashboard, receiver integration, trained two-class model, tests, and the original overfit training implementation. The original video collection and annotation UI are not part of the supported public dashboard workflow. Private datasets, previous inspection records, model experiments, local environments, and credentials are excluded.

| Location | Responsibility |
| --- | --- |
| `dashboard/web/` | Browser UI and local assets |
| `dashboard/config.json` | Background runtime configuration |
| `src/dashboard_server.py` | Runtime workers, local HTTP server and stream rendering |
| `src/dashboard_state.py` | QR registration boundaries, tracking estimates and persistence |
| `src/dashboard_detector.py` | Detector adapter dispatch |
| `src/yolo_leaf_detector.py` | Local trained YOLO inference and class validation |
| `src/qr_registration.py` | QR decoding |
| `models/leaf-health/` | Published checkpoint and its artifact metadata |
| `tests/` | Automated behavioral tests |
| `train_yolo_overfit.py` | Original intentional same-image training experiment |
| `data/`, `logs/` | Local generated records; ignored by Git |

## Run checks

From a completed setup, use the repository's interpreter:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe .\verify_install.py --skip-inference
.\.venv\Scripts\python.exe .\verify_install.py --inference
```

The test suite uses temporary storage and synthetic or injected observations. It checks scan lifecycle transitions, QR freshness, model output handling, interrupted scans, persistence, and HTTP boundaries without requiring a glasses connection. Test results are not model accuracy measurements.

The Windows CI workflow runs the portable checks. A successful CI run cannot establish Wi-Fi connectivity, camera compatibility, GPU performance, or live QR readability. Use the acceptance steps in [Windows setup](WINDOWS_SETUP.md) for those checks.

When changing the frontend, check both states: only the camera while awaiting a QR, then camera plus analysis during an active scan. Verify that **Finish scan** disconnects the analyzed image and that the next QR starts a fresh view. Never populate production inspection records with fabricated QA results.

## Configuration and local changes

Thresholds, input size and device choices live in `dashboard/config.json`. Restart the Python service after changing it. Browser refresh only reloads frontend files. The quiet launcher may reuse an existing service on the configured port.

Retain the defaults that keep HTTP and stream readers on loopback. A public server would need an explicit authentication and deployment design; changing the HTTP bind address alone is insufficient.

## Original training experiment

The supplied script intentionally uses one image set for every split. It preserves the experiment used to create the demo checkpoint; use a separate, appropriately split training procedure for claims about new plants.

The input is the original annotation-store format: a directory containing `dataset.json`, `annotations.json`, and their referenced images. It is **not** an arbitrary YOLO `data.yaml`. The script validates the catalog, copies reviewed images into a new run, exports normalized boxes, and leaves original annotations unchanged. Draft and skipped frames are excluded.

The public script defaults to `data/Annotation` for input and `data/YOLO Overfit` for output. Both are ignored local data locations. Neither directory is populated with the private training set in this release; supply your own data or pass explicit paths as below.

With your own compatible private annotation directory, prepare a run without loading a model:

```powershell
.\.venv\Scripts\python.exe .\train_yolo_overfit.py `
  --source "D:\PrivatePlantData\Annotation" `
  --output-root "D:\PrivatePlantRuns" `
  --prepare-only
```

To train the same experiment design on that data:

```powershell
.\.venv\Scripts\python.exe .\train_yolo_overfit.py `
  --source "D:\PrivatePlantData\Annotation" `
  --output-root "D:\PrivatePlantRuns" `
  --model yolo26s.pt --epochs 100 --batch 8 --imgsz 640 --device 0
```

`--device 0` selects the first CUDA GPU; use `--device cpu` for a CPU experiment. Training may download official base-model weights that are not needed for dashboard inference. It creates a unique run directory with dataset copies, annotation snapshots, training arguments, checkpoints, plots, and explicitly labeled same-image evaluation metrics. Optional external logging integrations are disabled by the script.

Keep the source and output directories private and outside the public repository. Run directories can contain full images, labels, absolute paths, and source-video provenance. Do not upload them as issue attachments or add them to Git.

Exact reproduction of the published checkpoint is unavailable without the original private dataset. The model card reports the original run's settings and limitations instead of implying that public code alone reproduces its metrics.

## Contribution validation

Before a pull request, run relevant tests, describe observed behavior, and state whether you performed a real glasses check. Include operating system, Python/runtime versions, and GPU where relevant. Use generated fixtures or media you have permission to publish. Do not submit partner logos, private captures, annotation exports, or credentials.
