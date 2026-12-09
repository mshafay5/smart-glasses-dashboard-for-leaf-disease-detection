# Release validation

Validated on **9 December 2026** on the development Windows x64 PC. A new,
project-local Python 3.12 virtual environment was created from the public
installer with `--device cpu`; the existing demonstration environment was not
modified. This is a clean-environment check on the same PC, not a test on a second
physical computer or another glasses model.

| Check | Result |
| --- | --- |
| Fresh CPU setup | Passed, including dependency installation and receiver download |
| `pip check` | No broken requirements |
| Model SHA-256 and size | Match `models/leaf-health/manifest.json` |
| OpenCV FFmpeg support | Available |
| PyTorch CPU kernel | Passed |
| MediaMTX version and checksum | Pinned v1.21.0 verified |
| Actual YOLO forward pass | Passed on an in-memory blank image |
| Automated unit tests | 128 passed in the fresh environment |
| JavaScript syntax | `node --check dashboard/web/app.js` passed |
| Model sanitization | Tensor state unchanged; private training paths removed |
| Original/released model comparison | Identical detections on a private local verification frame using CUDA; the frame was not exported |
| Publication inventory | No private dataset, recordings, crops, logs, credentials, or partner logos included |

The installed CPU environment used PyTorch `2.14.0+cpu`, torchvision
`0.29.0+cpu`, Ultralytics `8.4.160`, OpenCV `5.0.0.93`, NumPy `2.4.6`, and Pillow
`12.3.0`. The independent CUDA comparison used the previously working CUDA 13.0
environment. A fresh CUDA installation on another PC remains a separate check.

The unit suite covers QR decoding and registration, scan lifecycle, stale and
in-flight result rejection, receiver reconnection, state persistence, crop
storage, HTTP boundaries, model adapter validation, setup integrity, and private
training-data preparation. QR registration starts detection; finishing a scan
clears the analyzed view and pauses inference until the next registered plant.

These checks do not establish accuracy on real disease symptoms or unseen
plants, and a blank-frame forward pass is not an FPS benchmark. Perform the
[first-inspection acceptance check](WINDOWS_SETUP.md#first-inspection-acceptance-check)
on every new PC/glasses/network combination. The repository's **Windows checks**
workflow reports CI results separately for each published commit.
