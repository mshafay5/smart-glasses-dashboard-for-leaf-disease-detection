# Smart Glasses Dashboard for Leaf Disease Detection

A local Windows dashboard that associates a plant's QR code with live leaf observations from smart glasses. The included custom YOLO26s model detects two classes: **healthy** and **unhealthy**. Results, plant IDs, and selected leaf crops stay on the receiving PC.

**This release is a demonstration using artificial plants with simulated damage.** The model was deliberately overfit to the same images used for training and evaluation. It has not been validated as a disease diagnostic tool or as a general detector for new plants. Read the [model card](docs/MODEL_CARD.md) before interpreting its results.

## Video demonstration

Press play below to watch the full walkthrough (about 5.5 MB).

https://github.com/user-attachments/assets/f3f090a6-cf0f-402c-af45-722e7ecfbdd4

[Download the original demo recording](https://github.com/mshafay5/smart-glasses-dashboard-for-leaf-disease-detection/releases/download/v1.0.0/DemoVideo.mp4) (MP4, about 178 MB).

This 1 minute 38 second walkthrough shows the live camera, plant registration, leaf detection, and plant results in an earlier dashboard build recorded on 24 September 2026. The recording retains the original demonstration branding; the current public release uses generic branding and starts detection after QR registration. It illustrates the workflow, not the accuracy or performance of the released model.

## What it does

- Shows the live glasses camera and reads plant QR codes.
- Starts YOLO inference only after a plant QR registers.
- Shows solid green healthy boxes and dashed red unhealthy boxes, without labels or confidence scores.
- Saves the plant's estimated unhealthy percentage and representative leaf crops when **Finish scan** is selected.
- Pauses inference and hides the analyzed panel between plants, while keeping the camera available for the next QR.
- Keeps past inspections on the PC and lets you inspect each completed plant's leaf crops.

```mermaid
flowchart LR
    G[Glasses + companion app] -->|RTMP over local network| R[MediaMTX on Windows PC]
    R -->|Local RTSP| C[Camera and QR reader]
    C -->|Registered plant| Y[Custom YOLO26s]
    C --> D[Local browser dashboard]
    Y --> D
    D -->|Finish scan| S[Local plant results and crops]
```

## Quick start on Windows

1. Install **64-bit Python 3.12** from [python.org](https://www.python.org/downloads/windows/), including the Python launcher. NVIDIA users should have a current driver for their GPU.
2. Download this repository using **Code → Download ZIP** and extract it, or clone it:

   ```powershell
   git clone https://github.com/mshafay5/smart-glasses-dashboard-for-leaf-disease-detection.git
   cd smart-glasses-dashboard-for-leaf-disease-detection
   ```

3. Run **Setup Windows.cmd**. It creates a local Python environment, installs the runtime, obtains the receiver, and checks the included model. Initial setup needs internet access.
4. Connect the PC and compatible glasses to a network that allows them to reach each other. Run **Show Stream Link.cmd** and select the address for that network.
5. Run **Start Dashboard.cmd**. In the glasses' companion app, enter the displayed Custom RTMP address and start streaming:

   ```text
   rtmp://<PC-IP>:1935/live/glasses
   ```

6. Open [http://127.0.0.1:8765](http://127.0.0.1:8765), wait for the stream and model, and select **New inspection**.
7. Scan the plant QR, look slowly down the plant, then select **Finish scan**. Repeat for the next plant.

Detailed instructions: [Windows setup](docs/WINDOWS_SETUP.md) · [Using the dashboard](docs/USAGE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md).

## Hardware and glasses compatibility

| Component | Support in this release |
| --- | --- |
| Operating system | Windows x64; the installation path is built around Python 3.12 |
| Inference | NVIDIA CUDA or CPU; speed depends on the receiving PC |
| Camera source | A single compatible Custom RTMP stream per receiving PC |
| Tested workflow | Xiaomi glasses streaming through their companion app |
| Other glasses | Must provide compatible RTMP video; each different model needs a live compatibility check |
| Dashboard viewer | A browser on the receiving PC; an attached external display can show the same browser |

The development system used an RTX 5070 Laptop GPU with 8 GB VRAM, 32 GB RAM, and a Core Ultra 9 275HX. That is a reference configuration, not a minimum requirement or a performance promise. CPU operation is available but may not meet a real-time target. Camera streaming still starts in the glasses' app; this project does not replace device pairing or firmware controls.

## Included model and private data

The trained checkpoint is included at [`models/leaf-health/best.pt`](models/leaf-health/best.pt). Its checksum and distribution metadata are in [`models/leaf-health/manifest.json`](models/leaf-health/manifest.json).

The training videos, extracted frames, annotations, inspection records, and private workspace files are **not included**. The separately provided demonstration recording above is published to show the dashboard workflow. Users do not need the training files to run the included model. Exact reproduction of its training requires the original private data, which this repository does not provide.

Runtime output belongs in the ignored `data/` and `logs/` directories. Back up `data/Dashboard/` to preserve inspections. Do not commit your own captures or credentials when contributing.

## Documentation

| Guide | Contents |
| --- | --- |
| [Windows setup](docs/WINDOWS_SETUP.md) | Installation, CPU/GPU selection, network setup, and moving to another PC |
| [Usage](docs/USAGE.md) | QR protocol, Finish scan, health colors, crops, history, and recovery |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | No stream, QR failures, model startup, low FPS, and saved results |
| [Architecture](docs/ARCHITECTURE.md) | Workers, data flow, HTTP endpoints, configuration, and persistence |
| [Model card](docs/MODEL_CARD.md) | Training provenance, evaluation limitations, intended use, and replacement models |
| [Development](docs/DEVELOPMENT.md) | Tests, source layout, configuration changes, and the optional training script |
| [Release validation](docs/VALIDATION.md) | Checks performed and hardware validation still needed |
| [Contributing](CONTRIBUTING.md) | Changes, validation, and issue reports |
| [Security](SECURITY.md) | Local-network deployment and handling private information |

The application runs on the receiving PC. Publishing its source on GitHub does not expose the live camera or turn the repository into a hosted inference service.

## License and attribution

The project is distributed under **AGPL-3.0**; see [LICENSE](LICENSE). The detector uses [Ultralytics](https://github.com/ultralytics/ultralytics), whose licensing applies to its code and models. MediaMTX and other dependencies retain their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md). The public application uses generic branding and does not include partner logo assets. The demo video retains the branding visible in the original recording.

Repository maintainer: [mshafay5](https://github.com/mshafay5).
