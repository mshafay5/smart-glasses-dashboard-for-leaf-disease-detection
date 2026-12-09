# Architecture

## Data flow

```mermaid
flowchart TD
    App[Glasses companion app starts transmission] --> Glasses[Glasses camera]
    Glasses -->|RTMP TCP 1935 over LAN| Receiver[MediaMTX]
    Receiver -->|RTSP on loopback TCP 8554| Reader[LatestFrameReader]
    Reader --> Preview[Raw preview worker]
    Reader --> QR[QR worker]
    Reader --> Analysis[Single inference worker]
    QR --> Manager[ScanManager]
    Manager -->|Active scan context| Analysis
    Analysis -->|Classified detections| Manager
    Preview --> HTTP[Local HTTP server on 8765]
    Analysis -->|Exact analyzed frame| HTTP
    Manager --> HTTP
    Manager -->|Finish commits result| Store[data/Dashboard]
    HTTP --> Browser[HTML CSS JavaScript dashboard]
```

The receiver accepts the camera stream. The Python reader uses a local RTSP connection so the glasses never need to address the dashboard's HTTP server. Each worker reads the latest frame rather than building an ever-growing inference queue.

## Independent workers

`DashboardRuntime` owns three workers:

- **Preview:** publishes a JPEG camera preview and monitors freshness/connection state.
- **QR:** decodes fresh frames independently of inference and sends observations to `ScanManager`.
- **Analysis:** loads the detector once, waits until a plant scan is active, classifies a frame, then overlays boxes on that exact frame.

Inference pauses when no plant is active. The raw camera and QR worker keep running. Finishing, resetting, replacing, or interrupting a scan changes its generation/context. An in-flight result from the old context is rejected before it can become another plant's evidence. Cached analyzed frames are also checked against the current active context.

The analyzed MJPEG stream is detached by the frontend between plants. Its visibility follows the active scan, not merely the existence of a camera feed.

## Session and evidence state

The default protocol uses manual completion:

```mermaid
stateDiagram-v2
    [*] --> AwaitingQR: New inspection
    AwaitingQR --> Scanning: Two fresh matching QR reads
    Scanning --> AwaitingQR: Finish scan, more plants remain
    Scanning --> Complete: Finish last plant
    Scanning --> Interrupted: Stream or analysis unavailable
    Interrupted --> AwaitingQR: Reconnect
```

The two class IDs are validated when the model loads. Detections are clipped to image bounds, and malformed boxes are rejected. Tracks associate nearby boxes using overlap and appearance. Retaining a track requires repeated observations and sufficiently consistent weighted class evidence; missing class evidence does not become a healthy classification.

The tracker is an estimate, not persistent physical leaf identification. The QR is an identity boundary for the scan. It does not create a plant-shaped region of interest, so other visible plants can contribute detections.

## Persistence

`data/Dashboard/current.json` is the authoritative catalog. Atomic replacement protects each metadata transition. Each session has a best-effort `session.json` mirror. Leaf crops are written before the completed result is committed; a failed commit does not publish a completed plant.

In-progress observations are intentionally discarded after loss of connection or service restart. Previously completed scans remain available. Resetting a result may leave unreferenced crop files on disk. A detector change does not reprocess saved history.

## Browser interface

The standard-library HTTP server binds to `127.0.0.1`. The frontend polls state and consumes MJPEG frames. No Node.js server, cloud model, external CDN, or API credential is required for inspection.

| Route | Purpose |
| --- | --- |
| `GET /api/health` | Local application identity |
| `GET /api/state` | Current session, workflow and stream/analyzer state |
| `GET /api/sessions/<id>` | Saved session |
| `GET /api/plants?session=<id>&slot=<n>` | Plant result and crop references |
| `POST /api/sessions` | Create an inspection |
| `POST /api/plants/finish` | Finish the exact active scan using its token |
| `POST /api/plants/reset` | Reset a plant in the current session |
| `GET /stream/raw` | Raw camera MJPEG preview |
| `GET /stream/analyzed` | Eligible analyzed MJPEG frames during scanning |
| `GET /crops/<session>/<scan>/<file>.jpg` | Saved generated leaf crop |

Writes require local Host/origin checks and the dashboard request header. Static file and crop paths are constrained to their directories. QR payloads are displayed as text and are not executed or used as paths. These controls support the local deployment; they do not replace authentication for an internet-facing service.

## Background configuration

Edit `dashboard/config.json`, then restart the service. Typical settings include:

| Setting | Meaning |
| --- | --- |
| `stream_url` | Local receiver read URL; normally `rtsp://127.0.0.1:8554/live/glasses` |
| `port` | Loopback dashboard HTTP port |
| `completion_mode` | `manual` for the supported QR/start and button/finish workflow |
| `preview_fps` | Camera JPEG preview encoding rate |
| `fresh_frame_seconds` | Maximum fresh camera age |
| `analysis_display_seconds` | Maximum eligible analyzed-frame age |
| `model.weights` | Local checkpoint path |
| `model.device` | Installed inference mode, `cpu` or `cuda` |
| `model.imgsz` | Detector input size, a multiple of 32 |
| `model.confidence` / `model.iou` | Detector filtering settings |
| `model.precision` | `fp32`, or supported CUDA `fp16` |

Changing `preview_fps` does not change the camera's recording frame rate or guarantee inference FPS. Thresholds and model settings are deliberately absent from the inspection screen.
