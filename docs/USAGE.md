# Using the dashboard

## One plant at a time

1. Start the receiver/dashboard and the glasses' livestream.
2. Wait for **Stream connected** and for the model to be ready. Select **New inspection** and enter the number of plants.
3. Hold the plant's top QR code steady, squarely in view. Two fresh matching reads register its exact text as the plant ID.
4. After registration, look slowly down the plant. The **Latest analyzed frame** panel appears and YOLO begins classifying visible leaves.
5. Select **Finish scan** after inspecting the whole plant. The button becomes available once usable leaf observations have been collected.
6. The completed plant appears in the greenhouse with its ID and estimated unhealthy percentage. The analyzed panel disappears and inference pauses.
7. Move to the next plant and scan its QR to resume detection.

The bottom QR is not needed for this protocol. Seeing a different QR while a scan is active does not switch plants. Use a distinct QR payload for every plant in an inspection. A completed plant's QR is not treated as a new plant within that same inspection.

The raw live camera and QR reader continue between plants. The loaded model stays ready, but no leaf inference runs until a plant scan becomes active. This also avoids accumulating leaf observations while walking between plants.

## What the screen means

| Element | Meaning |
| --- | --- |
| Live glasses view | Latest available camera preview |
| Latest analyzed frame | The exact image YOLO analyzed, with leaf outlines |
| Frame age | Approximate time since that analyzed image reached the PC, including inference delay |
| Solid green outline | A leaf classified as healthy |
| Dashed red outline | A leaf classified as unhealthy |
| Grey plant circle | Waiting for a scan/result |
| Dashed ring and Scanning | Plant currently being inspected |
| Checkmark | Completed scan |
| Incomplete marker | Interrupted scan or insufficient observations |
| Selected plant treatment | The plant whose saved leaf details are open |

The two camera panels can show different moments. Old detections are never drawn over a newer raw frame. Stale analyzed images are hidden. Detection boxes intentionally show no class text or confidence scores; thresholds are configured in the background.

The greenhouse shows **scan order**, not measured positions or a physical map of the greenhouse.

## Plant percentage and color

The saved percentage is:

```text
100 × unhealthy retained tracks / (healthy retained tracks + unhealthy retained tracks)
```

Plant fill interpolates from green at 0%, through yellow at 30%, to red at 60%; higher percentages remain red. The circle's workflow marker is separate from this fill.

A retained track requires repeated, sufficiently consistent classifications. These counts are estimated observations. A leaf can be missed, or counted again after substantial movement or occlusion. This is not an exact count of all physical leaves. No accepted detections does not mean the plant is healthy, and a scan without usable observations cannot be finished as a healthy result.

The provided model identifies synthetic leaf appearance and simulated damage. The percentage does not diagnose a biological disease or identify its cause. See the [model card](MODEL_CARD.md).

## Review and rescan

Select a completed plant to see its retained leaf crops, grouped into healthy and unhealthy. **Past inspections** opens saved sessions. Starting a new inspection preserves prior sessions.

**Reset this plant** clears that plant's result in the current inspection so it can be scanned again. Read the confirmation before resetting. The action can leave older crop files on disk; it is not a secure deletion operation.

Changing the detector or its thresholds does not recalculate past inspections. Their saved counts and images remain the results recorded at scan time.

## Interruption and recovery

If the video stream stops or becomes stale during a scan, that active scan must restart from its QR after reconnection. Completed plants remain saved. Restarting the dashboard also discards in-progress observations and requires the QR again.

When **Finish scan** is selected, the panel hides while the result saves. If saving fails, the application reports the failure and can restore the active view; do not assume the plant completed without its checkmark.

If the model fails to load, the camera can still be visible, but new inspections are unavailable. Resolve the model error before restarting the dashboard. [Troubleshooting](TROUBLESHOOTING.md) explains where to look.

## Local storage

Records are stored under `data/Dashboard/`. `current.json` is the authoritative catalog; each session also has a readable `session.json` mirror and JPEG leaf crops. QR payloads are stored as data and never used as filesystem paths.

Back up the entire directory to retain a complete inspection history. The dashboard does not upload results or record the full video stream.
