# Troubleshooting

Start with the dashboard message and the launcher's output. The Python service writes `logs/dashboard.log` and `logs/dashboard-process.log`. Logs can contain local paths and plant identifiers; remove private details before attaching them to a public issue.

## No live camera

1. Run **Show Stream Link.cmd** again. Use the full address for the PC's current network.
2. Check the WLAN network shown for the glasses themselves. A connected tablet does not prove the glasses joined that network.
3. Start **Start Dashboard.cmd** before starting Custom RTMP in the glasses app.
4. Confirm the address includes `rtmp://`, port `1935`, and `/live/glasses`. If separate fields are shown, the stream key is `glasses`.
5. Check Windows Firewall allows the receiver's incoming TCP connection on your trusted network.
6. Check whether the access point or hotspot isolates clients. Try another local network with client communication enabled.

The app's active timer or glasses indicator light is not proof that packets reached this PC. **Stream connected** on the dashboard is the relevant check.

An old receiver or another application may already own port 1935. Inspect the process before stopping it; do not terminate unrelated processes or disable network security. A fresh repository copy must not be assumed to replace a previously running dashboard on the same port.

## Camera works, but the detection panel is absent

This is expected while waiting for a QR and after **Finish scan**. Start an inspection and register a plant. YOLO only runs during that active scan.

If the dashboard says **Leaf analysis is unavailable**, inspect the model startup error in the logs. A stream can work even if PyTorch or the detector failed to initialize.

## QR does not register

- Start a new inspection if the previous one is complete.
- Show one QR at a time and hold it steady for a few seconds. It should occupy enough of the image to read its modules clearly.
- Reduce glare, avoid a steep angle, and allow the camera to focus. Ensure the camera is seeing the code, rather than only a tablet preview of the scene.
- Use the whole marker with its surrounding white border visible.
- If the same plant was already completed, use the next plant's distinct code or explicitly reset the existing result.
- Finish the current active scan before attempting to register a different plant.

After a connection interruption, scan the interrupted plant's QR again. QR registration requires fresh frames and more than one matching read, so a frozen last camera image is insufficient.

## Model or dependency startup fails

| Symptom | Action |
| --- | --- |
| Python or launcher missing | Install Python 3.12 x64, including pip and the launcher; reopen the terminal and rerun setup |
| Missing `torch`, `ultralytics`, or `cv2` | Run setup from this repository and use its `.venv`; another Python environment may not contain the runtime |
| CUDA unavailable | Check GPU/driver compatibility or select CPU mode through setup; changing the stream URL cannot fix this |
| Missing or invalid `best.pt` | Restore the bundled checkpoint and check it against `models/leaf-health/manifest.json` |
| Wrong classes | The adapter requires exactly class 0 `healthy` and class 1 `unhealthy`, using a normal detection model |
| Windows blocks a DLL or executable | Inspect Windows Security's stated reason and verify the file came from the documented source; follow your device administrator's policy |
| GPU out of memory | Close other GPU workloads; reduce input size in the background configuration or use CPU mode |

Do not replace the bundled `.pt` with an untrusted downloaded checkpoint. Loading PyTorch checkpoints can execute code. A checksum verifies a particular file's identity; it does not make an unknown model safe.

After fixing a model error, restart the dashboard service. Reopening the browser alone does not reload the Python model. The quiet launcher reuses an already running dashboard; stop that existing service before expecting modified configuration to apply.

## Detection is slow or inaccurate

CPU inference can be substantially slower than a supported NVIDIA GPU. The input stream may also lag independently of inference. Compare the raw camera with **Latest analyzed frame** and its age; do not infer FPS from the glasses app's configured camera frame rate.

Move slowly, keep the target plant large enough in view, and avoid motion blur. The model was trained on a small, specific set of artificial plants. Different leaves, lighting, camera optics, backgrounds, or real disease symptoms can produce poor results even when performance is fast.

Repeated views of the same leaf after occlusion can create duplicate tracks. Neighboring plants can also produce detections. The QR associates the active scan with a plant ID; it does not segment the whole target plant or exclude neighboring vines automatically. Keep other plants out of the view where practical.

## Finish scan remains disabled

The button needs an active registered plant, a working stream/model, and repeated usable leaf classifications. Keep the plant in view until clear observations have accumulated. Empty frames are not treated as healthy evidence.

## Saved records do not load

Back up `data/Dashboard/` before attempting repairs. A corrupt authoritative catalog causes startup to fail instead of silently replacing history. Preserve the original files and collect the error message; do not create an empty catalog over your records.

For an issue report, include Windows version, Python version, GPU and driver, glasses model, the operation that failed, and a redacted error excerpt. Do not post Wi-Fi passwords, tokens, private capture files, or complete inspection catalogs.
