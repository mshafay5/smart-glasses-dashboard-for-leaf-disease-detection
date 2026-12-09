# Windows installation

Use these steps on each receiving PC. Copying a Python virtual environment from a different computer is not supported; install a fresh environment from the repository instead.

## Before starting

- Use 64-bit Windows and **Python 3.12 x64**, with the Python launcher and pip installed. Download Python from [python.org](https://www.python.org/downloads/windows/).
- Keep the extracted repository in a writable local folder. Avoid editing or synchronizing it during installation.
- Allow several GB of free space for Python packages. GPU packages are much larger than the bundled model.
- For CUDA, install the NVIDIA driver appropriate to the GPU. The Python setup installs a PyTorch runtime; installing an unrelated CUDA toolkit is not a substitute for a supported driver.
- Have internet access for the first installation. Dashboard inspection uses local inference after setup.

The exact dependencies are pinned in the repository's requirements files. The project targets Python 3.12; the older demonstration's Python 3.13 setup instructions do not apply to this release.

## Install

Download and extract the repository ZIP, or clone the repository with Git. Run **Setup Windows.cmd** from its root folder. Read its output and wait for successful verification before starting the dashboard.

Setup creates `.venv`, installs the required Python packages, downloads the pinned Windows receiver, verifies the bundled model, and runs a local blank-frame inference check. It selects CUDA when `nvidia-smi` reports an NVIDIA GPU; otherwise it explicitly selects CPU. A failed CUDA installation or device check stops setup with an error instead of silently switching modes. Model settings are stored in `dashboard/config.json`; no machine-specific Wi-Fi IP belongs in that file.

To choose a mode explicitly, run one of these commands in PowerShell from the repository folder:

```powershell
# Default selection.
& '.\Setup Windows.cmd'

# CPU, including PCs without a supported NVIDIA GPU.
& '.\Setup Windows.cmd' --device cpu

# CUDA; requires a supported NVIDIA GPU and driver.
& '.\Setup Windows.cmd' --device cuda
```

The pinned runtime is PyTorch 2.14.0 with torchvision 0.29.0, using the official CPU or CUDA 13.0 wheel index, plus Ultralytics 8.4.160, OpenCV 5.0.0.93, NumPy 2.4.6, and Pillow 12.3.0. CUDA mode needs a driver compatible with CUDA 13.0. If the GPU or driver cannot run that build, update from NVIDIA's official source or explicitly use CPU mode. Setup does not change Windows security protections.

After installation, verification can be repeated without starting the camera:

```powershell
# Check packages, receiver and checkpoint identity without a model forward pass.
.\.venv\Scripts\python.exe .\verify_install.py --skip-inference

# Also load the model and run one blank-frame prediction on the configured device.
.\.venv\Scripts\python.exe .\verify_install.py --inference
```

These checks establish installation readiness, not detection accuracy or glasses connectivity.

You do not need a GitHub account, an AI API key, or the private training dataset to run a downloaded copy. Your glasses may require their manufacturer's normal pairing or companion-app account.

## Connect the glasses

1. Connect the PC and glasses to the same local network or hotspot. Confirm the network shown for the glasses themselves, not only the tablet running their app.
2. Run **Show Stream Link.cmd**. If it lists several addresses, choose the adapter connected to the glasses' network; VPN and virtual-machine adapter addresses may be unrelated.
3. Run **Start Dashboard.cmd** to start the receiving service and dashboard.
4. Enter the complete address in the glasses app's Custom RTMP field:

   ```text
   rtmp://<PC-IP>:1935/live/glasses
   ```

   If the app separates server and stream key, use:

   | Field | Value |
   | --- | --- |
   | Server | `rtmp://<PC-IP>:1935/live` |
   | Stream key | `glasses` |

5. Start the livestream in the glasses app. Open [http://127.0.0.1:8765](http://127.0.0.1:8765) on the PC.
6. Wait for **Stream connected** and model preparation. Start an inspection and scan a plant QR.

Do not enter `127.0.0.1` in the glasses app: it refers to the glasses' own device, not the receiving PC. An IP and port alone are also insufficient; include `rtmp://` and `/live/glasses`.

Every network change can change the PC's IP. Run **Show Stream Link.cmd** again and update the glasses app. The PC browser address and the dashboard's internal `rtsp://127.0.0.1:8554/live/glasses` source stay the same.

## Windows Firewall and network isolation

The glasses must reach TCP port **1935** on the PC. Permit the receiver on the trusted local network through Windows Firewall when needed. Keep any allowance limited to the receiver and local network; do not disable the firewall. Setup does not turn the dashboard into an internet service.

Hotel, event, university, and guest Wi-Fi may isolate clients even when the network names match. A personal hotspot can help, but it must allow connected clients to communicate. Check the hotspot's connected devices and confirm the glasses appear. An active timer in the companion app alone does not prove the PC is receiving video.

The browser dashboard binds to loopback. Opening `http://<PC-IP>:8765` on a tablet is not supported by this release. Use a browser or attached display on the PC.

## Foreground operation and configuration changes

For development or troubleshooting, run the dashboard in a terminal so **Ctrl+C** stops its Python service:

```powershell
.\.venv\Scripts\python.exe .\run.py dashboard --open
```

Use this instead of the quiet launcher when no dashboard is already running on port 8765. A background receiver may remain available after the dashboard stops. The quiet launcher normally reuses an existing dashboard; editing configuration and reopening the browser will not restart that process.

To print candidate stream links or probe the received video from a terminal:

```powershell
.\.venv\Scripts\python.exe .\run.py links
.\.venv\Scripts\python.exe .\run.py probe --probe-seconds 15
```

The probe checks incoming frames. It does not start camera transmission on the glasses.

## First inspection acceptance check

Use one known plant before a demonstration:

1. Confirm that the live camera updates as the wearer moves.
2. Start an inspection and hold one QR squarely in view until its ID appears.
3. Confirm that the analyzed panel appears only after registration.
4. Show both kinds of demo leaves and allow several observations of each.
5. Select **Finish scan** and confirm the detection panel disappears.
6. Select the completed plant and check that saved leaf crops open.
7. Register a different plant and confirm detection resumes.

Automated tests cannot verify a new glasses model, camera focus, Wi-Fi reachability, or its firmware. Perform this live check on every new hardware combination. A clean install on a second physical PC remains a separate check from testing on the development machine.

## Move an installation or its results

On a new PC, install a fresh repository copy and run setup. Configure the new glasses' RTMP target using that PC's current address. Reusing a trained model does not require retraining for the computer itself; a new camera or scene can still change its detection quality.

To transfer inspections, stop the dashboard and back up the entire `data/Dashboard/` folder, including `current.json` and all crop subdirectories. Keep a copy of the destination's existing data before restoring anything. The repository does not merge two independent inspection catalogs automatically.
