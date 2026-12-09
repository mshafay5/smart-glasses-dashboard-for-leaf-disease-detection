"""Windows entry point for the local glasses receiver and plant dashboard."""
from pathlib import Path
import argparse
import json
import os
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RECEIVER = ROOT / 'src/Xiaomi Live Receiver'


def addresses():
    command = ('Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway } | '
               'ForEach-Object { [PSCustomObject]@{interface=$_.InterfaceAlias; address=$_.IPv4Address.IPAddress} } | ConvertTo-Json -Compress')
    try:
        result = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command],
                                capture_output=True, text=True, timeout=15,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
        values = json.loads(result.stdout)
        return [values] if isinstance(values, dict) else (values or [])
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def connection_instructions():
    print('Use the PC address on the same network as the glasses. VPN/Ethernet candidates may differ.')
    for item in addresses():
        print(f"  {item['interface']}: rtmp://{item['address']}:1935/live/glasses")
    print('Full address:    rtmp://<PC-IP>:1935/live/glasses')
    print('Separate fields: server rtmp://<PC-IP>:1935/live ; stream key glasses')
    print('PC dashboard:   http://127.0.0.1:8765/')
    print('Start transmission in the glasses app. Run this helper again after changing networks.')
    print('Use ipconfig if no candidate appears. Never enter 127.0.0.1 in the glasses app.')


def ensure_receiver():
    def listening():
        try:
            with socket.create_connection(('127.0.0.1', 1935), timeout=.3):
                return True
        except OSError:
            return False
    if listening():
        # A configured receiver may already be serving another viewer. Do not
        # stop or replace it. Troubleshooting covers port conflicts.
        return
    executable = RECEIVER / 'server/mediamtx.exe'
    if not executable.is_file():
        raise RuntimeError('MediaMTX is missing. Run Setup Windows.cmd first.')
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    with (logs / 'receiver.log').open('ab') as output:
        process = subprocess.Popen([str(executable), str(RECEIVER / 'receiver.yml')],
                                   cwd=RECEIVER, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=output,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    for _ in range(50):
        if listening():
            return
        if process.poll() is not None:
            raise RuntimeError('Receiver failed to start. Check logs/receiver.log.')
        time.sleep(.1)
    process.terminate()
    raise RuntimeError('Receiver startup timed out. Check logs/receiver.log.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dashboard', 'links', 'probe', 'receiver'))
    args, extra = parser.parse_known_args()
    if args.mode == 'links':
        connection_instructions()
        return 0
    if os.name != 'nt':
        parser.error('This release supports Windows x64.')
    connection_instructions()
    if args.mode == 'receiver':
        return subprocess.call([str(RECEIVER / 'server/mediamtx.exe'), str(RECEIVER / 'receiver.yml'), *extra], cwd=RECEIVER)
    if args.mode == 'probe':
        ensure_receiver()
        return subprocess.call([sys.executable, str(RECEIVER / 'xiaomi_opencv.py'),
                                '--url', 'rtsp://127.0.0.1:8554/live/glasses',
                                *(extra or ['--probe-seconds', '15'])], cwd=ROOT)
    return subprocess.call([sys.executable, str(ROOT / 'src/dashboard_server.py'), *extra], cwd=ROOT)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Viewer stopped. The local receiver may still be running.')
    except Exception as exc:
        print(f'Startup failed: {exc}', file=sys.stderr)
        raise SystemExit(1)
