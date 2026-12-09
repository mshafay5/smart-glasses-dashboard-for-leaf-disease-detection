"""Start/reuse the local dashboard quietly, with errors kept in logs."""
from pathlib import Path
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent


def is_dashboard(url):
    try:
        with urlopen(url + '/api/health', timeout=1) as response:
            return json.load(response).get('application') == 'plantai-dashboard'
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    config = json.loads((ROOT / 'dashboard/config.json').read_text('utf-8'))
    url = f"http://127.0.0.1:{int(config['port'])}"
    if not is_dashboard(url):
        logs = ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        executable = ROOT / '.venv/Scripts/pythonw.exe'
        if not executable.exists():
            executable = Path(sys.executable)
        with (logs / 'dashboard-process.log').open('a', encoding='utf-8') as log:
            process = subprocess.Popen([str(executable), '-u', '-B', str(ROOT / 'src/dashboard_server.py')],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for _ in range(100):
            if is_dashboard(url):
                break
            if process.poll() is not None:
                raise RuntimeError('Dashboard could not start. See logs/dashboard-process.log.')
            time.sleep(.2)
        else:
            raise RuntimeError('Dashboard is taking longer to start. Check logs/dashboard-process.log.')
    if not args.no_open:
        webbrowser.open(url)
    if sys.stdout:
        print(url)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if sys.stderr:
            print(str(error), file=sys.stderr)
        if os.name == 'nt':
            ctypes.windll.user32.MessageBoxW(None, str(error), 'PlantAI dashboard', 0x10)
        raise SystemExit(1)
