"""Start the API and the web interface with a single command:

    python run.py              # API on :8000, interface on :8501 (opens the browser)

Ctrl+C stops both. Ports: API_PORT / UI_PORT environment variables. Pass --no-browser to skip opening it.
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = os.environ.get("API_PORT", "8000")
UI_PORT = os.environ.get("UI_PORT", "8501")
# first start of a deployment downloads the models (~450 MB) before the API answers
API_START_TIMEOUT = float(os.environ.get("API_START_TIMEOUT", "900"))


def wait_for_api(url: str, api: subprocess.Popen, timeout: float = API_START_TIMEOUT) -> None:
    """Loading (or downloading) the transformer can take a while: poll /health until the API answers."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if api.poll() is not None:
            sys.exit("The API stopped while starting (see the messages above).")
        try:
            urllib.request.urlopen(f"{url}/health", timeout=2)
            return
        except OSError:
            time.sleep(1)
    sys.exit(f"The API did not answer at {url} within {timeout:.0f}s.")


def main() -> None:
    api_url = f"http://{API_HOST}:{API_PORT}"
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--app-dir", str(ROOT / "src"),
                            "--host", API_HOST, "--port", API_PORT], cwd=ROOT)
    ui = None
    try:
        print(f"Starting the API on {api_url} ...", flush=True)
        wait_for_api(api_url, api)
        print(f"API ready. Interface: http://localhost:{UI_PORT}   (Ctrl+C to stop both)", flush=True)
        ui_args = [sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "ui.py"),
                   "--server.port", UI_PORT, "--browser.gatherUsageStats", "false"]
        if "--no-browser" in sys.argv:
            ui_args += ["--server.headless", "true"]
        ui = subprocess.Popen(ui_args, cwd=ROOT, env={**os.environ, "API_URL": api_url})
        while api.poll() is None and ui.poll() is None:  # stop everything if either one dies
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for process in (ui, api):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        print("Stopped.")


if __name__ == "__main__":
    main()
