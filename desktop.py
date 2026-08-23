"""Double-click local launcher: serves the simulator and opens the browser.

This is the entry point for the packaged Windows executable. It binds only to
127.0.0.1, writes campaign outputs under the user's home directory, and shuts
down when the console window is closed.
"""

from __future__ import annotations

import multiprocessing
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from server.app import create_app
from server.jobs import JobManager


def _free_port(preferred: int = 8000) -> int:
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", preferred))
            return preferred
    except OSError:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]


def main() -> None:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    outputs = Path.home() / "UrbanUAVSimulator" / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    app = create_app(JobManager(output_root=outputs), frontend_dir=root / "frontend" / "dist")
    port = _free_port()
    address = f"http://127.0.0.1:{port}"
    print(f"Urban UAV Simulator running at {address} — close this window to stop.")
    threading.Timer(1.5, lambda: webbrowser.open(address)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
