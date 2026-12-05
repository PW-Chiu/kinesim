#!/usr/bin/env python3
"""KineSim desktop app: a native window (Windows WebView2 / macOS WebKit), no browser.

    python desktop.py           (or the packaged KineSim.exe)

The analysis engine runs inside this process; the window talks to it over a private
loopback port that is chosen at random and is not reachable from other computers.
"""
import http.server
import multiprocessing
import os
import socket
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    if sys.stdout is None:                 # windowed exe: no console
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout
    import app
    import webview                      # pip install pywebview
    app.mark_interrupted()
    port = _free_port()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    webview.create_window("KineSim", f"http://127.0.0.1:{port}/", width=1440, height=900,
                          min_size=(900, 600), text_select=True)
    webview.start()
    # the window is closed: stop everything, including an analysis still running in worker processes
    # (they used to go on in the background and slow down the next start)
    try:
        srv.shutdown()
        for p in multiprocessing.active_children():
            p.terminate()
        for p in multiprocessing.active_children():
            p.join(2)
    finally:
        os._exit(0)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
