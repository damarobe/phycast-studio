#!/usr/bin/env python3
"""Launch the PhyCAST Interactive Microclimate Studio via Uvicorn."""

import argparse
import webbrowser
import threading
import time
import uvicorn


def _open_browser(url: str) -> None:
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhyCAST Interactive Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn hot reload")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 68)
    print("  PhyCAST Interactive Microclimate Studio")
    print("  Physics-Aware Cross-Species Spatiotemporal Transformer")
    print(f"  Server URL: {url}")
    print("=" * 68)

    if not args.no_browser:
        threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
