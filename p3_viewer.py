#!/usr/bin/env python3
"""Compatibility entry point for Thermal Studio; implementation is p3_thermal."""

import argparse
import logging


def main():
    """Launch the desktop application, optionally with synthetic camera frames."""
    parser = argparse.ArgumentParser(description="P1/P3 Thermal Studio")
    parser.add_argument("--model", choices=("p1", "p3"), default="p3")
    parser.add_argument(
        "--demo", action="store_true", help="Use synthetic frames without USB"
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="No window: run the camera and the control socket only (see p3ctl)",
    )
    parser.add_argument(
        "--no-serve",
        action="store_true",
        help="Do not open the local control socket used by p3ctl and agents",
    )
    parser.add_argument(
        "--socket", help="Control socket path (default $XDG_RUNTIME_DIR/p3-viewer/)"
    )
    parser.add_argument(
        "--gain",
        choices=("HIGH", "LOW"),
        help="Headless only: set sensor gain once connected (HIGH for measurements)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)
    if args.headless:
        if args.no_serve:
            parser.error("--headless needs the control socket; drop --no-serve")
        from p3_thermal.control import run_headless

        try:
            run_headless(args.model, args.demo, args.socket, args.gain)
        except RuntimeError as exc:
            parser.exit(1, f"{exc}\n")
        return
    if args.gain:
        parser.error("--gain applies to --headless; use the gain control in the GUI")
    try:
        import tkinter as tk

        from p3_thermal.app import ThermalApp
    except ImportError as exc:
        parser.exit(
            1, f"Desktop initialization failed: {exc}\nInstall Python Tk support.\n"
        )
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        parser.exit(
            1,
            f"Desktop initialization failed: {exc}\nInstall Python Tk support and run in a desktop session.\n",
        )
    app = ThermalApp(root, args.model, args.demo, not args.no_serve, args.socket)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close()
        root.mainloop()


if __name__ == "__main__":
    main()
