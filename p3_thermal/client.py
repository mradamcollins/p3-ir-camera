"""p3ctl: command-line client for the viewer's control socket (prints JSON).

Examples::

    p3ctl status
    p3ctl spot 128 96 --avg 32
    p3ctl region 40 30 90 70            # rectangle, corners inclusive
    p3ctl region 128 96 140 96 --kind circle
    p3ctl stats --avg 16
    p3ctl image --rois                  # PNG path in the reply
    p3ctl display                       # current GUI view settings
    p3ctl display palette=Turbo clahe=true 'range=[20,35]'
    p3ctl image --as-shown              # exactly what the window shows
    p3ctl radiometry enabled=true emissivity=0.95
    p3ctl watch --duration 60 --interval 1 --rect 40 30 90 70 --spot 128 96
    p3ctl send '{"op": "help"}'
"""

from pathlib import Path

import argparse
import json
import socket
import sys

from .control import default_socket_path


def request(payload, socket_path=None, timeout=60.0):
    """Send one request and return the decoded reply."""
    path = Path(socket_path) if socket_path else default_socket_path()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        try:
            connection.connect(str(path))
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise ConnectionError(
                f"No viewer is serving {path}. Start 'p3-viewer' "
                "(or 'p3-viewer --headless')."
            ) from exc
        connection.sendall(json.dumps(payload).encode() + b"\n")
        with connection.makefile("rb") as stream:
            line = stream.readline()
    if not line:
        raise ConnectionError("Viewer closed the connection without replying")
    return json.loads(line)


def _parser():
    parser = argparse.ArgumentParser(
        prog="p3ctl", description="Measure with a running p3-viewer."
    )
    parser.add_argument("--socket", help="Control socket path")
    parser.add_argument("--timeout", type=float, help="Seconds to wait for a reply")
    sub = parser.add_subparsers(dest="op", required=True)

    def averaged(p):
        p.add_argument("--avg", type=int, default=1, help="Average N new frames")

    sub.add_parser("help", help="List socket operations")
    sub.add_parser("status", help="Camera, gain, frame rate and frame age")
    p = sub.add_parser("spot", help="Temperature at a sensor pixel")
    p.add_argument("x", type=int)
    p.add_argument("y", type=int)
    averaged(p)
    p = sub.add_parser("region", help="Statistics for a rectangle, circle or line")
    for name in ("x0", "y0", "x1", "y1"):
        p.add_argument(name, type=int)
    p.add_argument("--kind", choices=("rect", "circle", "line"), default="rect")
    averaged(p)
    averaged(sub.add_parser("stats", help="Whole-frame statistics"))
    averaged(sub.add_parser("rois", help="Statistics for regions drawn in the GUI"))
    p = sub.add_parser("frame", help="Save temperatures as .npy")
    p.add_argument("--path")
    p.add_argument("--raw", action="store_true", help="Native uint16 1/64 K")
    averaged(p)
    p = sub.add_parser("image", help="Save a PNG with legend and markers")
    p.add_argument("--path")
    p.add_argument("--palette")
    p.add_argument("--scale", type=int)
    p.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"))
    p.add_argument("--rois", action="store_true", help="Draw GUI regions")
    p.add_argument(
        "--as-shown",
        action="store_true",
        help="Render exactly what the GUI shows (its filters, palette, orientation)",
    )
    averaged(p)
    for name, text in (
        ("display", "Read or change the GUI view (palette, range, filters, …)"),
        ("radiometry", "Read or change the GUI's emissivity/correction"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument(
            "settings",
            nargs="*",
            metavar="KEY=VALUE",
            help="VALUE is JSON when it parses (true, 0.95, [20,35]), else text",
        )
    p = sub.add_parser("snapshot", help="Save an NPZ snapshot the GUI can open")
    p.add_argument("path")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("record", help="Radiometric .p3v recording")
    p.add_argument("action", choices=("start", "stop", "status"))
    p.add_argument("path", nargs="?")
    p.add_argument("--fps", type=float)
    p.add_argument("--seconds", type=float, help="Stop automatically after N s")
    p = sub.add_parser("watch", help="Sample regions over time to CSV")
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--rect", nargs=4, type=int, action="append", default=[],
                   metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--spot", nargs=2, type=int, action="append", default=[],
                   metavar=("X", "Y"))
    p.add_argument("--rois", action="store_true", help="Include GUI regions")
    p.add_argument("--path")
    sub.add_parser("shutter", help="Trigger shutter / flat-field calibration")
    p = sub.add_parser("gain", help="Set sensor gain")
    p.add_argument("mode", choices=("HIGH", "LOW"))
    p = sub.add_parser("send", help="Send a raw JSON request")
    p.add_argument("json")
    return parser


def _setting(item):
    key, separator, text = item.partition("=")
    if not separator or not key:
        raise SystemExit(f"p3ctl: expected KEY=VALUE, got {item!r}")
    try:
        value = json.loads(text)
    except ValueError:
        value = text  # bare words such as palette names
    return key, value


def _payload(args):
    if args.op == "send":
        return json.loads(args.json)
    payload = {"op": args.op}
    if getattr(args, "avg", 1) != 1:
        payload["avg"] = args.avg
    if args.op == "spot":
        payload.update(x=args.x, y=args.y)
    elif args.op == "region":
        payload.update(kind=args.kind, x0=args.x0, y0=args.y0, x1=args.x1, y1=args.y1)
    elif args.op == "frame":
        payload.update({k: v for k, v in (("path", args.path), ("raw", args.raw)) if v})
    elif args.op == "image":
        for key in ("path", "palette", "scale", "rois", "as_shown"):
            if getattr(args, key):
                payload[key] = getattr(args, key)
        if args.range:
            payload.update(min=args.range[0], max=args.range[1])
    elif args.op == "snapshot":
        payload.update(path=args.path, overwrite=args.overwrite)
    elif args.op == "record":
        payload["action"] = args.action
        for key in ("path", "fps", "seconds"):
            if getattr(args, key) is not None:
                payload[key] = getattr(args, key)
    elif args.op == "watch":
        payload.update(duration=args.duration, interval=args.interval, rois=args.rois)
        payload["regions"] = [
            {"kind": "rect", "x0": a, "y0": b, "x1": c, "y1": d}
            for a, b, c, d in args.rect
        ] + [{"kind": "spot", "x": x, "y": y} for x, y in args.spot]
        if args.path:
            payload["path"] = args.path
    elif args.op == "gain":
        payload["mode"] = args.mode
    elif args.op in ("display", "radiometry") and args.settings:
        payload["set"] = dict(_setting(item) for item in args.settings)
    return payload


def main(argv=None):
    args = _parser().parse_args(argv)
    payload = _payload(args)
    timeout = args.timeout
    if timeout is None:
        timeout = 60.0 + float(payload.get("duration", 0)) + payload.get("avg", 1) / 2
    try:
        reply = request(payload, args.socket, timeout)
    except (OSError, ConnectionError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(reply, indent=2, ensure_ascii=False))
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
