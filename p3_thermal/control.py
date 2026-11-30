"""Local control socket: lets scripts and agents measure from the running viewer.

The viewer stays the only USB owner. Frames reach this module through
``FrameTap``, which ``Acquisition.publish`` feeds exactly like the recorder;
camera commands go through ``Acquisition.commands`` with a reply future. The
socket never touches USB and never runs inside Tk callbacks.

Transport: a Unix domain socket (mode 0600, peer UID checked) carrying one JSON
object per line in each direction. Large results (frames, images, CSV) are
written to files and the reply carries the path. Coordinates are native sensor
coordinates: ``x`` is the column, ``y`` the row, (0, 0) top-left of the RAW
array, independent of the GUI's rotation/mirror. Temperatures are apparent
(``raw / 64 - 273.15``) unless a reply says ``"corrected": true``.
"""

from concurrent.futures import Future
from pathlib import Path

import contextlib
import copy
import csv
import io
import json
import logging
import os
import re
import socket
import socketserver
import struct
import threading
import time

import numpy as np

from .analysis import Region
from .export import append_legend, save_snapshot
from .processing import PALETTES, palette_colors, temperature
from .storage import atomic_output


LOGGER = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 65536
MAX_AVERAGE = 1024
MAX_WATCH_SECONDS = 3600.0
GAINS = ("HIGH", "LOW")


def runtime_dir():
    """Per-user private directory for the socket and default outputs."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    path = Path(base) / "p3-viewer" if base else Path.home() / ".cache" / "p3-viewer"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def default_socket_path():
    override = os.environ.get("P3_VIEWER_SOCKET")
    return Path(override) if override else runtime_dir() / "control.sock"


class RequestError(Exception):
    """A request the caller can fix; reported as ``{"ok": false, "error": ...}``."""


class FrameTap:
    """Latest-frame mailbox fed from the acquisition thread; ``submit`` never blocks."""

    def __init__(self):
        self._condition = threading.Condition()
        self._latest = None
        self._sequence = 0
        self._times = []
        self.sinks = ()  # extra consumers (API recordings); replaced, never mutated

    def submit(self, frame):
        for sink in self.sinks:
            sink.submit(frame)
        with self._condition:
            self._sequence += 1
            self._latest = frame
            self._times = [*self._times[-63:], frame.timestamp]
            self._condition.notify_all()

    def latest(self):
        with self._condition:
            return self._sequence, self._latest

    def fps(self):
        with self._condition:
            times = self._times
        if len(times) < 2 or times[-1] <= times[0]:
            return None
        return (len(times) - 1) / (times[-1] - times[0])

    def wait_newer(self, sequence, timeout):
        """Return the first (sequence, frame) newer than ``sequence``."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._sequence <= sequence:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RequestError("Timed out waiting for camera frames")
                self._condition.wait(remaining)
            return self._sequence, self._latest

    def collect(self, count, timeout):
        """``count`` frames that arrive after the call (consecutive or near so)."""
        deadline = time.monotonic() + timeout
        sequence, _ = self.latest()
        frames = []
        while len(frames) < count:
            sequence, frame = self.wait_newer(
                sequence, max(0.0, deadline - time.monotonic())
            )
            frames.append(frame)
        return frames


class WorkerController:
    """Routes commands to whichever Acquisition is current; optional GUI hooks."""

    def __init__(self, get_worker, model, demo, ui_call=None, gui=None):
        self.get_worker, self.model, self.demo = get_worker, model, demo
        self.ui_call, self.gui = ui_call, gui

    def status(self):
        worker = self.get_worker()
        alive = worker is not None and worker.is_alive()
        device = worker.device if worker is not None and alive else None
        gain = worker.gain if worker is not None and alive else None
        result = {
            "model": self.model,
            "demo": self.demo,
            "camera_connected": bool(alive and (device or self.demo)),
            "device": None if device is None else device[0],
            "firmware": None if device is None else device[1],
            "gain": gain or "unknown (not set via API/GUI)",
            "gui": self.gui is not None,
        }
        if self.gui is not None and self.ui_call is not None:
            result.update(self.ui_call(self.gui_status))
        return result

    def gui_status(self):
        app = self.gui
        assert app is not None
        return {
            "paused": app.paused,
            "offline": app.offline,
            "rotation_quarters_ccw": app.rotation,
            "mirror": app.mirror,
            "palette": app.settings.palette,
            "radiometric_correction": app.analysis.radiometry.enabled,
            "regions": len(app.analysis.regions),
        }

    def command(self, name, value, timeout=15.0):
        worker = self.get_worker()
        if worker is None or not worker.is_alive():
            raise RequestError("No camera connected")
        reply = Future()
        worker.commands.put((name, value, reply))
        try:
            return reply.result(timeout)
        except TimeoutError as exc:
            raise RequestError(f"Camera did not complete {name} in {timeout} s") from exc
        except Exception as exc:
            raise RequestError(f"{name} failed: {exc}") from exc

    def analysis(self):
        """Copy of the GUI's analysis state (regions, correction), or None."""
        if self.gui is None or self.ui_call is None:
            return None
        app = self.gui
        return self.ui_call(lambda: copy.deepcopy(app.analysis))

    def metadata(self):
        if self.gui is not None and self.ui_call is not None:
            return self.ui_call(self.gui.capture_metadata)
        return {"snapshot_version": 2, "model": self.model, "demo": self.demo}

    def _gui(self, name, *args):
        """Call a ThermalApp hook on the Tk thread; ValueErrors become replies."""
        if self.gui is None or self.ui_call is None:
            raise RequestError("Needs the GUI viewer (not available headless)")
        method = getattr(self.gui, name)
        try:
            return self.ui_call(lambda: method(*args))
        except (ValueError, TypeError) as exc:
            raise RequestError(str(exc)) from exc

    def display(self, changes=None):
        return self._gui("apply_display", changes) if changes else self._gui("display_state")

    def radiometry(self, changes=None):
        return (
            self._gui("apply_radiometry", changes)
            if changes
            else self._gui("radiometry_state")
        )

    def shown_image(self):
        return self._gui("shown_image")


def _int(request, key, low, high, default=None):
    value = request.get(key, default)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"'{key}' must be a number")
    if value != int(value) or not low <= value <= high:
        raise RequestError(f"'{key}' must be an integer in {low}..{high}")
    return int(value)


def _number(request, key, low, high, default=None):
    value = request.get(key, default)
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or not low <= value <= high
    ):
        raise RequestError(f"'{key}' must be a number in {low}..{high}")
    return float(value)


def _flag(value, key):
    if type(value) is not bool:
        raise RequestError(f"'{key}' must be true or false")
    return value


def _display_changes(changes):
    """Type-check a display 'set' object; state-dependent checks happen in the GUI."""
    if not isinstance(changes, dict) or not changes:
        raise RequestError("'set' must be a non-empty object")
    numbers = {
        "temporal_weight": (0.05, 1.0),
        "dde_strength": (0.0, 4.0),
        "peaking_threshold": (0.05, 0.95),
    }
    flags = ("clahe", "dde", "focus_peaking", "legend", "markers", "mirror")
    known = {"source", "palette", "range", "rotation_quarters_ccw", "isotherm"}
    result = {}
    for key, value in changes.items():
        if key in numbers:
            result[key] = _number(changes, key, *numbers[key])
        elif key in flags:
            result[key] = _flag(value, key)
        elif key in ("source", "palette"):
            if not isinstance(value, str) or not value:
                raise RequestError(f"'{key}' must be a name")
            result[key] = value
        elif key == "rotation_quarters_ccw":
            result[key] = _int(changes, key, 0, 3)
        elif key == "range":
            if value == "auto":
                result[key] = value
            else:
                if not isinstance(value, list) or len(value) != 2:
                    raise RequestError("'range' must be \"auto\" or [min, max]")
                bounds = {"min": value[0], "max": value[1]}
                low = _number(bounds, "min", -273.15, 2000)
                high = _number(bounds, "max", -273.15, 2000)
                if high <= low:
                    raise RequestError("range max must be greater than min")
                result[key] = [low, high]
        elif key == "isotherm":
            if not isinstance(value, dict) or not value:
                raise RequestError("'isotherm' must be an object")
            iso = {}
            for name, item in value.items():
                if name == "enabled":
                    iso[name] = _flag(item, "isotherm.enabled")
                elif name in ("min", "max"):
                    iso[name] = _number(value, name, -273.15, 2000)
                elif name == "color":
                    if not isinstance(item, str) or not re.fullmatch(
                        r"#[0-9A-Fa-f]{6}", item
                    ):
                        raise RequestError("isotherm color must be like #FF00FF")
                    iso[name] = item.upper()
                else:
                    raise RequestError(f"Unknown isotherm field {name!r}")
            result[key] = iso
        else:
            raise RequestError(
                f"Unknown display setting {key!r}; known: "
                f"{sorted(known | set(numbers) | set(flags))}"
            )
    return result


def _radiometry_changes(changes):
    if not isinstance(changes, dict) or not changes:
        raise RequestError("'set' must be a non-empty object")
    result = {}
    for key, value in changes.items():
        if key in ("enabled", "atmospheric_correction", "live"):
            result[key] = _flag(value, key)
        elif key in ("emissivity", "reflected", "atmosphere", "distance", "humidity"):
            result[key] = _number(changes, key, -1e6, 1e6)  # ranges: Radiometry
        else:
            raise RequestError(f"Unknown radiometry setting {key!r}")
    return result


def _stats(celsius, ys, xs):
    values = celsius[ys, xs]
    finite = np.isfinite(values)
    if not finite.any():
        return {"count": 0}
    ys, xs, values = ys[finite], xs[finite], values[finite]
    hot, cold = int(values.argmax()), int(values.argmin())
    return {
        "count": int(values.size),
        "min": round(float(values.min()), 6),
        "max": round(float(values.max()), 6),
        "mean": round(float(values.mean()), 6),
        "std": round(float(values.std()), 6),
        "max_at": [int(xs[hot]), int(ys[hot])],
        "min_at": [int(xs[cold]), int(ys[cold])],
    }


class Service:
    """Transport-independent request handling; one instance per server."""

    OPS = {
        "help": "List operations and their parameters.",
        "status": "Connection, device, gain, frame rate and frame age.",
        "spot": "x, y [avg]: temperature at a pixel plus its 3x3 mean.",
        "region": "kind=rect|circle|line, x0, y0, x1, y1 [avg]: min/max/mean/std "
        "and hottest/coldest pixel. circle: centre x0,y0, edge point x1,y1.",
        "stats": "[avg]: whole-frame statistics with hottest/coldest pixel.",
        "rois": "[avg]: statistics for the regions drawn in the GUI (with its "
        "radiometric correction when enabled).",
        "frame": "[path] [avg] [raw]: save temperatures as float32 .npy (°C); "
        "raw=true saves native uint16 1/64 K (avg must be 1).",
        "image": "[path] [avg] [palette] [scale] [min max] [rois]: PNG with "
        "legend, sensor-coordinate ticks and hottest/coldest markers.",
        "snapshot": "path [overwrite]: native NPZ snapshot the GUI can open.",
        "record": "action=start path [fps] [seconds] | action=stop | "
        "action=status: radiometric .p3v recording.",
        "watch": "duration [interval] [regions] [rois] [path]: sample region "
        "means/max/min over time to CSV.",
        "shutter": "Trigger shutter / flat-field calibration.",
        "gain": "mode=HIGH|LOW. Use HIGH for measurements.",
        "display": "[set={...}]: read or change the GUI view: source, palette, "
        "range ('auto' or [min, max]), temporal_weight, clahe, dde, dde_strength, "
        "focus_peaking, peaking_threshold, rotation_quarters_ccw, mirror, legend, "
        "markers, isotherm {enabled, min, max, color}. Display only: measurements "
        "always use native RAW.",
        "radiometry": "[set={...}]: read or change the GUI's experimental "
        "correction: enabled, emissivity, reflected, atmosphere, distance, "
        "humidity, atmospheric_correction, live. Affects 'rois' and the GUI.",
    }

    def __init__(self, tap, controller, output_dir=None):
        self.tap, self.controller = tap, controller
        self.output_dir = Path(output_dir) if output_dir else None
        self.recorder = None
        self._recording_lock = threading.Lock()
        self._stop_timer = None

    # -- plumbing ----------------------------------------------------------------

    def handle(self, request):
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            return {"ok": False, "error": "Request must be an object with an 'op'"}
        op = request["op"]
        method = getattr(self, f"op_{op}", None) if op in self.OPS else None
        if method is None:
            return {"ok": False, "error": f"Unknown op {op!r}; try 'help'"}
        try:
            return {"ok": True, **method(request)}
        except RequestError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            LOGGER.exception("Control request %s failed", op)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _out(self, request, stem, suffix):
        if request.get("path"):
            path = Path(str(request["path"])).expanduser()
        else:
            directory = self.output_dir or runtime_dir()
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = directory / f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{time.monotonic_ns() % 10**6:06d}{suffix}"
        if path.suffix.lower() != suffix:
            raise RequestError(f"Path must end in {suffix}")
        if not path.parent.is_dir():
            raise RequestError(f"Directory does not exist: {path.parent}")
        return path

    def _frames(self, request):
        """Latest frame, or ``avg`` new frames; returns (frames, mean_raw)."""
        count = _int(request, "avg", 1, MAX_AVERAGE, 1)
        if count == 1:
            _, frame = self.tap.latest()
            if frame is None:
                raise RequestError("No frames received yet; is the camera connected?")
            frames = [frame]
        else:
            fps = self.tap.fps() or 5.0
            frames = self.tap.collect(count, count / fps * 2 + 5)
        raw = (
            frames[0].raw.astype(np.float64)
            if count == 1
            else np.mean([f.raw for f in frames], axis=0, dtype=np.float64)
        )
        return frames, raw

    def _meta(self, frames, **extra):
        last = frames[-1]
        return {
            "frames": len(frames),
            "age_s": round(time.monotonic() - last.timestamp, 3),
            "shape": list(last.raw.shape),
            **extra,
        }

    def _point(self, request, shape):
        h, w = shape
        return _int(request, "x", 0, w - 1), _int(request, "y", 0, h - 1)

    def _region(self, request, shape):
        kind = request.get("kind", "rect")
        kinds = {"rect": "Rectangle", "circle": "Circle", "line": "Line"}
        if kind not in kinds:
            raise RequestError("kind must be rect, circle or line")
        h, w = shape
        start = (_int(request, "x0", 0, w - 1), _int(request, "y0", 0, h - 1))
        end = (_int(request, "x1", 0, w - 1), _int(request, "y1", 0, h - 1))
        return Region(str(request.get("name", kind)), kinds[kind], start, end)

    # -- operations --------------------------------------------------------------

    def op_help(self, request):
        return {
            "ops": self.OPS,
            "coordinates": "native sensor pixels: x=column, y=row, (0,0) top-left",
            "temperatures": "apparent °C = raw/64 - 273.15 unless 'corrected'",
        }

    def op_status(self, request):
        sequence, frame = self.tap.latest()
        fps = self.tap.fps()
        status = self.controller.status()
        return {
            **status,
            "frames_received": sequence,
            "fps": None if fps is None else round(fps, 2),
            "frame_age_s": None
            if frame is None
            else round(time.monotonic() - frame.timestamp, 3),
            "shape": None if frame is None else list(frame.raw.shape),
            "recording": self.recorder is not None and self.recorder.is_alive(),
        }

    def op_spot(self, request):
        frames, raw = self._frames(request)
        x, y = self._point(request, raw.shape)
        celsius = temperature(raw)
        window = celsius[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        return self._meta(
            frames,
            x=x,
            y=y,
            celsius=round(float(celsius[y, x]), 6),
            mean_3x3=round(float(window.mean()), 6),
        )

    def op_region(self, request):
        frames, raw = self._frames(request)
        region = self._region(request, raw.shape)
        ys, xs = region.samples(raw.shape)
        return self._meta(
            frames, kind=request.get("kind", "rect"), **_stats(temperature(raw), ys, xs)
        )

    def op_stats(self, request):
        frames, raw = self._frames(request)
        ys, xs = np.indices(raw.shape).reshape(2, -1)
        return self._meta(frames, **_stats(temperature(raw), ys, xs))

    def op_rois(self, request):
        analysis = self.controller.analysis()
        if analysis is None:
            raise RequestError("No GUI regions (headless mode); use 'region'")
        frames, raw = self._frames(request)
        celsius = analysis.celsius(raw)
        regions = []
        for region in analysis.regions:
            if region.kind == "Spot":
                x, y = region.start
                value = celsius[y, x] if 0 <= y < raw.shape[0] and 0 <= x < raw.shape[1] else np.nan
                stats = {"celsius": None if not np.isfinite(value) else round(float(value), 6)}
            else:
                stats = _stats(celsius, *region.samples(raw.shape))
            regions.append(
                {
                    "name": region.name,
                    "kind": region.kind,
                    "start": list(region.start),
                    "end": list(region.end),
                    **stats,
                }
            )
        return self._meta(
            frames, corrected=analysis.radiometry.enabled, regions=regions
        )

    def op_frame(self, request):
        # Validate everything before waiting for (possibly many) frames.
        native = bool(request.get("raw", False))
        if native and request.get("avg", 1) != 1:
            raise RequestError("raw=true needs avg=1 (averages are not native)")
        path = self._out(request, "frame", ".npy")
        frames, raw = self._frames(request)
        data = frames[0].raw if native else temperature(raw).astype(np.float32)
        with atomic_output(path) as stream:
            np.save(stream, data, allow_pickle=False)
        return self._meta(
            frames,
            path=str(path),
            dtype=str(data.dtype),
            unit="1/64 K (celsius = raw/64 - 273.15)" if native else "°C",
        )

    def op_display(self, request):
        changes = request.get("set")
        if changes is None:
            return {"display": self.controller.display()}
        return {"display": self.controller.display(_display_changes(changes))}

    def op_radiometry(self, request):
        changes = request.get("set")
        if changes is None:
            return {"radiometry": self.controller.radiometry()}
        return {
            "radiometry": self.controller.radiometry(_radiometry_changes(changes))
        }

    def _image_as_shown(self, request):
        """What the GUI displays: its source, palette, range, filters, isotherm and
        orientation. Colors may not map to one temperature scale (CLAHE/DDE)."""
        import cv2

        scale = _int(request, "scale", 1, 8, 3)
        path = self._out(request, "shown", ".png")
        shown = self.controller.shown_image()
        image = cv2.resize(
            np.ascontiguousarray(shown["rgb"][..., ::-1]),
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_NEAREST,
        )
        if shown["legend"] is not None:
            image = append_legend(image, shown["legend"])
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise OSError("PNG encoder failed")
        with atomic_output(path) as stream:
            stream.write(encoded.tobytes())
        display = shown["display"]
        banded = shown["legend"] is not None and len(shown["legend"]) > 4
        return {
            "path": str(path),
            "scale": scale,
            "as_shown": True,
            "age_s": round(time.monotonic() - shown["frame_timestamp"], 3),
            "paused": shown["paused"],
            "offline": shown["offline"],
            "rotation_quarters_ccw": shown["rotation_quarters_ccw"],
            "mirror": shown["mirror"],
            "source": display["source"],
            "palette": display["palette"],
            "legend": None
            if shown["legend"] is None
            else "observed °C min/max per color band (local contrast filter active)"
            if banded
            else "linear scale",
            "note": "oriented as displayed, no coordinate ticks; use 'image' "
            "without as_shown for sensor coordinates",
        }

    def op_image(self, request):
        import cv2

        if request.get("as_shown"):
            return self._image_as_shown(request)
        palette = str(request.get("palette", "Inferno"))
        if palette not in PALETTES:
            raise RequestError(f"palette must be one of {sorted(PALETTES)}")
        scale = _int(request, "scale", 1, 8, 3)
        fixed = "min" in request or "max" in request
        low = high = 0.0
        if fixed:
            low = _number(request, "min", -273.15, 2000)
            high = _number(request, "max", -273.15, 2000)
            if high <= low:
                raise RequestError("max must be greater than min")
        path = self._out(request, "image", ".png")
        frames, raw = self._frames(request)
        celsius = temperature(raw)
        if not fixed:
            low, high = float(celsius.min()), float(celsius.max())
            high = max(high, low + 0.1)
        colors = palette_colors(palette)
        index = np.clip((celsius - low) / (high - low), 0, 1) * 255
        rgb = colors[index.astype(np.uint8)]
        image = cv2.resize(
            np.ascontiguousarray(rgb[..., ::-1]),
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_NEAREST,
        )
        image = self._decorate(image, celsius, scale, request)
        image = append_legend(image, (colors, low, high, "°C"))
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise OSError("PNG encoder failed")
        with atomic_output(path) as stream:
            stream.write(encoded.tobytes())
        hot = np.unravel_index(int(celsius.argmax()), celsius.shape)
        cold = np.unravel_index(int(celsius.argmin()), celsius.shape)
        return self._meta(
            frames,
            path=str(path),
            range=[round(low, 3), round(high, 3)],
            scale=scale,
            margin_px=self.MARGIN,
            max_at=[int(hot[1]), int(hot[0])],
            min_at=[int(cold[1]), int(cold[0])],
            note="image pixel = margin + sensor coordinate * scale",
        )

    MARGIN = 28

    def _decorate(self, image, celsius, scale, request):
        """Coordinate ticks every 32 sensor px, hot/cold markers, optional GUI ROIs."""
        import cv2

        m = self.MARGIN
        h, w = image.shape[:2]
        canvas = np.full((h + m, w + m, 3), (29, 21, 16), np.uint8)
        canvas[m:, m:] = image
        white = (255, 255, 255)
        for x in range(0, celsius.shape[1], 32):
            px = m + x * scale
            cv2.line(canvas, (px, m - 6), (px, m - 1), white, 1)
            cv2.putText(canvas, str(x), (px + 2, m - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.35, white, 1, cv2.LINE_AA)
        for y in range(0, celsius.shape[0], 32):
            py = m + y * scale
            cv2.line(canvas, (m - 6, py), (m - 1, py), white, 1)
            cv2.putText(canvas, str(y), (1, py + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, white, 1, cv2.LINE_AA)

        def centre(x, y):
            return (m + x * scale + scale // 2, m + y * scale + scale // 2)

        for value, colour in ((celsius.max(), (255, 255, 255)), (celsius.min(), (255, 200, 0))):
            y, x = np.unravel_index(int(np.argmax(celsius == value)), celsius.shape)
            cx, cy = centre(int(x), int(y))
            cv2.drawMarker(canvas, (cx, cy), (0, 0, 0), cv2.MARKER_CROSS, 18, 3)
            cv2.drawMarker(canvas, (cx, cy), colour, cv2.MARKER_CROSS, 16, 1)
            label = f"{value:.1f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            # Keep the label inside the image when the point is at an edge.
            tx = cx + 8 if cx + 8 + tw < canvas.shape[1] else cx - 8 - tw
            ty = cy - 6 if cy - 6 - th > m else cy + 6 + th
            for colour_, thickness in (((0, 0, 0), 3), (colour, 1)):
                cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour_, thickness, cv2.LINE_AA)
        if request.get("rois"):
            analysis = self.controller.analysis()
            for region in [] if analysis is None else analysis.regions:
                (x0, y0), (x1, y1) = region.start, region.end
                green = (80, 255, 80)
                if region.kind == "Rectangle":
                    cv2.rectangle(canvas, centre(min(x0, x1), min(y0, y1)), centre(max(x0, x1), max(y0, y1)), green, 1)
                elif region.kind == "Circle":
                    radius = int(np.hypot(x1 - x0, y1 - y0) * scale)
                    cv2.circle(canvas, centre(x0, y0), radius, green, 1)
                elif region.kind == "Line":
                    cv2.line(canvas, centre(x0, y0), centre(x1, y1), green, 1)
                else:
                    cv2.drawMarker(canvas, centre(x0, y0), green, cv2.MARKER_TILTED_CROSS, 12, 1)
                cv2.putText(canvas, region.name, centre(x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.4, green, 1, cv2.LINE_AA)
        return canvas

    def op_snapshot(self, request):
        if not request.get("path"):
            raise RequestError("snapshot needs a 'path' ending in .npz")
        path = self._out(request, "snapshot", ".npz")
        if path.exists() and not request.get("overwrite"):
            raise RequestError(f"{path} exists; pass overwrite=true to replace it")
        frames, _ = self._frames({"avg": 1})
        save_snapshot(path, frames[0], self.controller.metadata())
        return self._meta(frames, path=str(path))

    def op_record(self, request):
        from .recording import Recorder

        action = request.get("action", "status")
        with self._recording_lock:
            recorder = self.recorder
            if action == "start":
                if recorder is not None and recorder.is_alive():
                    raise RequestError("An API recording is already running")
                if not request.get("path"):
                    raise RequestError("record start needs a 'path' ending in .p3v")
                path = self._out(request, "recording", ".p3v")
                fps = _number(request, "fps", 0.1, 240, 30)
                try:
                    recorder = Recorder(path, fps, self.controller.metadata())
                except FileExistsError as exc:
                    raise RequestError(f"{path} already exists") from exc
                recorder.start()
                self.recorder = recorder
                self.tap.sinks = (*self.tap.sinks, recorder)
                if request.get("seconds") is not None:
                    seconds = _number(request, "seconds", 0.1, 86400)
                    self._stop_timer = threading.Timer(seconds, recorder.stop)
                    self._stop_timer.daemon = True
                    self._stop_timer.start()
                return {"recording": True, "path": str(path), "fps": fps}
            if action not in ("stop", "status"):
                raise RequestError("action must be start, stop or status")
            if recorder is None:
                return {"recording": False}
            if action == "stop":
                if self._stop_timer is not None:
                    self._stop_timer.cancel()
                recorder.stop()
                recorder.join(15)
            if not recorder.is_alive():
                self.tap.sinks = tuple(s for s in self.tap.sinks if s is not recorder)
            return {
                "recording": recorder.is_alive(),
                "path": str(recorder.path),
                "written": recorder.written,
                "dropped": recorder.dropped,
                "error": None if recorder.error is None else str(recorder.error),
            }

    def op_watch(self, request):
        duration = _number(request, "duration", 0.1, MAX_WATCH_SECONDS)
        interval = _number(request, "interval", 0.0, 3600, 1.0)
        _, frame = self.tap.latest()
        if frame is None:
            raise RequestError("No frames received yet; is the camera connected?")
        shape = frame.raw.shape
        regions = []
        for index, spec in enumerate(request.get("regions") or []):
            if not isinstance(spec, dict):
                raise RequestError("regions must be a list of objects")
            if spec.get("kind", "rect") == "spot":
                x, y = self._point(spec, shape)
                regions.append(Region(str(spec.get("name", f"spot{index}")), "Spot", (x, y), (x, y)))
            else:
                regions.append(self._region({"name": f"region{index}", **spec}, shape))
        analysis = None
        if request.get("rois"):
            analysis = self.controller.analysis()
            if analysis is None:
                raise RequestError("No GUI regions (headless mode)")
            regions.extend(analysis.regions)
        if not regions:
            regions.append(Region("frame", "Rectangle", (0, 0), (shape[1] - 1, shape[0] - 1)))
        samples = [r.samples(shape) for r in regions]
        path = self._out(request, "watch", ".csv")
        start = time.monotonic()
        sequence, _ = self.tap.latest()
        rows = []
        while True:
            sequence, frame = self.tap.wait_newer(sequence, 10.0)
            celsius = (analysis.celsius(frame.raw) if analysis else temperature(frame.raw))
            row = [round(frame.timestamp - start, 3)]
            for ys, xs in samples:
                values = celsius[ys, xs]
                row += [round(float(np.nanmean(values)), 4), round(float(np.nanmax(values)), 4), round(float(np.nanmin(values)), 4)]
            rows.append(row)
            if time.monotonic() - start >= duration:
                break
            if interval > 0:
                time.sleep(max(0.0, start + len(rows) * interval - time.monotonic()))
        header = ["t_s"] + [f"{r.name}_{s}" for r in regions for s in ("mean", "max", "min")]
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(header)
        writer.writerows(rows)
        with atomic_output(path, "w") as stream:
            stream.write(buffer.getvalue())
        means = np.array([row[1::3] for row in rows])
        summary = {
            r.name: {
                "first_mean": float(means[0, i]),
                "last_mean": float(means[-1, i]),
                "change": round(float(means[-1, i] - means[0, i]), 4),
                "peak_max": float(np.max([row[2 + 3 * i] for row in rows])),
            }
            for i, r in enumerate(regions)
        }
        return {"path": str(path), "samples": len(rows), "columns": header, "summary": summary, "corrected": bool(analysis and analysis.radiometry.enabled)}

    def op_shutter(self, request):
        return {"result": self.controller.command("shutter", None)}

    def op_gain(self, request):
        mode = str(request.get("mode", "")).upper()
        if mode == "AUTO":
            raise RequestError("AUTO gain is not supported by this camera protocol")
        if mode not in GAINS:
            raise RequestError("mode must be HIGH or LOW (HIGH for measurements)")
        return {"result": self.controller.command("gain", mode), "gain": mode}

    def close(self):
        with self._recording_lock:
            if self._stop_timer is not None:
                self._stop_timer.cancel()
            if self.recorder is not None:
                self.recorder.stop()
                self.recorder.join(15)


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        server = self.server
        assert isinstance(server, _Server)
        try:
            uid = struct.unpack(
                "3i",
                self.connection.getsockopt(
                    socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
                ),
            )[1]
        except OSError:
            uid = None
        if uid != os.getuid():
            self._send({"ok": False, "error": "Permission denied"})
            return
        while True:
            line = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_REQUEST_BYTES:
                self._send({"ok": False, "error": "Request too large"})
                return
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except ValueError as exc:
                self._send({"ok": False, "error": f"Invalid JSON: {exc}"})
                continue
            self._send(server.service.handle(request))

    def _send(self, reply):
        with contextlib.suppress(OSError):
            self.wfile.write(json.dumps(reply).encode() + b"\n")
            self.wfile.flush()


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, path, service):
        self.service = service
        super().__init__(str(path), _Handler)


class ControlServer:
    """Owns the socket file; ``start`` refuses to steal a live viewer's socket."""

    def __init__(self, service, path=None):
        self.service = service
        self.path = Path(path) if path else default_socket_path()
        self._server = None
        self._thread = None
        self._inode = None

    def start(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.exists() or self.path.is_symlink():
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(self.path))
            except OSError:
                self.path.unlink()  # stale socket from a crashed viewer
            else:
                raise RuntimeError(f"Another viewer is serving {self.path}")
            finally:
                probe.close()
        self._server = _Server(self.path, self.service)
        os.chmod(self.path, 0o600)
        self._inode = self.path.stat().st_ino
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="p3-control", daemon=True
        )
        self._thread.start()
        return self

    def close(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
            with contextlib.suppress(OSError):
                if self.path.stat().st_ino == self._inode:
                    self.path.unlink()
        self.service.close()


class UiCalls:
    """Run callables on the Tk thread: the GUI drains this from its poll loop."""

    def __init__(self, timeout=3.0):
        self.timeout = timeout
        self._pending = []
        self._lock = threading.Lock()
        self.closed = False

    def __call__(self, function):
        reply = Future()
        with self._lock:
            if self.closed:
                raise RequestError("Viewer is closing")
            self._pending.append((function, reply))
        try:
            return reply.result(self.timeout)
        except TimeoutError as exc:
            raise RequestError("GUI did not respond") from exc

    def run_pending(self):
        with self._lock:
            pending, self._pending = self._pending, []
        for function, reply in pending:
            try:
                reply.set_result(function())
            except Exception as exc:
                reply.set_exception(exc)

    def close(self):
        with self._lock:
            self.closed = True
            pending, self._pending = self._pending, []
        for _, reply in pending:
            reply.set_exception(RequestError("Viewer is closing"))


def run_headless(model="p3", demo=False, socket_path=None, gain=None):
    """Camera + control socket without Tk; reconnects like the GUI. Ctrl+C stops."""
    import signal

    from .acquisition import Acquisition

    tap = FrameTap()
    current: dict[str, Acquisition | None] = {"worker": None}
    controller = WorkerController(lambda: current["worker"], model, demo)
    server = ControlServer(Service(tap, controller), socket_path).start()
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    print(f"p3-viewer headless · control socket {server.path}", flush=True)
    retry_at = 0.0
    gain_sent = None
    try:
        while not stop.is_set():
            worker = current["worker"]
            if worker is None or not worker.is_alive():
                if time.monotonic() >= retry_at:
                    worker = Acquisition(model, demo)
                    worker.tap = tap
                    current["worker"] = worker
                    gain_sent = None
                    worker.start()
                    retry_at = time.monotonic() + 2.0
            elif gain and gain_sent is not worker and worker.device:
                worker.commands.put(("gain", gain))
                gain_sent = worker
            if worker is not None:
                while True:
                    try:
                        print(worker.events.get_nowait(), flush=True)
                    except Exception:
                        break
            stop.wait(0.2)
    finally:
        worker = current["worker"]
        if worker is not None:
            worker.stop_event.set()
            worker.join(10)
        server.close()
