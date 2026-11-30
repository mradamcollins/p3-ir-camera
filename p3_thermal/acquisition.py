"""Single USB owner; bounded latest-frame handoff keeps the GUI responsive."""

from dataclasses import dataclass
from typing import Any

import contextlib
import logging
import queue
import threading
import time

import numpy as np
import usb.core

from p3_camera import FrameMarkerMismatchError, GainMode, P3Camera, get_model_config


@dataclass(frozen=True)
class Frame:
    """Owned, unmodified sensor planes and host monotonic acquisition time."""

    raw: np.ndarray
    brightness: np.ndarray
    timestamp: float


class Acquisition(threading.Thread):
    """All camera calls, including cleanup and controls, run on this thread."""

    def __init__(self, model="p3", demo=False, camera_factory=P3Camera):
        super().__init__(name="p3-acquisition", daemon=True)
        self.model, self.demo = model, demo
        self.camera_factory = camera_factory
        self.stop_event = threading.Event()
        self.commands = queue.Queue()
        self.frames = queue.Queue(maxsize=1)
        self.events = queue.Queue()
        self.recorder = None
        # Optional extra consumer (e.g. the control socket); like the recorder it
        # receives every frame before the GUI queue and must never block.
        self.tap: Any = None
        self.device: tuple[str, str] | None = None  # (name, firmware) once initialized
        self.gain: str | None = None  # last gain mode applied through a command

    def publish(self, frame):
        recorder = self.recorder
        if recorder is not None:
            recorder.submit(frame)
        tap = self.tap
        if tap is not None:
            tap.submit(frame)
        with contextlib.suppress(queue.Empty):
            self.frames.get_nowait()
        self.frames.put_nowait(frame)

    def run(self):
        camera = None
        try:
            config = get_model_config(self.model)
            if not self.demo:
                self.events.put("Connecting…")
                camera = self.camera_factory(config=config)
                camera.cancel_event = self.stop_event
                camera.connect()
                name, firmware = camera.init()
                self.device = (name, firmware)
                camera.start_streaming()
                self.events.put(f"Live · {name} · firmware {firmware}")
            else:
                self.events.put("DEMO · synthetic data · no camera measurements")
            while not self.stop_event.is_set():
                while not self.commands.empty():
                    self._execute(camera, *self.commands.get_nowait())
                if self.demo:
                    h, w = (120, 160) if self.model == "p1" else (192, 256)
                    y, x = np.mgrid[:h, :w]
                    t = time.monotonic()
                    temp = (
                        20
                        + x / w * 8
                        + 35
                        * np.exp(
                            -((x - w / 2 - 25 * np.sin(t)) ** 2 + (y - h / 2) ** 2)
                            / 180
                        )
                    )
                    raw = np.rint((temp + 273.15) * 64).astype(np.uint16)
                    brightness = np.clip((temp - 20) * 5, 0, 255).astype(np.uint8)
                    self.stop_event.wait(0.04)
                else:
                    assert camera is not None
                    try:
                        brightness, raw = camera.read_frame_both()
                    except FrameMarkerMismatchError:
                        continue
                    if raw is None or brightness is None:
                        self.stop_event.wait(0.01)
                        continue
                self.publish(Frame(raw.copy(), brightness.copy(), time.monotonic()))
        except Exception as exc:
            if not self.stop_event.is_set():
                self.events.put(f"Disconnected / error: {exc}")
                logging.warning(
                    "Acquisition stopped: %s",
                    exc,
                    exc_info=logging.getLogger().isEnabledFor(logging.DEBUG),
                )
        finally:
            if camera is not None:
                try:
                    camera.disconnect()
                except Exception as exc:
                    self.events.put(f"USB cleanup: {exc}")
            # Never leave a command caller waiting on a worker that has gone.
            while True:
                try:
                    item = self.commands.get_nowait()
                except queue.Empty:
                    break
                reply = item[2] if len(item) > 2 else None
                if reply is not None and not reply.done():
                    reply.set_exception(RuntimeError("Camera worker stopped"))

    def _execute(self, camera, command, value, reply=None):
        """Run one queued control command; ``reply`` is an optional Future."""
        if camera is None or command not in ("shutter", "gain"):
            if reply is not None:
                reply.set_exception(
                    RuntimeError("No camera (demo mode)")
                    if camera is None
                    else ValueError(f"Unknown camera command: {command}")
                )
            return
        try:
            if command == "shutter":
                camera.trigger_shutter()
            else:
                camera.set_gain_mode(GainMode[value])
                self.gain = value
            self.events.put(f"Applied: {command} {value or ''}")
            if reply is not None:
                reply.set_result(f"Applied: {command} {value or ''}".strip())
        except usb.core.USBTimeoutError as exc:
            self.events.put(f"Command timed out: {command}; awaiting frames")
            if reply is not None:
                reply.set_exception(exc)
        except Exception as exc:
            if reply is None:
                raise
            # A caller that asked for a reply gets the error; the stream continues.
            self.events.put(f"Command failed: {command}: {exc}")
            reply.set_exception(exc)
