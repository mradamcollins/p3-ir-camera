"""Control socket contracts: exact native measurements, files, errors, ownership."""

from concurrent.futures import Future

import csv
import json
import os
import socket
import stat
import threading
import time

import cv2
import numpy as np
import pytest

from p3_thermal import client
from p3_thermal.acquisition import Acquisition, Frame
from p3_thermal.analysis import AnalysisState, Region
from p3_thermal.control import ControlServer, FrameTap, Service, WorkerController
from p3_thermal.export import load_snapshot


H, W = 192, 256


def raw_from_celsius(celsius):
    return np.rint((np.asarray(celsius, np.float64) + 273.15) * 64).astype(np.uint16)


def scene(offset=0.0):
    """20 °C background with a 60 °C pixel at (x=200, y=50) and 10 °C at (5, 7)."""
    celsius = np.full((H, W), 20.0 + offset)
    celsius[50, 200] = 60.0 + offset
    celsius[7, 5] = 10.0 + offset
    celsius[100:110, 30:40] = 35.0 + offset
    return celsius


def frame(offset=0.0):
    raw = raw_from_celsius(scene(offset))
    return Frame(raw, np.zeros((H, W), np.uint8), time.monotonic())


class FakeController:
    def __init__(self, analysis=None):
        self._analysis = analysis
        self.commands = []

    def status(self):
        return {"model": "p3", "gui": self._analysis is not None}

    def command(self, name, value, timeout=15.0):
        self.commands.append((name, value))
        return f"Applied: {name}"

    def analysis(self):
        return self._analysis

    def metadata(self):
        return {"snapshot_version": 2, "model": "p3", "demo": True}


def feeder(tap, stop, offset_step=0.0):
    offset = 0.0
    while not stop.is_set():
        tap.submit(frame(offset))
        offset += offset_step
        time.sleep(0.005)


@pytest.fixture
def service(tmp_path):
    tap = FrameTap()
    tap.submit(frame())
    return Service(tap, FakeController(), output_dir=tmp_path)


@pytest.fixture
def live(tmp_path):
    """Service whose tap keeps receiving frames, for averaging and watch."""
    tap = FrameTap()
    stop = threading.Event()
    thread = threading.Thread(target=feeder, args=(tap, stop), daemon=True)
    thread.start()
    yield Service(tap, FakeController(), output_dir=tmp_path)
    stop.set()
    thread.join()


def ok(reply):
    assert reply["ok"], reply
    return reply


def test_spot_is_exact_native_temperature(service):
    reply = ok(service.handle({"op": "spot", "x": 200, "y": 50}))
    assert reply["celsius"] == pytest.approx(60.0, abs=1 / 64)
    assert reply["frames"] == 1 and reply["shape"] == [H, W]
    assert reply["mean_3x3"] == pytest.approx((60 + 8 * 20) / 9, abs=0.01)


def test_region_and_stats_locate_hottest_and_coldest(service):
    reply = ok(service.handle({"op": "region", "x0": 30, "y0": 100, "x1": 39, "y1": 109}))
    assert reply["count"] == 100
    assert reply["mean"] == pytest.approx(35.0, abs=1 / 64)
    stats = ok(service.handle({"op": "stats"}))
    assert stats["max_at"] == [200, 50] and stats["min_at"] == [5, 7]
    assert stats["max"] == pytest.approx(60.0, abs=1 / 64)
    circle = ok(
        service.handle({"op": "region", "kind": "circle", "x0": 200, "y0": 50, "x1": 202, "y1": 50})
    )
    assert circle["max_at"] == [200, 50]


def test_average_uses_new_frames(live):
    reply = ok(live.handle({"op": "spot", "x": 0, "y": 0, "avg": 8}))
    assert reply["frames"] == 8
    assert reply["celsius"] == pytest.approx(20.0, abs=1 / 64)


def test_frame_files_round_trip(service, tmp_path):
    reply = ok(service.handle({"op": "frame"}))
    data = np.load(reply["path"])
    assert data.dtype == np.float32 and data[50, 200] == pytest.approx(60.0, abs=1 / 64)
    native = ok(service.handle({"op": "frame", "raw": True, "path": str(tmp_path / "n.npy")}))
    np.testing.assert_array_equal(np.load(native["path"]), raw_from_celsius(scene()))
    averaged_raw = service.handle({"op": "frame", "raw": True, "avg": 2})
    assert not averaged_raw["ok"] and "avg=1" in averaged_raw["error"]


def test_image_is_png_with_known_geometry(service):
    reply = ok(service.handle({"op": "image", "scale": 2}))
    image = cv2.imread(reply["path"])
    assert image is not None
    margin = reply["margin_px"]
    assert image.shape[0] >= H * 2 + margin
    assert image.shape[1] == W * 2 + margin + 140  # legend strip
    assert reply["max_at"] == [200, 50] and reply["range"][1] == pytest.approx(60.0, abs=0.01)


def test_snapshot_opens_in_viewer_and_refuses_overwrite(service, tmp_path):
    path = tmp_path / "board.npz"
    ok(service.handle({"op": "snapshot", "path": str(path)}))
    loaded, metadata = load_snapshot(path)
    np.testing.assert_array_equal(loaded.raw, raw_from_celsius(scene()))
    assert metadata["model"] == "p3"
    reply = service.handle({"op": "snapshot", "path": str(path)})
    assert not reply["ok"] and "exists" in reply["error"]


def test_watch_writes_csv_time_series(tmp_path):
    tap = FrameTap()
    stop = threading.Event()
    thread = threading.Thread(target=feeder, args=(tap, stop, 0.01), daemon=True)
    thread.start()
    try:
        while tap.latest()[1] is None:
            time.sleep(0.01)
        service = Service(tap, FakeController(), output_dir=tmp_path)
        reply = ok(
            service.handle(
                {
                    "op": "watch",
                    "duration": 0.3,
                    "interval": 0.05,
                    "regions": [
                        {"kind": "rect", "x0": 30, "y0": 100, "x1": 39, "y1": 109},
                        {"kind": "spot", "x": 200, "y": 50, "name": "hot"},
                    ],
                }
            )
        )
    finally:
        stop.set()
        thread.join()
    with open(reply["path"], newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0][:4] == ["t_s", "region0_mean", "region0_max", "region0_min"]
    assert "hot_mean" in rows[0] and len(rows) - 1 == reply["samples"] >= 3
    assert reply["summary"]["hot"]["change"] > 0  # the scene warms each frame


def test_gui_rois_use_gui_correction(tmp_path):
    analysis = AnalysisState(regions=[Region("pad", "Rectangle", (30, 100), (39, 109)),
                                      Region("pin", "Spot", (200, 50), (200, 50))])
    tap = FrameTap()
    tap.submit(frame())
    service = Service(tap, FakeController(analysis), output_dir=tmp_path)
    reply = ok(service.handle({"op": "rois"}))
    pad, pin = reply["regions"]
    assert pad["name"] == "pad" and pad["mean"] == pytest.approx(35.0, abs=1 / 64)
    assert pin["celsius"] == pytest.approx(60.0, abs=1 / 64)
    assert reply["corrected"] is False
    headless = Service(tap, FakeController(None), output_dir=tmp_path)
    assert not headless.handle({"op": "rois"})["ok"]


@pytest.mark.parametrize(
    "request_, message",
    [
        ({"op": "nope"}, "Unknown op"),
        ({"op": "spot", "x": W, "y": 0}, "'x'"),
        ({"op": "spot", "x": 1.5, "y": 0}, "'x'"),
        ({"op": "spot", "x": True, "y": 0}, "'x'"),
        ({"op": "gain", "mode": "AUTO"}, "AUTO"),
        ({"op": "region", "kind": "blob", "x0": 0, "y0": 0, "x1": 1, "y1": 1}, "kind"),
        ({"op": "frame", "path": "/nonexistent-dir/x.npy"}, "Directory"),
        ({"op": "frame", "path": "out.txt"}, ".npy"),
        ({"op": "stats", "avg": 0}, "'avg'"),
        ([1, 2], "object"),
    ],
)
def test_bad_requests_are_reported_not_raised(service, request_, message):
    reply = service.handle(request_)
    assert not reply["ok"] and message in reply["error"]


def test_no_frames_is_a_clear_error(tmp_path):
    service = Service(FrameTap(), FakeController(), output_dir=tmp_path)
    reply = service.handle({"op": "spot", "x": 0, "y": 0})
    assert not reply["ok"] and "No frames" in reply["error"]


def test_commands_route_to_controller(service):
    assert ok(service.handle({"op": "gain", "mode": "high"}))["gain"] == "HIGH"
    ok(service.handle({"op": "shutter"}))
    assert service.controller.commands == [("gain", "HIGH"), ("shutter", None)]


class FakeCamera:
    def __init__(self):
        self.calls = []

    def set_gain_mode(self, mode):
        self.calls.append(("gain", mode.name))

    def trigger_shutter(self):
        self.calls.append(("shutter",))


def test_acquisition_command_replies():
    worker, camera = Acquisition(), FakeCamera()
    reply = Future()
    worker._execute(camera, "gain", "HIGH", reply)
    assert reply.result(0) == "Applied: gain HIGH" and worker.gain == "HIGH"
    unknown = Future()
    worker._execute(camera, "format_flash", None, unknown)
    with pytest.raises(ValueError):
        unknown.result(0)
    worker._execute(camera, "format_flash", None)  # no reply: ignored, not fatal
    assert camera.calls == [("gain", "HIGH")]
    demo = Future()
    worker._execute(None, "shutter", None, demo)
    with pytest.raises(RuntimeError, match="demo"):
        demo.result(0)


@pytest.fixture
def socket_path(tmp_path):
    # AF_UNIX paths are limited to ~108 bytes; pytest tmp paths can be longer.
    path = tmp_path / "c.sock"
    if len(str(path)) > 100:
        pytest.skip("temporary path too long for a Unix socket")
    return path


def test_socket_is_private_single_owner_and_cleaned_up(service, socket_path):
    server = ControlServer(service, socket_path).start()
    try:
        assert stat.S_IMODE(os.stat(socket_path).st_mode) == 0o600
        with pytest.raises(RuntimeError, match="Another viewer"):
            ControlServer(service, socket_path).start()
        reply = client.request({"op": "spot", "x": 200, "y": 50}, socket_path, 5)
        assert reply["celsius"] == pytest.approx(60.0, abs=1 / 64)
        with socket.socket(socket.AF_UNIX) as raw, raw.makefile("rwb") as stream:
            raw.connect(str(socket_path))
            stream.write(b"not json\n{\"op\": \"status\"}\n")
            stream.flush()
            assert "Invalid JSON" in json.loads(stream.readline())["error"]
            assert json.loads(stream.readline())["ok"]
    finally:
        server.close()
    assert not socket_path.exists()


def test_stale_socket_is_replaced(service, socket_path):
    stale = socket.socket(socket.AF_UNIX)
    stale.bind(str(socket_path))
    stale.close()  # file remains, nobody listening
    server = ControlServer(service, socket_path).start()
    try:
        assert client.request({"op": "status"}, socket_path, 5)["ok"]
    finally:
        server.close()


def test_demo_acquisition_end_to_end(socket_path, capsys):
    tap = FrameTap()
    worker = Acquisition(demo=True)
    worker.tap = tap
    controller = WorkerController(lambda: worker, "p3", True)
    server = ControlServer(Service(tap, controller, socket_path.parent), socket_path).start()
    worker.start()
    try:
        tap.wait_newer(0, 5)
        status = client.request({"op": "status"}, socket_path, 5)
        assert status["demo"] and status["camera_connected"] and status["shape"] == [H, W]
        stats = client.request({"op": "stats", "avg": 3}, socket_path, 10)
        assert stats["ok"] and 50 < stats["max"] < 65  # demo hotspot ~20 + 35 °C
        shutter = client.request({"op": "shutter"}, socket_path, 10)
        assert not shutter["ok"] and "demo" in shutter["error"]
        assert client.main(["--socket", str(socket_path), "spot", "1", "1"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"]
    finally:
        worker.stop_event.set()
        worker.join(5)
        server.close()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({}, "non-empty"),
        ({"clahe": "yes"}, "'clahe'"),
        ({"clahe": 1}, "'clahe'"),
        ({"range": [30, 20]}, "greater"),
        ({"range": [20]}, "auto"),
        ({"range": "fixed"}, "auto"),
        ({"rotation_quarters_ccw": 4}, "rotation"),
        ({"temporal_weight": 0.0}, "temporal_weight"),
        ({"dde_strength": 9}, "dde_strength"),
        ({"isotherm": {"color": "magenta"}}, "#FF00FF"),
        ({"isotherm": {"size": 3}}, "Unknown isotherm"),
        ({"sharpen": True}, "Unknown display setting"),
    ],
)
def test_display_changes_are_type_checked(changes, message):
    from p3_thermal.control import RequestError, _display_changes

    with pytest.raises(RequestError, match=message):
        _display_changes(changes)


def test_display_changes_normalize():
    from p3_thermal.control import _display_changes, _radiometry_changes

    assert _display_changes(
        {"range": [20, 35], "clahe": True, "isotherm": {"color": "#ff00aa", "min": 40}}
    ) == {"range": [20.0, 35.0], "clahe": True, "isotherm": {"color": "#FF00AA", "min": 40.0}}
    assert _radiometry_changes({"emissivity": 0.95, "live": False}) == {
        "emissivity": 0.95,
        "live": False,
    }


def test_display_needs_gui_and_client_parses_settings(tmp_path):
    tap = FrameTap()
    tap.submit(frame())
    service = Service(tap, WorkerController(lambda: None, "p3", True), tmp_path)
    for request in (
        {"op": "display"},
        {"op": "radiometry", "set": {"emissivity": 0.9}},
        {"op": "image", "as_shown": True},
    ):
        reply = service.handle(request)
        assert not reply["ok"] and "GUI" in reply["error"]
    args = client._parser().parse_args(
        ["display", "palette=White hot", "clahe=true", "range=[20,35]"]
    )
    assert client._payload(args)["set"] == {
        "palette": "White hot",
        "clahe": True,
        "range": [20, 35],
    }
