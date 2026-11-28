import ctypes
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from avis_runtime import (
    AVIS_PROFILE_FIELDS,
    AVIS_PROFILE_NAME,
    AvisEngineClient,
    AvisFpsMonitor,
    AvisSteeringController,
    AvisDrivableAreaRecoveryController,
    AvisObstacleLaneChangeController,
    AvisModelObstacleLaneChangeController,
    AvisObstacleLaneClassifier,
    AvisCityCrosswalkStopController,
    AvisSimulatorHandbrake,
    AvisReverseBrakeController,
    AvisCombinedVisionProcessor,
    apply_avis_profile,
    build_parser,
    load_avis_profile,
    load_avis_mode_profile,
    normalize_avis_controls,
    normalize_avis_manual_controls,
    select_avis_target_speed,
    select_avis_lane_change_speed,
    _avis_roi_lock_direction,
    _apply_avis_roi_settings,
    _apply_avis_city_crosswalk_settings,
    _create_avis_vision_processor,
    _connect_avis_engine,
    _avis_engine_recvall,
)

from avis_classical_vision import AvisClassicalVisionProcessor
from avis_adaptive_roi import AvisAdaptiveROIController
from avis_dashboard import (
    DASHBOARD_HTML,
    DEFAULT_AVIS_SETTINGS,
    AvisDashboardState,
    create_avis_dashboard_app,
    validate_avis_settings,
)


ROOT = Path(__file__).resolve().parents[1]


def test_avis_lane_change_speed_uses_lower_configured_target_than_normal_minimum():
    assert select_avis_lane_change_speed(8.0, 4.5) == pytest.approx(4.5)
    assert select_avis_lane_change_speed(3.0, 4.5) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        select_avis_lane_change_speed(0.0, 4.5)


def test_avis_fps_monitor_calculates_rolling_rate_and_expires_stale_samples():
    meter = AvisFpsMonitor(window_seconds=2.0)
    meter.record(10.0)
    meter.record(10.1)
    meter.record(10.2)
    assert meter.fps(now=10.2) == pytest.approx(10.0)
    assert meter.fps(now=13.0) == pytest.approx(0.0)


def test_avis_fps_monitor_ignores_non_monotonic_timestamps():
    meter = AvisFpsMonitor(window_seconds=2.0)
    meter.record(5.0)
    meter.record(4.0)
    meter.record(5.1)
    assert meter.fps(now=5.1) == pytest.approx(10.0)


def test_avis_profile_is_a_stable_v2_subset_without_carla_only_settings():
    profiles = json.loads(
        (ROOT / "runtime_profiles.json").read_text(encoding="utf-8")
    )
    stable = profiles["StableV2"]
    avis = profiles[AVIS_PROFILE_NAME]

    assert profiles["_active_profile"] == "StableV2"
    assert set(avis) == set(AVIS_PROFILE_FIELDS)
    assert avis["KP"] == stable["KP"]
    assert avis["KI"] == stable["KI"]
    assert avis["KD"] == stable["KD"]
    assert avis["STEER_LIMIT"] == stable["STEER_LIMIT"]
    assert avis["MAX_STEER_STEP"] == stable["MAX_STEER_STEP"]
    assert avis["CONTROL_LOOP_HZ"] == stable["CONTROL_LOOP_HZ"]
    assert stable["MODEL_PATH"] == "models_and_datasets/lane_and_drivable-area_model.pt"
    assert avis["MODEL_PATH"] == "models_and_datasets/Avis_models/lane_and_drivable-area_model_Avis.pt"
    assert (ROOT / avis["MODEL_PATH"]).is_file()
    assert AvisObstacleLaneClassifier.DEFAULT_PATH == (
        ROOT / "models_and_datasets" / "Avis_models" / "obstacle_and_lane_Avis_model.onnx"
    )
    assert AvisObstacleLaneClassifier.DEFAULT_PATH.is_file()
    assert avis["MIN_SPEED_KMH"] == stable["MIN_SPEED_KMH"]
    assert avis["MAX_SPEED_KMH"] == stable["MAX_SPEED_KMH"]
    assert "LIDAR_ENABLED" not in avis
    assert "CAMERA_X" not in avis
    assert "JUNCTION_MOVEMENT_SEQUENCES" not in avis
    assert "TRAJECTORY_MODEL_ENABLED" not in avis


def test_load_avis_profile_rejects_incomplete_profile(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text(
        json.dumps({AVIS_PROFILE_NAME: {"KP": 0.015}}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="incomplete"):
        load_avis_profile(path)


def test_avis_mode_profiles_are_loaded_independently_from_committed_files():
    city = load_avis_mode_profile("city")
    road = load_avis_mode_profile("road")

    assert city["name"] == "AVIS_StableV2-city"
    assert road["name"] == "AVIS_StableV2-road"
    assert city["settings"]["vision_backend"] == "ultralytics"
    validate_avis_settings(dict(DEFAULT_AVIS_SETTINGS), city["settings"])
    assert city["settings"]["obstacle_detection_enabled"] is False
    assert city["settings"]["obstacle_lane_change_enabled"] is False
    assert city["settings"]["city_crosswalk_enabled"] is True
    assert city["settings"]["city_crosswalk_stop_seconds"] == pytest.approx(3.0)
    assert 0.0 < city["settings"]["cw_top_roi"] < city["settings"]["cw_bottom_roi"] < 1.0
    assert road["settings"]["vision_backend"] == "classical"
    validate_avis_settings(dict(DEFAULT_AVIS_SETTINGS), road["settings"])
    assert road["settings"]["obstacle_detection_enabled"] is True
    assert road["settings"]["obstacle_lane_change_enabled"] is True
    assert road["settings"]["city_crosswalk_enabled"] is False


def test_main_dispatches_city_mode_before_carla_bootstrap():
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    dispatch_index = source.index("_AVIS_ENTRY_FLAGS")
    dispatch_exit_index = source.index("raise SystemExit(avis_main(sys.argv[1:]))")
    carla_bootstrap_index = source.index("configure_carla_api")

    assert dispatch_index < dispatch_exit_index < carla_bootstrap_index
    assert '"--city"' in source
    assert '"--avis-api-path"' in source
    assert 'argument.split("=", 1)[0]' in source


def test_avis_cli_defaults_to_road_and_accepts_city_or_road_flags(monkeypatch):
    from avis_runtime import main as avis_main

    parser = build_parser()
    assert parser.parse_args(["--avis"]).avis_mode is None
    assert parser.parse_args(["--avis", "--road"]).avis_mode == "road"
    assert parser.parse_args(["--avis", "--city"]).avis_mode == "city"
    assert parser.parse_args(["--city", "--avis-api-path", "vendor"]).avis_mode == "city"

    selected = []
    monkeypatch.setattr(
        "avis_runtime.run_avis",
        lambda args: selected.append((args.avis, args.avis_mode)) or 0,
    )
    assert avis_main(["--avis"]) == 0
    assert avis_main(["--road"]) == 0
    assert avis_main(["--city"]) == 0
    assert avis_main(["--avis-api-path", "vendor"]) == 0
    assert selected == [(True, "road"), (True, "road"), (True, "city"), (True, "road")]


def test_city_crosswalk_stop_uses_confirmed_roi_event_and_five_second_dwell():
    controller = AvisCityCrosswalkStopController()
    crosswalk = {
        "line_present": True,
        "detected": True,
        "line": (20, 80, 300, 85),
        "length_ratio": 0.72,
    }

    pending = controller.update(
        crosswalk, enabled=True, stop_seconds=5.0,
        rearm_clear_seconds=1.0, observation_id=1,
        observation_timestamp=10.0, now=10.0,
    )
    assert pending["active"] is True
    assert pending["just_activated"] is True
    assert pending["remaining_seconds"] == pytest.approx(5.0)
    assert pending["line_present"] is True
    assert pending["detected"] is True

    waiting = controller.update(
        crosswalk, enabled=True, stop_seconds=5.0,
        rearm_clear_seconds=1.0, observation_id=2,
        observation_timestamp=12.5, now=12.5,
    )
    assert waiting["active"] is True
    assert waiting["remaining_seconds"] == pytest.approx(2.5)

    complete = controller.update(
        crosswalk, enabled=True, stop_seconds=5.0,
        rearm_clear_seconds=1.0, observation_id=3,
        observation_timestamp=15.0, now=15.0,
    )
    assert complete["active"] is False
    assert complete["reason"] == "crosswalk_stop_complete"
    assert complete["cooldown_active"] is True
    assert complete["cooldown_remaining_seconds"] == pytest.approx(5.0)

    still_cooling_down = controller.update(
        crosswalk, enabled=True, stop_seconds=5.0,
        rearm_clear_seconds=1.0, observation_id=4,
        observation_timestamp=19.9, now=19.9,
    )
    assert still_cooling_down["active"] is False
    assert still_cooling_down["cooldown_active"] is True
    assert still_cooling_down["cooldown_remaining_seconds"] == pytest.approx(0.1)

    cooldown_complete = controller.update(
        crosswalk, enabled=True, stop_seconds=5.0,
        rearm_clear_seconds=1.0, observation_id=5,
        observation_timestamp=20.0, now=20.0,
    )
    assert cooldown_complete["active"] is False
    assert cooldown_complete["cooldown_active"] is False


def test_city_crosswalk_treats_point_three_kmh_as_stopped():
    controller = AvisCityCrosswalkStopController()
    marked = {"line_present": True, "detected": True, "line": (0, 40, 250, 40), "length_ratio": 0.8}
    options = {"enabled": True, "stop_seconds": 5.0, "rearm_clear_seconds": 1.0}

    braking = controller.update(
        marked, observation_id=1, observation_timestamp=1.0,
        current_speed_kmh=0.31, now=1.0, **options
    )
    assert braking["active"] is True
    assert braking["waiting_for_stop"] is True

    stopped = controller.update(
        marked, observation_id=2, observation_timestamp=1.1,
        current_speed_kmh=0.3, now=1.1, **options
    )
    assert stopped["active"] is True
    assert stopped["waiting_for_stop"] is False
    assert stopped["stop_confirmed"] is True
    assert stopped["remaining_seconds"] == pytest.approx(5.0)


def test_city_crosswalk_five_second_dwell_starts_only_after_vehicle_stops():
    controller = AvisCityCrosswalkStopController()
    marked = {"line_present": True, "detected": True, "line": (0, 40, 250, 40), "length_ratio": 0.8}
    options = {"enabled": True, "stop_seconds": 5.0, "rearm_clear_seconds": 1.0}

    braking = controller.update(
        marked, observation_id=1, observation_timestamp=1.0,
        current_speed_kmh=15.0, now=1.0, **options
    )
    assert braking["active"] is True
    assert braking["waiting_for_stop"] is True
    assert braking["stop_confirmed"] is False
    assert braking["remaining_seconds"] == pytest.approx(5.0)

    still_moving = controller.update(
        marked, observation_id=2, observation_timestamp=4.0,
        current_speed_kmh=3.0, now=4.0, **options
    )
    assert still_moving["active"] is True
    assert still_moving["waiting_for_stop"] is True
    assert still_moving["remaining_seconds"] == pytest.approx(5.0)

    stopped = controller.update(
        marked, observation_id=3, observation_timestamp=5.0,
        current_speed_kmh=0.0, now=5.0, **options
    )
    assert stopped["active"] is True
    assert stopped["waiting_for_stop"] is False
    assert stopped["stop_confirmed"] is True
    assert stopped["remaining_seconds"] == pytest.approx(5.0)

    four_seconds_later = controller.update(
        marked, observation_id=4, observation_timestamp=9.0,
        current_speed_kmh=0.0, now=9.0, **options
    )
    assert four_seconds_later["active"] is True
    assert four_seconds_later["remaining_seconds"] == pytest.approx(1.0)

    complete = controller.update(
        marked, observation_id=5, observation_timestamp=10.0,
        current_speed_kmh=0.0, now=10.0, **options
    )
    assert complete["active"] is False
    assert complete["reason"] == "crosswalk_stop_complete"
    assert complete["cooldown_remaining_seconds"] == pytest.approx(5.0)


def test_city_crosswalk_does_not_retrigger_until_five_second_cooldown_and_clear_evidence():
    controller = AvisCityCrosswalkStopController()
    marked = {"line_present": True, "detected": True, "line": (0, 40, 250, 40), "length_ratio": 0.8}
    clear = {"line_present": False, "detected": False, "line": None, "length_ratio": 0.0}
    options = {"enabled": True, "stop_seconds": 1.0, "rearm_clear_seconds": 1.0}

    started = controller.update(marked, observation_id=1, observation_timestamp=1.0, now=1.0, **options)
    assert started["active"] is True
    finished = controller.update(marked, observation_id=2, observation_timestamp=2.0, now=2.0, **options)
    assert finished["active"] is False
    assert finished["cooldown_active"] is True

    # The same visible marking cannot start another stop, even after the
    # original dwell ended.
    repeated = controller.update(marked, observation_id=3, observation_timestamp=2.2, now=2.2, **options)
    assert repeated["active"] is False
    assert repeated["trigger_pending"] is False
    assert repeated["cooldown_active"] is True

    # Clear evidence during the cooldown does not release the lock early.
    controller.update(clear, observation_id=4, observation_timestamp=3.0, now=3.0, **options)
    controller.update(clear, observation_id=5, observation_timestamp=4.1, now=4.1, **options)
    before_cooldown_end = controller.update(
        clear, observation_id=6, observation_timestamp=6.9, now=6.9, **options
    )
    assert before_cooldown_end["active"] is False
    assert before_cooldown_end["cooldown_active"] is True

    # Once the five-second lock expires, clear evidence has already been
    # present for at least the configured rearm interval.
    rearmed = controller.update(clear, observation_id=7, observation_timestamp=7.0, now=7.0, **options)
    assert rearmed["cooldown_active"] is False
    next_crosswalk = controller.update(
        marked, observation_id=8, observation_timestamp=7.1, now=7.1, **options
    )
    assert next_crosswalk["active"] is True
    assert next_crosswalk["just_activated"] is True


def test_city_crosswalk_stop_can_be_disabled_and_resets_active_stop():
    controller = AvisCityCrosswalkStopController()
    marked = {"line_present": True, "detected": True, "line": (0, 40, 250, 40), "length_ratio": 0.8}
    active = controller.update(marked, enabled=True, observation_id=1, observation_timestamp=1.0, now=1.0)
    assert active["active"] is True
    disabled = controller.update(marked, enabled=False, observation_id=2, now=1.1)
    assert disabled["active"] is False
    assert disabled["enabled"] is False


def test_avis_combined_vision_processor_skips_classifier_when_disabled():
    class LaneProcessor:
        def detect(self, semantic_frame, rgb_frame=None):
            return {"error": 0.0, "junction_roi": {"line_present": True, "detected": True}}

    processor = AvisCombinedVisionProcessor(LaneProcessor(), obstacle_classifier=None)
    result = processor.detect(np.zeros((32, 32, 3), dtype=np.uint8))
    assert result["junction_roi"]["detected"] is True
    assert "obstacle_classifier" not in result


def test_avis_city_crosswalk_settings_apply_carla_detector_config_only_when_city_enabled():
    config = SimpleNamespace()
    settings = {
        "city_crosswalk_enabled": True,
        "cw_top_roi": 0.51,
        "cw_bottom_roi": 0.91,
        "cw_left_roi": 0.12,
        "cw_right_roi": 0.88,
        "city_crosswalk_min_line_length_ratio": 0.42,
        "city_crosswalk_max_line_angle_deg": 10.0,
        "city_crosswalk_confirm_frames": 3,
        "city_crosswalk_rearm_clear_seconds": 1.5,
    }
    assert _apply_avis_city_crosswalk_settings(config, settings, city_mode=True) is True
    assert config.JUNCTION_DETECTION_MODE == "crosswalk_roi"
    assert config.CW_TOP_ROI == pytest.approx(0.51)
    assert config.CW_BOTTOM_ROI == pytest.approx(0.91)
    assert config.CW_LEFT_ROI == pytest.approx(0.12)
    assert config.CW_RIGHT_ROI == pytest.approx(0.88)
    assert config.JUNCTION_ROI_MIN_LINE_LENGTH_RATIO == pytest.approx(0.42)
    assert config.JUNCTION_ROI_MAX_LINE_ANGLE_DEG == pytest.approx(10.0)
    assert config.JUNCTION_ROI_CONFIRM_FRAMES == 3
    assert config.JUNCTION_ROI_REARM_CLEAR_SECONDS == pytest.approx(1.5)
    assert _apply_avis_city_crosswalk_settings(config, settings, city_mode=False) is False
    assert config.JUNCTION_DETECTION_MODE == "model"


def test_apply_avis_roi_settings_restores_all_roi_and_shared_geometry_values():
    config = SimpleNamespace(
        LL_TOP_ROI=0.0,
        LL_BOTTOM_ROI=1.0,
        LL_LEFT_ROI=0.0,
        LL_RIGHT_ROI=1.0,
        RL_TOP_ROI=0.0,
        RL_BOTTOM_ROI=1.0,
        RL_LEFT_ROI=0.0,
        RL_RIGHT_ROI=1.0,
        MIN_SIDE_PIXELS=80,
        FALLBACK_LANE_OFFSET_RATIO=0.18,
        LANE_CENTER_SMOOTH_ALPHA=0.35,
    )
    _apply_avis_roi_settings(
        config,
        {
            "ll_top_roi": 0.61,
            "ll_bottom_roi": 0.74,
            "ll_left_roi": 0.10,
            "ll_right_roi": 0.34,
            "rl_top_roi": 0.60,
            "rl_bottom_roi": 0.73,
            "rl_left_roi": 0.65,
            "rl_right_roi": 0.89,
            "min_side_pixels": 16,
            "lane_offset_ratio": 0.15,
            "center_smoothing": 0.28,
        },
    )

    assert config.LL_TOP_ROI == pytest.approx(0.61)
    assert config.LL_BOTTOM_ROI == pytest.approx(0.74)
    assert config.LL_LEFT_ROI == pytest.approx(0.10)
    assert config.LL_RIGHT_ROI == pytest.approx(0.34)
    assert config.RL_TOP_ROI == pytest.approx(0.60)
    assert config.RL_BOTTOM_ROI == pytest.approx(0.73)
    assert config.RL_LEFT_ROI == pytest.approx(0.65)
    assert config.RL_RIGHT_ROI == pytest.approx(0.89)
    assert config.MIN_SIDE_PIXELS == pytest.approx(16.0)
    assert config.FALLBACK_LANE_OFFSET_RATIO == pytest.approx(0.15)
    assert config.LANE_CENTER_SMOOTH_ALPHA == pytest.approx(0.28)


def test_apply_avis_profile_only_applies_supported_keys():
    config = SimpleNamespace(
        KP=0.0,
        MODEL_PATH="models_and_datasets/lane_and_drivable-area_model.pt",
        LIDAR_ENABLED=True,
    )
    apply_avis_profile(
        {
            "KP": 0.02,
            "MODEL_PATH": "models_and_datasets/Avis_models/lane_and_drivable-area_model_Avis.pt",
            "LIDAR_ENABLED": False,
        },
        config,
    )

    assert config.KP == 0.02
    assert config.MODEL_PATH == "models_and_datasets/Avis_models/lane_and_drivable-area_model_Avis.pt"
    assert config.LIDAR_ENABLED is True


@pytest.mark.parametrize(
    ("throttle", "steering", "expected"),
    [
        (0.5, 0.25, (50, 25)),
        (2.0, -2.0, (100, -100)),
        (-1.0, 0.0, (0, 0)),
        (0.0, 0.755, (0, 76)),
    ],
)
def test_normalize_avis_controls(throttle, steering, expected):
    assert normalize_avis_controls(throttle, steering) == expected


def test_normalize_avis_controls_rejects_non_finite_values():
    with pytest.raises(ValueError):
        normalize_avis_controls(float("nan"), 0.0)


def test_avis_steering_controller_preserves_stable_v2_rate_limit():
    controller = AvisSteeringController(
        kp=0.015,
        ki=0.0,
        kd=0.002,
        steer_limit=0.75,
        max_steer_step=0.10,
    )

    first = controller.update(100.0)
    second = controller.update(100.0)

    assert first == pytest.approx(0.10)
    assert second == pytest.approx(0.20)
    assert abs(controller.update(10000.0)) <= 0.75


def test_avis_speed_target_matches_stable_v2_turn_reduction():
    assert select_avis_target_speed(0.0, 8.0, 25.0) == pytest.approx(25.0)
    assert select_avis_target_speed(0.15, 8.0, 25.0) == pytest.approx(25.0)
    assert select_avis_target_speed(0.70, 8.0, 25.0) == pytest.approx(8.0)


class FakeSocket:
    def __init__(self):
        self.sent = []
        self.closed = False

    def sendall(self, payload):
        if self.closed:
            raise OSError("socket is closed")
        self.sent.append(payload)

    def close(self):
        self.closed = True


class FakeCar:
    def __init__(self):
        self.sock = FakeSocket()
        self.speed_commands = []
        self.steering_commands = []
        self.sensor_angle = None
        self.stopped = False

    def connect(self, host, port):
        self.host = host
        self.port = port
        return True

    def setSpeed(self, value):
        self.speed_commands.append(value)

    def setSteering(self, value):
        self.steering_commands.append(value)

    def setSensorAngle(self, value):
        self.sensor_angle = value

    def getData(self):
        return None

    def getImage(self):
        return None

    def getSpeed(self):
        return 0

    def getSensors(self):
        return [100, 100, 100]

    def stop(self):
        self.stopped = True


def test_avis_simulator_handbrake_clears_ui_selection_and_restores_focus_while_held():
    class FakeKernel32:
        def GetCurrentThreadId(self):
            return 111

        def OpenProcess(self, _access, _inherit, process_id):
            return process_id

        def QueryFullProcessImageNameW(self, _process, _flags, buffer, size):
            buffer.value = r"C:\\Program Files\\AVIS Engine\\AVIS Engine.exe"
            return 1

        def CloseHandle(self, _handle):
            return 1

    class FakeUser32:
        def __init__(self):
            self.foreground = 10
            self.events = []
            self.focus_history = []
            self.windows = {10: "Browser", 20: "AVIS Engine"}
            self.visible = {10: True, 20: True}
            self.rect = (100, 100, 1100, 700)
            self.cursor = (35, 45)
            self.click_position = None

        def EnumWindows(self, callback, parameter):
            for hwnd in self.windows:
                if not callback(hwnd, parameter):
                    break
            return 1

        def IsWindowVisible(self, hwnd):
            return self.visible.get(hwnd, False)

        def GetWindowTextLengthW(self, hwnd):
            return len(self.windows.get(hwnd, ""))

        def GetWindowTextW(self, hwnd, buffer, _length):
            buffer.value = self.windows.get(hwnd, "")
            return len(buffer.value)

        def GetWindowThreadProcessId(self, hwnd, process_id):
            if process_id is not None:
                process_id._obj.value = hwnd + 1000
            return hwnd + 100

        def GetForegroundWindow(self):
            return self.foreground

        def ShowWindow(self, _hwnd, _command):
            return 1

        def AttachThreadInput(self, _current, _target, _attach):
            return 1

        def BringWindowToTop(self, _hwnd):
            return 1

        def SetForegroundWindow(self, hwnd):
            self.foreground = hwnd
            self.focus_history.append(hwnd)
            return 1

        def SetActiveWindow(self, hwnd):
            return hwnd

        def SetFocus(self, hwnd):
            return hwnd

        def IsWindow(self, hwnd):
            return hwnd in self.windows

        def GetWindowRect(self, hwnd, rect_ptr):
            assert hwnd == 20
            rect = rect_ptr._obj
            rect.left, rect.top, rect.right, rect.bottom = self.rect
            return 1

        def GetCursorPos(self, point_ptr):
            point_ptr._obj.x, point_ptr._obj.y = self.cursor
            return 1

        def SetCursorPos(self, x, y):
            self.cursor = (int(x), int(y))
            return 1

        def SendInput(self, count, pointer, _size):
            input_type = AvisSimulatorHandbrake._keyboard_input_type()[0]
            events = ctypes.cast(pointer, ctypes.POINTER(input_type))
            for index in range(count):
                event = events[index]
                if event.type == AvisSimulatorHandbrake.INPUT_KEYBOARD:
                    self.events.append(("key", event.ki.wVk, event.ki.dwFlags))
                else:
                    self.events.append(("mouse", event.mi.dwFlags))
                    if event.mi.dwFlags == 0x0002:
                        self.click_position = self.cursor
            return count

    fake_user32 = FakeUser32()
    controller = AvisSimulatorHandbrake(
        user32=fake_user32,
        kernel32=FakeKernel32(),
    )

    assert controller.available is True
    assert controller.set_active(True) is True
    assert controller.held is True
    # AVIS receives the Space keydown only after a click in the scene clears
    # any selected Mode toggle, preventing Unity UI from switching to Manual.
    assert fake_user32.events == [
        ("mouse", 0x0002),
        ("mouse", 0x0004),
        ("key", AvisSimulatorHandbrake.VK_SPACE, 0),
    ]
    assert fake_user32.click_position[0] > fake_user32.rect[0] + 0.8 * (
        fake_user32.rect[2] - fake_user32.rect[0]
    )
    assert fake_user32.cursor == (35, 45)
    # Keep AVIS focused while Space is held so Unity continues to receive the
    # handbrake axis; the selected Mode toggle has already been cleared.
    assert fake_user32.foreground == 20

    # Repeated control ticks do not refocus AVIS or generate repeated key presses.
    focus_count = len(fake_user32.focus_history)
    assert controller.set_active(True) is True
    assert len(fake_user32.focus_history) == focus_count
    assert len(fake_user32.events) == 3

    controller.release()
    assert controller.held is False
    assert fake_user32.events[-1] == (
        "key", AvisSimulatorHandbrake.VK_SPACE,
        AvisSimulatorHandbrake.KEYEVENTF_KEYUP,
    )
    # The previous application is restored after the matching key-up.
    assert fake_user32.foreground == 10
    assert fake_user32.focus_history[-1] == 10


def test_avis_simulator_handbrake_reports_unavailable_off_windows():
    if os.name == "nt":
        pytest.skip("This test covers the non-Windows fallback only.")
    controller = AvisSimulatorHandbrake()
    assert controller.available is False
    assert controller.set_active(True) is False
    assert controller.held is False


def test_city_reverse_brake_uses_reverse_torque_then_latches_neutral_at_zero():
    controller = AvisReverseBrakeController()

    fast = controller.update(active=True, speed_kmh=15.0)
    assert fast["phase"] == "REVERSE_BRAKING"
    assert fast["command"] == -100
    assert fast["reverse_active"] is True
    assert fast["stop_confirmed"] is False

    medium = controller.update(active=True, speed_kmh=5.0)
    assert medium["command"] == -50

    slow = controller.update(active=True, speed_kmh=1.0)
    assert slow["command"] == -10

    near_stop = controller.update(active=True, speed_kmh=0.4)
    assert near_stop["command"] == -4

    stopped = controller.update(active=True, speed_kmh=0.3)
    assert stopped["phase"] == "NEUTRAL_HOLD"
    assert stopped["command"] == 0
    assert stopped["reverse_active"] is False
    assert stopped["stop_confirmed"] is True

    # Once stopped, another unsigned speed sample must not re-engage reverse.
    hold = controller.update(active=True, speed_kmh=2.0)
    assert hold["phase"] == "NEUTRAL_HOLD"
    assert hold["command"] == 0
    assert hold["reverse_active"] is False

    reset = controller.update(active=False, speed_kmh=0.0)
    assert reset["phase"] == "IDLE"
    assert reset["command"] == 0



def test_city_brake_uses_forward_torque_to_stop_a_reverse_maneuver():
    controller = AvisReverseBrakeController()

    fast = controller.update(
        active=True, speed_kmh=5.0, travel_direction=-1
    )
    assert fast["phase"] == "REVERSE_BRAKING"
    assert fast["command"] == 50
    assert fast["braking_direction"] == -1

    stopped = controller.update(
        active=True, speed_kmh=0.3, travel_direction=-1
    )
    assert stopped["phase"] == "NEUTRAL_HOLD"
    assert stopped["command"] == 0
    assert stopped["stop_confirmed"] is True

def test_city_reverse_brake_fails_safe_when_speed_feedback_is_invalid():
    controller = AvisReverseBrakeController()
    result = controller.update(active=True, speed_kmh=float("nan"))
    assert result["phase"] == "SPEED_UNAVAILABLE"
    assert result["command"] == 0
    assert result["stop_confirmed"] is False


def test_avis_client_accepts_only_negative_reverse_commands_during_braking():
    client = AvisEngineClient(SimpleNamespace(Car=FakeCar), "127.0.0.1", 25001)
    fake_car = client.car

    client.send_control(0.0, 0.0, brake=True, reverse_brake_command=-75)
    assert fake_car.speed_commands[-1] == -75
    assert fake_car.steering_commands[-1] == 0

    # Positive torque is never permitted in the braking branch.
    client.send_control(0.0, 0.0, brake=True, reverse_brake_command=30)
    assert fake_car.speed_commands[-1] == 0
    client.send_control(0.0, 0.0, brake=True, reverse_brake_command=-150)
    assert fake_car.speed_commands[-1] == -100
    client.send_control(0.0, 0.0, brake=True, reverse_brake_command=0)
    assert fake_car.speed_commands[-1] == 0
    client.close()



def test_avis_client_sends_signed_speed_for_reverse_maneuver_steps():
    client = AvisEngineClient(SimpleNamespace(Car=FakeCar), "127.0.0.1", 25001)
    fake_car = client.car

    client.send_control(0.5, 0.25, speed_direction=-1)
    assert fake_car.speed_commands[-1] == -50
    assert fake_car.steering_commands[-1] == 25

    client.send_control(0.4, -0.2, speed_direction=1)
    assert fake_car.speed_commands[-1] == 40
    assert fake_car.steering_commands[-1] == -20

    # Reverse-segment timeout braking must be allowed to use forward torque.
    client.send_control(
        0.0,
        0.0,
        brake=True,
        directional_brake_command=35,
    )
    assert fake_car.speed_commands[-1] == 35
    client.close()

def test_avis_client_never_commands_reverse_during_crosswalk_braking():
    api = SimpleNamespace(Car=FakeCar)
    client = AvisEngineClient(api, "127.0.0.1", 25001)
    fake_car = client.car

    # Without an explicit reverse-brake output, the client remains neutral.
    # The state controller owns the negative command and cuts it at zero speed.
    for speed_kmh in (30.0, 15.0, 8.0, 7.0, 1.0, 0.31, 0.3, 0.2, 0.0):
        client.send_control(0.0, 0.0, brake=True, current_speed_kmh=speed_kmh)
        assert fake_car.speed_commands[-1] == 0
        assert fake_car.steering_commands[-1] == 0
    client.close()


def test_avis_client_maps_controls_and_closes_socket_once():
    api = SimpleNamespace(Car=FakeCar)
    client = AvisEngineClient(api, "127.0.0.1", 25001)

    client.set_sensor_angle(40)
    client.send_control(0.5, -0.25)
    fake_car = client.car
    client.close()
    client.close()

    assert fake_car.sensor_angle == 40
    assert fake_car.speed_commands == [50, 0]
    assert fake_car.steering_commands == [-25, 0]
    assert fake_car.sock.sent[-1] == b"stop"
    assert fake_car.sock.closed is True
    assert fake_car.stopped is False


def test_avis_client_rejects_failed_connection():
    class DisconnectedCar(FakeCar):
        def connect(self, host, port):
            return False

    with pytest.raises(ConnectionError, match="Could not connect"):
        AvisEngineClient(SimpleNamespace(Car=DisconnectedCar), "127.0.0.1", 25001)



def test_avis_client_uses_a_fresh_socket_when_vendor_socket_is_class_shared():
    import socket

    shared_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    class SharedSocketCar(FakeCar):
        def __init__(self):
            super().__init__()
            # Simulate the official AVIS API's class-level Car.sock.
            del self.sock

    SharedSocketCar.sock = shared_socket
    client = AvisEngineClient(
        SimpleNamespace(Car=SharedSocketCar), "127.0.0.1", 25001
    )
    try:
        assert client.car.sock is not shared_socket
        assert client.connected is True
        client.close()
        # Closing this client must not poison the class-level socket used as
        # the template for a future Car() instance.
        assert shared_socket.fileno() >= 0
    finally:
        client.close()
        shared_socket.close()


def test_avis_engine_recvall_raises_when_server_closes_tcp_stream():
    import socket

    receiver, peer = socket.socketpair()
    try:
        peer.close()
        with pytest.raises(ConnectionError, match="closed the TCP connection"):
            _avis_engine_recvall(receiver)
    finally:
        receiver.close()
        peer.close()


def test_avis_client_marks_connection_lost_when_control_write_fails():
    class BrokenControlCar(FakeCar):
        def setSpeed(self, value):
            raise OSError("AVIS Engine server stopped")

    client = AvisEngineClient(SimpleNamespace(Car=BrokenControlCar), "127.0.0.1", 25001)

    # A failed write is recorded as a disconnected state instead of escaping
    # into run_avis and terminating the application.
    client.send_control(0.0, 0.0)
    assert client.connected is False
    with pytest.raises(RuntimeError, match="not active"):
        client.read_data()
    client.close()


def test_avis_client_marks_connection_lost_when_data_read_fails():
    class BrokenReadCar(FakeCar):
        def getData(self):
            raise OSError("AVIS Engine server stopped")

    client = AvisEngineClient(SimpleNamespace(Car=BrokenReadCar), "127.0.0.1", 25001)

    with pytest.raises(OSError, match="server stopped"):
        client.read_data()
    assert client.connected is False
    client.close()


def test_connect_avis_engine_initializes_controls_and_sensor_angle():
    api = SimpleNamespace(Car=FakeCar)
    client = _connect_avis_engine(api, "127.0.0.1", 25001, 35)

    assert client.connected is True
    assert client.car.sensor_angle == 35
    assert client.car.speed_commands == [0]
    assert client.car.steering_commands == [0]
    client.close()


def test_normalize_avis_manual_controls_supports_forward_and_reverse():
    assert normalize_avis_manual_controls(0.5, -0.25) == (50, -25)
    assert normalize_avis_manual_controls(-0.4, 0.6) == (-40, 60)


def test_avis_dashboard_persists_only_avis_settings_and_validates_updates(tmp_path):
    settings_path = tmp_path / "avis_settings.json"
    state = AvisDashboardState(settings_path=settings_path)

    updated = state.update_settings(
        {"vision_backend": "classical", "canny_low": 45, "canny_high": 135}
    )
    assert updated["vision_backend"] == "classical"
    assert json.loads(settings_path.read_text(encoding="utf-8"))["canny_low"] == 45

    restored = AvisDashboardState(settings_path=settings_path)
    restored_settings, _ = restored.settings_snapshot()
    assert restored_settings["vision_backend"] == "classical"
    assert restored_settings["canny_high"] == 135

    with pytest.raises(ValueError, match="Maximum speed"):
        state.update_settings(
            {"min_speed_kmh": 30, "max_speed_kmh": 20},
            persist=False,
        )


def test_avis_dashboard_has_dedicated_step_based_maneuver_editor_tab():
    assert 'data-panel="maneuvers"' in DASHBOARD_HTML
    assert 'id="panel-maneuvers"' in DASHBOARD_HTML
    assert 'id="maneuverSteps"' in DASHBOARD_HTML
    assert 'id="addManeuverStepButton"' in DASHBOARD_HTML
    assert 'data-maneuver-route="LEFT_90"' in DASHBOARD_HTML
    assert 'data-maneuver-route="RIGHT_90"' in DASHBOARD_HTML
    assert 'id="applyManeuversButton"' in DASHBOARD_HTML
    assert 'id="city_maneuver_sequences_json"' in DASHBOARD_HTML
    assert 'min="-500" max="500"' in DASHBOARD_HTML
    assert "negative = reverse" in DASHBOARD_HTML
    assert "function renderManeuverEditor()" in DASHBOARD_HTML
    assert "city_reverse_brake_phase" in DASHBOARD_HTML
    assert "NEUTRAL HOLD" in DASHBOARD_HTML


def test_avis_dashboard_ui_exposes_every_persisted_setting():
    import re

    ui_keys = set(re.findall(r'data-setting="([^"]+)"', DASHBOARD_HTML))
    # Retain the old profile field for import compatibility, but no longer
    # expose it because sign-frame voting is intentionally disabled.
    assert ui_keys == set(DEFAULT_AVIS_SETTINGS) - {"city_junction_sign_confirm_frames"}
    # Text path fields must be collected as strings instead of being discarded
    # by the numeric-only settings serializer.
    assert 'else if (input.type === "text")' in DASHBOARD_HTML
    assert 'id="lane_model_path" data-setting="lane_model_path"' in DASHBOARD_HTML
    assert 'id="obstacle_model_path" data-setting="obstacle_model_path"' in DASHBOARD_HTML


def test_avis_dashboard_apply_settings_never_publishes_or_saves_profile(tmp_path):
    class RecordingGitHubSync:
        def __init__(self):
            self.published = []

        def publish_profile(self, profile):
            self.published.append(json.loads(json.dumps(profile)))
            return {"html_url": "https://github.com/ArvinNotDev/CARLA_Autonomous_driving"}

        def list_profiles(self):
            return ["AVIS_StableV2"]

    sync = RecordingGitHubSync()
    profile_path = tmp_path / "avis_profiles.json"
    state = AvisDashboardState(
        settings_path=tmp_path / "avis_settings.json",
        profile_path=profile_path,
        github_sync=sync,
    )
    client = create_avis_dashboard_app(state).test_client()

    response = client.post(
        "/api/settings",
        json={
            "vision_backend": "classical",
            "lane_model_path": "models_and_datasets/Avis_models/lane_and_drivable-area_model_Avis.pt",
            "obstacle_model_path": "models_and_datasets/Avis_models/obstacle_and_lane_Avis_model.onnx",
            "model_image_size": 640,
            "lane_prob_threshold": 0.73,
            "drivable_prob_threshold": 0.61,
            "obstacle_model_confidence_threshold": 0.97,
            "ll_top_roi": 0.62,
            "rl_right_roi": 0.91,
        },
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["github_synced"] is False
    assert data["profile_name"] == "AVIS_StableV2"
    assert sync.published == []
    assert not profile_path.exists()
    assert data["settings"]["vision_backend"] == "classical"
    assert data["settings"]["ll_top_roi"] == pytest.approx(0.62)


def test_avis_local_settings_and_roi_save_do_not_publish_or_snapshot_profile(tmp_path):
    class RecordingGitHubSync:
        def __init__(self):
            self.published = []

        def publish_profile(self, profile):
            self.published.append(json.loads(json.dumps(profile)))
            return {"html_url": "https://github.com/ArvinNotDev/CARLA_Autonomous_driving"}

    sync = RecordingGitHubSync()
    profile_path = tmp_path / "avis_profiles.json"
    state = AvisDashboardState(
        settings_path=tmp_path / "avis_settings.json",
        profile_path=profile_path,
        github_sync=sync,
    )
    client = create_avis_dashboard_app(state).test_client()

    roi_response = client.post(
        "/api/settings/local",
        json={"cw_top_roi": 0.61, "cw_bottom_roi": 0.90},
    )
    assert roi_response.status_code == 200
    roi_data = roi_response.get_json()
    assert roi_data["github_synced"] is False
    assert roi_data["github_deferred"] is False
    assert sync.published == []
    assert roi_data["settings"]["cw_top_roi"] == pytest.approx(0.61)
    assert roi_data["settings"]["cw_bottom_roi"] == pytest.approx(0.90)

    assert not profile_path.exists()

    # Routine settings application remains local; only Save profile or
    # Publish selected may write to GitHub.
    settings_response = client.post(
        "/api/settings",
        json={"control_loop_hz": 35},
    )
    assert settings_response.status_code == 200
    assert settings_response.get_json()["github_synced"] is False
    assert sync.published == []
    assert not profile_path.exists()
    assert settings_response.get_json()["settings"]["cw_top_roi"] == pytest.approx(0.61)
    assert settings_response.get_json()["settings"]["control_loop_hz"] == pytest.approx(35.0)


def test_avis_dashboard_roi_editor_uses_local_save_and_defers_github_sync():
    assert 'postJson("/api/settings/local",payload)' in DASHBOARD_HTML
    assert "publish a profile explicitly to update GitHub" in DASHBOARD_HTML
    assert 'postJson("/api/maneuvers/apply", updates)' in DASHBOARD_HTML
    assert '$("settingsForm").requestSubmit()' not in DASHBOARD_HTML


def test_avis_dashboard_profile_validator_keeps_model_paths_and_thresholds():
    settings = validate_avis_settings(
        dict(DEFAULT_AVIS_SETTINGS),
        {
            "lane_model_path": "models/custom_lane.pt",
            "obstacle_model_path": "models/custom_classifier.onnx",
            "obstacle_model_confidence_threshold": 0.96,
        },
    )
    assert settings["lane_model_path"] == "models/custom_lane.pt"
    assert settings["obstacle_model_path"] == "models/custom_classifier.onnx"
    assert settings["obstacle_model_confidence_threshold"] == pytest.approx(0.96)

    with pytest.raises(ValueError, match=r"\.pt"):
        validate_avis_settings(dict(DEFAULT_AVIS_SETTINGS), {"lane_model_path": "wrong.onnx"})
    with pytest.raises(ValueError, match=r"\.onnx"):
        validate_avis_settings(dict(DEFAULT_AVIS_SETTINGS), {"obstacle_model_path": "wrong.pt"})


def test_avis_dashboard_connection_status_preserves_telemetry_and_stops_values(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    state.publish_telemetry(
        {
            "connected": True,
            "status": "AUTO",
            "speed_kmh": 12.0,
            "target_speed_kmh": 18.0,
            "throttle": 0.4,
            "steering": -0.2,
            "lane_valid": True,
        }
    )

    state.set_connection_status(False, "AVIS Engine disconnected / reconnecting")
    telemetry = state.snapshot()["telemetry"]

    assert telemetry["connected"] is False
    assert telemetry["status"] == "AVIS Engine disconnected / reconnecting"
    assert telemetry["speed_kmh"] == 0.0
    assert telemetry["target_speed_kmh"] == 0.0
    assert telemetry["throttle"] == 0.0
    assert telemetry["steering"] == 0.0
    assert telemetry["lane_valid"] is False


def test_avis_dashboard_manual_api_accepts_reverse_and_emergency_stop(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    client = create_avis_dashboard_app(state).test_client()

    assert client.get("/").status_code == 200
    assert client.post("/api/mode", json={"mode": "manual"}).status_code == 200

    response = client.post(
        "/api/manual",
        json={"throttle": -0.35, "steering": 0.25},
    )
    assert response.status_code == 200
    mode, throttle, steering, active = state.drive_state()
    assert mode == "manual"
    assert throttle == pytest.approx(-0.35)
    assert steering == pytest.approx(0.25)
    assert active is True

    assert client.post("/api/stop", json={}).status_code == 200
    assert client.post(
        "/api/manual",
        json={"throttle": 0.5, "steering": 0.0},
    ).status_code == 409
    assert state.drive_state() == ("stopped", 0.0, 0.0, False)


def test_avis_manual_control_deadman_expires_without_dashboard_heartbeat(
    tmp_path, monkeypatch
):
    import avis_dashboard

    now = [100.0]
    monkeypatch.setattr(avis_dashboard.time, "monotonic", lambda: now[0])
    state = AvisDashboardState(
        settings_path=tmp_path / "avis_settings.json",
        manual_timeout_seconds=0.2,
    )
    state.set_mode("manual")
    state.set_manual_controls(0.4, -0.2)
    assert state.drive_state() == ("manual", 0.4, -0.2, True)

    now[0] += 0.3
    assert state.drive_state() == ("manual", 0.0, 0.0, False)


def test_avis_classical_vision_uses_the_profile_ll_and_rl_rectangles():
    import cv2
    import numpy as np

    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    cv2.line(frame, (108, 109), (100, 132), (255, 255, 255), 5)
    cv2.line(frame, (212, 109), (220, 132), (255, 255, 255), 5)

    processor = AvisClassicalVisionProcessor()
    result = processor.detect(None, frame)
    debug = result["debug"]

    assert result["lane_valid"] is True
    # Both detected boundaries must be used, regardless of sticky-side state.
    assert result["lane_type"] == "both"
    assert debug["lane_center"] == pytest.approx(
        (debug["left_x"] + debug["right_x"]) / 2.0
    )
    assert abs((debug["lane_center"] - debug["left_x"]) -
               (debug["right_x"] - debug["lane_center"])) < 1.0
    assert abs(result["error"]) < 5
    assert debug["lane_half_width_px"] == pytest.approx(
        (debug["right_x"] - debug["left_x"]) / 2.0
    )
    assert debug["lane_mask"].shape == frame.shape[:2]
    assert debug["drivable_mask"] is None
    assert np.count_nonzero(debug["lane_mask"]) > 0
    assert debug["combined"].shape == frame.shape

    allowed = np.zeros(frame.shape[:2], dtype=bool)
    ll = DEFAULT_AVIS_SETTINGS
    allowed[
        round(ll["ll_top_roi"] * frame.shape[0]):round(ll["ll_bottom_roi"] * frame.shape[0]),
        round(ll["ll_left_roi"] * frame.shape[1]):round(ll["ll_right_roi"] * frame.shape[1]),
    ] = True
    allowed[
        round(ll["rl_top_roi"] * frame.shape[0]):round(ll["rl_bottom_roi"] * frame.shape[0]),
        round(ll["rl_left_roi"] * frame.shape[1]):round(ll["rl_right_roi"] * frame.shape[1]),
    ] = True
    assert np.count_nonzero(debug["lane_mask"][~allowed]) == 0


@pytest.mark.parametrize("active_side", [None, "left", "right"])
def test_avis_classical_lane_center_uses_midpoint_when_both_boundaries_exist(active_side):
    processor = AvisClassicalVisionProcessor()
    processor.active_side = active_side

    lane_type, lane_center = processor._pick_sticky_lane(
        left_x=100,
        right_x=220,
        frame_center=160.0,
        lane_offset_px=20.0,
    )

    assert lane_type == "both"
    assert lane_center == pytest.approx(160.0)
    assert processor.last_lane_half_width == pytest.approx(60.0)
    assert processor.active_side is None


def test_avis_classical_single_boundary_uses_last_measured_half_lane_width():
    processor = AvisClassicalVisionProcessor()

    # Learn the lane width from a frame where both boundaries are visible.
    processor._pick_sticky_lane(100, 220, 160.0, 20.0)

    lane_type, left_only_center = processor._pick_sticky_lane(
        left_x=100,
        right_x=None,
        frame_center=160.0,
        lane_offset_px=20.0,
    )
    assert lane_type == "only_left"
    assert left_only_center == pytest.approx(160.0)

    processor.active_side = "right"
    lane_type, right_only_center = processor._pick_sticky_lane(
        left_x=None,
        right_x=220,
        frame_center=160.0,
        lane_offset_px=20.0,
    )
    assert lane_type == "only_right"
    assert right_only_center == pytest.approx(160.0)


def test_avis_classical_hough_receives_only_cropped_left_and_right_rois(monkeypatch):
    import cv2
    import numpy as np

    settings = {
        "ll_top_roi": 0.20,
        "ll_bottom_roi": 0.80,
        "ll_left_roi": 0.10,
        "ll_right_roi": 0.30,
        "rl_top_roi": 0.25,
        "rl_bottom_roi": 0.75,
        "rl_left_roi": 0.70,
        "rl_right_roi": 0.90,
    }
    processor = AvisClassicalVisionProcessor(settings)
    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    seen_shapes = []

    def fake_hough(binary, **_kwargs):
        seen_shapes.append(binary.shape)
        return np.array([[[10, 0, 10, binary.shape[0] - 1]]], dtype=np.int32)

    monkeypatch.setattr(cv2, "HoughLinesP", fake_hough)
    result = processor.detect(None, frame)
    debug = result["debug"]

    assert seen_shapes == [(120, 64), (100, 64)]
    assert debug["left_hough_segments"] == 1
    assert debug["right_hough_segments"] == 1

    allowed = np.zeros(frame.shape[:2], dtype=bool)
    allowed[40:160, 32:96] = True
    allowed[50:150, 224:288] = True
    assert np.count_nonzero(debug["lane_mask"][~allowed]) == 0



@pytest.mark.parametrize(
    ("roi_side", "expected_x"),
    [("ll", 30), ("rl", 6)],
)
def test_avis_lane_line_selector_groups_fragments_and_picks_inner_candidate(
    monkeypatch, roi_side, expected_x
):
    import avis_lane_line_selection as selector

    def fake_hough(binary, **_kwargs):
        height = binary.shape[0]
        return np.array(
            [
                [[6, 0, 6, 9]],
                [[6, 10, 6, height - 1]],
                [[30, 0, 30, height - 1]],
            ],
            dtype=np.int32,
        )

    monkeypatch.setattr(selector.cv2, "HoughLinesP", fake_hough)
    mask = np.full((40, 40), 255, dtype=np.uint8)
    selected, segments, candidates, selected_x = selector.select_lane_line_mask(
        mask,
        roi_side,
        {
            "hough_threshold": 2,
            "hough_min_line_length_ratio": 0.05,
            "hough_max_line_gap": 2,
            "min_lane_angle_deg": 0.0,
            "max_lane_angle_deg": 80.0,
        },
    )

    assert segments == 3
    assert candidates == 2
    assert selected_x == pytest.approx(expected_x)
    _, xs = np.where(selected > 0)
    assert len(xs) > 0
    assert abs(float(np.median(xs)) - expected_x) <= 1.0


def test_avis_classical_vision_selects_rightmost_ll_and_leftmost_rl_lines(monkeypatch):
    import cv2

    settings = {
        **DEFAULT_AVIS_SETTINGS,
        "ll_top_roi": 0.20,
        "ll_bottom_roi": 0.80,
        "ll_left_roi": 0.10,
        "ll_right_roi": 0.30,
        "rl_top_roi": 0.20,
        "rl_bottom_roi": 0.80,
        "rl_left_roi": 0.70,
        "rl_right_roi": 0.90,
        "hough_threshold": 2,
        "hough_min_line_length_ratio": 0.05,
        "hough_max_line_gap": 2,
    }
    processor = AvisClassicalVisionProcessor(settings)

    def fake_threshold(roi, _settings):
        return np.zeros(roi.shape[:2], dtype=np.uint8)

    def fake_hough(binary, **_kwargs):
        height = binary.shape[0]
        return np.array(
            [
                [[6, 0, 6, height - 1]],
                [[30, 0, 30, height - 1]],
            ],
            dtype=np.int32,
        )

    monkeypatch.setattr(
        AvisClassicalVisionProcessor,
        "_threshold_roi",
        staticmethod(fake_threshold),
    )
    monkeypatch.setattr(cv2, "HoughLinesP", fake_hough)
    result = processor.detect(None, np.zeros((100, 200, 3), dtype=np.uint8))
    debug = result["debug"]

    assert debug["left_x"] == 20 + 30
    assert debug["right_x"] == 140 + 6
    assert debug["left_hough_candidates"] == 2
    assert debug["right_hough_candidates"] == 2
    left_roi_mask = debug["lane_mask"][20:80, 20:60]
    right_roi_mask = debug["lane_mask"][20:80, 140:180]
    assert np.median(np.where(left_roi_mask > 0)[1]) == pytest.approx(30)
    assert np.median(np.where(right_roi_mask > 0)[1]) == pytest.approx(6)


def test_avis_model_backend_uses_raw_lane_pixels_inside_each_roi(monkeypatch):
    import config_city
    import vision.city_vision_processing as shared_vision

    monkeypatch.setattr(config_city, "LL_TOP_ROI", 0.20, raising=False)
    monkeypatch.setattr(config_city, "LL_BOTTOM_ROI", 0.80, raising=False)
    monkeypatch.setattr(config_city, "LL_LEFT_ROI", 0.10, raising=False)
    monkeypatch.setattr(config_city, "LL_RIGHT_ROI", 0.30, raising=False)
    monkeypatch.setattr(config_city, "RL_TOP_ROI", 0.20, raising=False)
    monkeypatch.setattr(config_city, "RL_BOTTOM_ROI", 0.80, raising=False)
    monkeypatch.setattr(config_city, "RL_LEFT_ROI", 0.70, raising=False)
    monkeypatch.setattr(config_city, "RL_RIGHT_ROI", 0.90, raising=False)

    class FakeVisionProcessor:
        def __init__(self, mode):
            self.mode = mode
            self.min_side_pixels = 1
            self.active_side = None
            self.last_lane_center = None
            self.last_lane_half_width = None
            self.vehicles_class_id = None

        def _boundary_from_roi(self, full_mask, top, bottom, left, right):
            roi = full_mask[top:bottom, left:right]
            _, xs = np.where(roi > 0)
            return left + int(np.median(xs)) if len(xs) else None

        def detect(self, semantic_frame, rgb_frame=None):
            frame = rgb_frame if rgb_frame is not None else semantic_frame
            height, width = frame.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)
            ll = (
                int(config_city.LL_TOP_ROI * height),
                int(config_city.LL_BOTTOM_ROI * height),
                int(config_city.LL_LEFT_ROI * width),
                int(config_city.LL_RIGHT_ROI * width),
            )
            rl = (
                int(config_city.RL_TOP_ROI * height),
                int(config_city.RL_BOTTOM_ROI * height),
                int(config_city.RL_LEFT_ROI * width),
                int(config_city.RL_RIGHT_ROI * width),
            )
            # Simulate the model's already-clean lane_lines mask: one direct
            # marking in each ROI, with no Hough fragments or candidate list.
            for top, bottom, left, right, offset in (
                (*ll, 11),
                (*rl, 17),
            ):
                mask[top:bottom, left + offset] = 255
            left_x = self._boundary_from_roi(mask, *ll)
            right_x = self._boundary_from_roi(mask, *rl)
            return {
                "error": 0.0,
                "lane_type": "both",
                "debug": {
                    "lane_mask": mask,
                    "left_x": left_x,
                    "right_x": right_x,
                },
            }

    monkeypatch.setattr(shared_vision, "VisionProcessor", FakeVisionProcessor)
    processor = _create_avis_vision_processor("ultralytics", {})
    result = processor.detect(None, np.zeros((100, 200, 3), dtype=np.uint8))
    debug = result["debug"]

    assert debug["left_x"] == 20 + 11
    assert debug["right_x"] == 140 + 17
    assert np.count_nonzero(debug["lane_mask"]) == 120
    assert "left_hough_candidates" not in debug
    assert "right_hough_candidates" not in debug


@pytest.mark.parametrize(
    ("roi_side", "transient_x", "expected_x"),
    [
        ("ll", 36, 30),
        ("rl", 0, 6),
    ],
)
def test_temporal_lane_selector_ignores_one_frame_extreme_outlier(
    monkeypatch, roi_side, transient_x, expected_x
):
    import avis_lane_line_selection as selector

    def lines(*xs):
        return np.array([[[x, 0, x, 39]] for x in xs], dtype=np.int32)

    responses = iter([
        lines(6, 30),
        lines(6, 30, transient_x),
        lines(6, 30),
    ])
    monkeypatch.setattr(
        selector.cv2,
        "HoughLinesP",
        lambda *_args, **_kwargs: next(responses),
    )
    tracker = selector.TemporalLaneLineSelector(roi_side)
    settings = {
        "hough_threshold": 2,
        "hough_min_line_length_ratio": 0.05,
        "hough_max_line_gap": 2,
        "min_lane_angle_deg": 0.0,
        "max_lane_angle_deg": 80.0,
    }
    mask = np.full((40, 50), 255, dtype=np.uint8)

    first = tracker.select(mask, settings)
    second = tracker.select(mask, settings)
    third = tracker.select(mask, settings)

    assert first.selected_x == pytest.approx(expected_x)
    assert second.selected_x == pytest.approx(expected_x)
    assert second.pending_switch_frames == 1
    assert third.selected_x == pytest.approx(expected_x)
    assert third.switched is False


@pytest.mark.parametrize(
    ("roi_side", "new_edge_x", "expected_initial_x"),
    [
        ("ll", 36, 30),
        ("rl", 0, 6),
    ],
)
def test_temporal_lane_selector_switches_after_new_edge_is_stable(
    monkeypatch, roi_side, new_edge_x, expected_initial_x
):
    import avis_lane_line_selection as selector

    def lines(*xs):
        return np.array([[[x, 0, x, 39]] for x in xs], dtype=np.int32)

    responses = iter([
        lines(6, 30),
        lines(6, 30, new_edge_x),
        lines(6, 30, new_edge_x),
        lines(6, 30, new_edge_x),
    ])
    monkeypatch.setattr(
        selector.cv2,
        "HoughLinesP",
        lambda *_args, **_kwargs: next(responses),
    )
    tracker = selector.TemporalLaneLineSelector(roi_side)
    settings = {
        "hough_threshold": 2,
        "hough_min_line_length_ratio": 0.05,
        "hough_max_line_gap": 2,
        "min_lane_angle_deg": 0.0,
        "max_lane_angle_deg": 80.0,
    }
    mask = np.full((40, 50), 255, dtype=np.uint8)

    assert tracker.select(mask, settings).selected_x == pytest.approx(
        expected_initial_x
    )
    second = tracker.select(mask, settings)
    third = tracker.select(mask, settings)
    fourth = tracker.select(mask, settings)

    assert second.switched is False
    assert third.switched is False
    assert fourth.switched is True
    assert fourth.selected_x == pytest.approx(new_edge_x)


def test_temporal_lane_selector_holds_hough_dropout_and_tracks_absolute_x(
    monkeypatch,
):
    import avis_lane_line_selection as selector

    responses = iter([
        np.array([[[12, 0, 12, 39]]], dtype=np.int32),
        None,
        np.array([[[17, 0, 17, 39]]], dtype=np.int32),
    ])
    monkeypatch.setattr(
        selector.cv2,
        "HoughLinesP",
        lambda *_args, **_kwargs: next(responses),
    )
    tracker = selector.TemporalLaneLineSelector("ll")
    settings = {
        "hough_threshold": 2,
        "hough_min_line_length_ratio": 0.05,
        "hough_max_line_gap": 2,
        "min_lane_angle_deg": 0.0,
        "max_lane_angle_deg": 80.0,
    }
    mask = np.full((40, 50), 255, dtype=np.uint8)

    first = tracker.select(mask, settings, x_offset=100.0)
    dropout = tracker.select(mask, settings, x_offset=95.0)
    recovered = tracker.select(mask, settings, x_offset=95.0)

    assert first.selected_x == pytest.approx(112.0)
    assert dropout.selected_x == pytest.approx(112.0)
    assert dropout.predicted is True
    assert np.count_nonzero(dropout.mask) > 0
    assert recovered.selected_x == pytest.approx(112.0)
    assert recovered.missed_frames == 0


def test_temporal_lane_selector_reacquires_when_the_previous_track_disappears(
    monkeypatch,
):
    import avis_lane_line_selection as selector

    responses = iter([
        np.array([[[30, 0, 30, 39]]], dtype=np.int32),
        np.array([[[6, 0, 6, 39]]], dtype=np.int32),
        np.array([[[6, 0, 6, 39]]], dtype=np.int32),
    ])
    monkeypatch.setattr(
        selector.cv2,
        "HoughLinesP",
        lambda *_args, **_kwargs: next(responses),
    )
    tracker = selector.TemporalLaneLineSelector("rl")
    settings = {
        "hough_threshold": 2,
        "hough_min_line_length_ratio": 0.05,
        "hough_max_line_gap": 2,
        "min_lane_angle_deg": 0.0,
        "max_lane_angle_deg": 80.0,
    }
    mask = np.full((40, 50), 255, dtype=np.uint8)

    first = tracker.select(mask, settings)
    missing = tracker.select(mask, settings)
    reacquired = tracker.select(mask, settings)

    assert first.selected_x == pytest.approx(30.0)
    assert missing.selected_x == pytest.approx(30.0)
    assert missing.predicted is True
    assert reacquired.selected_x == pytest.approx(6.0)
    assert reacquired.switched is True




def _obstacle_lane_change_test_settings(**overrides):
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings.update({
        "obstacle_lane_change_enabled": True,
        "obstacle_front_threshold_cm": 700,
        "obstacle_trigger_confirm_frames": 2,
        "obstacle_sensor_clear_threshold_cm": 900,
        "obstacle_sensor_clear_confirm_frames": 2,
        "obstacle_lane_change_steer_distance_m": 2.0,
        "obstacle_lane_change_left_steer": 0.30,
        "obstacle_lane_change_right_steer": 0.30,
        "obstacle_lane_line_confirm_frames": 2,
        "obstacle_lane_line_search_max_distance_m": 20.0,
        "obstacle_clearance_after_pass_m": 5.0,
    })
    settings.update(overrides)
    return settings


@pytest.mark.parametrize(
    ("target_side", "old_x", "new_x", "expected_phase", "steering_sign"),
    [
        ("left", 100.0, 130.0, AvisObstacleLaneChangeController.LEFT_LANE, -1.0),
        ("right", 220.0, 190.0, AvisObstacleLaneChangeController.RIGHT_LANE, 1.0),
    ],
)
def test_lane_change_repeats_short_steering_pulses_and_checks_target_roi_between_them(
    target_side, old_x, new_x, expected_phase, steering_sign
):
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_trigger_confirm_frames=1,
        obstacle_lane_change_steer_distance_m=0.20,
        obstacle_lane_change_left_steer=0.30,
        obstacle_lane_change_right_steer=0.30,
        obstacle_lane_line_confirm_frames=2,
    )
    if target_side == "right":
        controller.phase = AvisObstacleLaneChangeController.LEFT_LANE
        controller.left_lane_target_distance_m = 1000.0

    def update_frame(observation_id, line_x, *, speed=0.0, trigger=False):
        left_x = line_x if target_side == "left" else 100
        right_x = line_x if target_side == "right" else 220
        return controller.update(
            sensors=(
                [1500, 600, 1500]
                if trigger else [1500, 1500, 1500]
            ),
            speed_kmh=speed,
            dt=0.1,
            left_x=left_x,
            right_x=right_x,
            settings=settings,
            observation_id=observation_id,
            frame_width=320,
        )

    # Build a target-ROI baseline from two independent inference frames.
    update_frame(1, old_x)
    update_frame(2, old_x)
    state = update_frame(3, old_x, trigger=True)
    expected_steer_phase = (
        AvisObstacleLaneChangeController.STEER_LEFT
        if target_side == "left"
        else AvisObstacleLaneChangeController.STEER_RIGHT
    )
    expected_check_phase = (
        AvisObstacleLaneChangeController.ACQUIRE_LEFT_LINE
        if target_side == "left"
        else AvisObstacleLaneChangeController.ACQUIRE_RIGHT_LINE
    )
    assert state["phase"] == expected_steer_phase
    assert state["steering_pulse_number"] == 1
    assert state["steering_override"] == pytest.approx(steering_sign * 0.30)

    # The first pulse uses the configured 0.30 steering amount.
    for observation_id in (4, 5):
        state = update_frame(observation_id, old_x, speed=3.6)
    assert state["phase"] == expected_check_phase
    assert state["steering_override"] == pytest.approx(0.0)

    # Short straight-check interval, then a second, weaker pulse.
    state = update_frame(6, old_x, speed=3.6)
    assert state["phase"] == expected_check_phase
    assert state["steering_override"] == pytest.approx(0.0)
    state = update_frame(7, old_x, speed=3.6)
    assert state["phase"] == expected_steer_phase
    assert state["steering_pulse_number"] == 2
    assert state["steering_override"] == pytest.approx(steering_sign * 0.20)

    for observation_id in (8, 9):
        state = update_frame(observation_id, old_x, speed=3.6)
        assert state["steering_override"] == pytest.approx(steering_sign * 0.20)
    state = update_frame(10, old_x, speed=3.6)
    assert state["phase"] == expected_check_phase
    assert state["steering_override"] == pytest.approx(0.0)

    # A further checked interval starts the next pulse immediately.
    update_frame(11, old_x, speed=3.6)
    state = update_frame(12, old_x, speed=3.6)
    assert state["steering_pulse_number"] == 3
    assert state["phase"] == expected_steer_phase
    assert state["steering_override"] == pytest.approx(steering_sign * 0.20)

    # Even after the old marking disappears, short corrections must continue.
    state = update_frame(13, None, speed=3.6)
    assert state["phase"] == expected_steer_phase
    assert state["steering_override"] == pytest.approx(steering_sign * 0.20)
    state = update_frame(14, None, speed=3.6)
    assert state["phase"] == expected_steer_phase
    assert state["target_line_old_cleared"] is True
    assert state["target_line_confirmed"] is False
    assert state["steering_override"] == pytest.approx(steering_sign * 0.20)
    state = update_frame(15, None, speed=3.6)
    assert state["phase"] == expected_check_phase
    assert state["steering_override"] == pytest.approx(0.0)

    # Only a spatially new line confirmed across the configured frames stops pulses.
    state = update_frame(16, new_x, speed=3.6)
    assert state["phase"] == expected_check_phase
    state = update_frame(17, new_x, speed=3.6)
    assert state["phase"] == expected_phase
    assert state["steering_pulse_number"] == 0



@pytest.mark.parametrize(
    ("target_side", "old_x", "sign"),
    [("left", 100.0, -1.0), ("right", 220.0, 1.0)],
)
def test_lane_change_keeps_pulsing_after_old_line_is_lost_until_new_line_is_confirmed(
    target_side, old_x, sign
):
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_trigger_confirm_frames=1,
        obstacle_lane_change_steer_distance_m=0.20,
        obstacle_lane_line_confirm_frames=3,
    )
    if target_side == "right":
        controller.phase = AvisObstacleLaneChangeController.LEFT_LANE
        controller.left_lane_target_distance_m = 1000.0

    def update_frame(observation_id, line_x, speed=3.6, trigger=False):
        return controller.update(
            sensors=[1500, 600 if trigger else 1500, 1500],
            speed_kmh=speed,
            dt=0.1,
            left_x=line_x if target_side == "left" else 100.0,
            right_x=line_x if target_side == "right" else 220.0,
            settings=settings,
            observation_id=observation_id,
            frame_width=320,
        )

    update_frame(1, old_x, speed=0.0)
    update_frame(2, old_x, speed=0.0)
    state = update_frame(3, old_x, trigger=True, speed=0.0)
    assert state["steering_override"] == pytest.approx(sign * 0.30)

    # End the first pulse and enter the target-ROI check interval.
    for observation_id in (4, 5):
        state = update_frame(observation_id, old_x)
    assert state["phase"] in {
        AvisObstacleLaneChangeController.ACQUIRE_LEFT_LINE,
        AvisObstacleLaneChangeController.ACQUIRE_RIGHT_LINE,
    }

    # Let the old line disappear. It is not enough to stop the correction.
    state = update_frame(6, None, speed=3.6)
    state = update_frame(7, None, speed=3.6)
    assert state["target_line_old_cleared"] is True
    assert state["target_line_confirmed"] is False
    assert state["steering_override"] == pytest.approx(sign * 0.20)

    # The next pulse must remain active while the target marking is missing.
    for observation_id in (8, 9):
        state = update_frame(observation_id, None, speed=3.6)
        assert state["phase"] in {
            AvisObstacleLaneChangeController.STEER_LEFT,
            AvisObstacleLaneChangeController.STEER_RIGHT,
        }
        assert state["steering_override"] == pytest.approx(sign * 0.20)

    # A destination marking must be stable for all required fresh frames.
    for observation_id in (10, 11, 12):
        state = update_frame(observation_id, old_x + (30.0 * sign * -1), speed=3.6)
    assert state["phase"] in {
        AvisObstacleLaneChangeController.ACQUIRE_LEFT_LINE,
        AvisObstacleLaneChangeController.ACQUIRE_RIGHT_LINE,
        AvisObstacleLaneChangeController.LEFT_LANE,
        AvisObstacleLaneChangeController.RIGHT_LANE,
    }


def test_avis_obstacle_lane_change_default_trigger_is_950_cm():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_trigger_confirm_frames"] = 1
    controller = AvisObstacleLaneChangeController()

    state = controller.update(
        sensors=[1500, 951, 1500], speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        allow_new_maneuver=True, observation_id=1,
    )
    assert state["phase"] == "RIGHT_LANE"

    state = controller.update(
        sensors=[1500, 950, 1500], speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        allow_new_maneuver=True, observation_id=2,
    )
    assert state["phase"] == "STEER_LEFT"


@pytest.mark.parametrize(
    ("sensor_index", "sensor_name"),
    [(0, "LEFT"), (1, "FRONT"), (2, "RIGHT")],
)
def test_avis_any_of_three_distance_sensors_can_trigger_lane_change(
    sensor_index, sensor_name
):
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_front_threshold_cm=700,
        obstacle_trigger_confirm_frames=2,
    )
    sensors = [1500, 1500, 1500]
    sensors[sensor_index] = 650

    first = controller.update(
        sensors=sensors, speed_kmh=8.0, dt=0.1,
        left_x=None, right_x=None, settings=settings,
        allow_new_maneuver=False, observation_id=1,
    )
    assert first["phase"] == "RIGHT_LANE"

    second = controller.update(
        sensors=sensors, speed_kmh=8.0, dt=0.1,
        left_x=None, right_x=None, settings=settings,
        allow_new_maneuver=False, observation_id=2,
    )
    assert second["phase"] == "STEER_LEFT"
    assert second["obstacle_trigger_sensor"] == sensor_name
    assert second["last_obstacle_distance_m"] == pytest.approx(6.5)
    assert second["steering_override"] == pytest.approx(-0.30)


@pytest.mark.parametrize(
    ("sensor_index", "sensor_name"),
    [(0, "LEFT"), (1, "FRONT"), (2, "RIGHT")],
)
def test_any_distance_sensor_triggered_in_left_lane_forces_return_right(
    sensor_index, sensor_name
):
    controller = AvisObstacleLaneChangeController()
    controller.phase = AvisObstacleLaneChangeController.LEFT_LANE
    controller.left_lane_target_distance_m = 30.0
    settings = _obstacle_lane_change_test_settings(
        obstacle_trigger_confirm_frames=2,
    )
    sensors = [1500, 1500, 1500]
    sensors[sensor_index] = 450

    for observation_id in (1, 2):
        state = controller.update(
            sensors=sensors, speed_kmh=8.0, dt=0.0,
            left_x=100, right_x=220, settings=settings,
            allow_new_maneuver=False, observation_id=observation_id,
        )

    assert state["phase"] == "STEER_RIGHT"
    assert state["return_reason"] == "OBSTACLE_IN_LEFT_LANE"
    assert state["obstacle_trigger_sensor"] == sensor_name
    assert state["steering_override"] == pytest.approx(0.30)


def test_obstacle_latch_clears_only_after_all_three_sensors_are_clear():
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_trigger_confirm_frames=2,
        obstacle_sensor_clear_confirm_frames=2,
    )
    blocked_left = [650, 1500, 1500]
    for observation_id in (1, 2):
        state = controller.update(
            sensors=blocked_left, speed_kmh=0.0, dt=0.0,
            left_x=None, right_x=None, settings=settings,
            allow_new_maneuver=False, observation_id=observation_id,
        )
    assert state["obstacle_latched"] is True

    state = controller.update(
        sensors=[650, 1500, 1500], speed_kmh=0.0, dt=0.0,
        left_x=None, right_x=None, settings=settings, observation_id=3,
    )
    assert state["obstacle_latched"] is True

    for observation_id in (4, 5):
        state = controller.update(
            sensors=[1500, 1500, 1500], speed_kmh=0.0, dt=0.0,
            left_x=None, right_x=None, settings=settings,
            observation_id=observation_id,
        )
    assert state["obstacle_latched"] is False


def test_avis_obstacle_lane_change_uses_middle_sensor_and_confirms_obstacle():
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings()

    first = controller.update(
        sensors=[1500, 650, 1500], speed_kmh=0.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        allow_new_maneuver=True, observation_id=1,
    )
    assert first["phase"] == "RIGHT_LANE"

    second = controller.update(
        sensors=[1500, 650, 1500], speed_kmh=0.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        allow_new_maneuver=True, observation_id=2,
    )
    assert second["phase"] == "STEER_LEFT"
    assert second["steering_override"] == pytest.approx(-0.30)
    assert second["obstacle_latched"] is True
    assert second["last_obstacle_distance_m"] == pytest.approx(6.5)
    assert second["left_lane_target_distance_m"] == pytest.approx(11.5)


def test_avis_obstacle_lane_change_switches_to_straight_then_waits_for_left_roi():
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings()

    for observation_id in (1, 2):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=100, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "STEER_LEFT"

    for observation_id in (3, 4):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=36.0, dt=0.1,
            left_x=None, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "ACQUIRE_LEFT_LINE"
    assert state["steering_override"] == pytest.approx(0.0)

    state = controller.update(
        sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
        left_x=None, right_x=220, settings=settings, observation_id=5,
    )
    assert state["phase"] == "ACQUIRE_LEFT_LINE"
    assert state["steering_override"] == pytest.approx(0.0)

    for observation_id in (6, 7):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=110, right_x=None, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "LEFT_LANE"
    assert state["pid_reset"] is True
    assert state["left_lane_distance_m"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("target_side", "old_x", "new_x", "expected_phase"),
    [
        ("left", 100.0, 130.0, AvisObstacleLaneChangeController.LEFT_LANE),
        ("right", 220.0, 190.0, AvisObstacleLaneChangeController.RIGHT_LANE),
    ],
)
def test_lane_change_ignores_previous_target_roi_line_until_new_line_is_confirmed(
    target_side, old_x, new_x, expected_phase
):
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_trigger_confirm_frames=2,
        obstacle_lane_line_confirm_frames=2,
        obstacle_lane_change_steer_distance_m=2.0,
    )
    controller.phase = (
        AvisObstacleLaneChangeController.RIGHT_LANE
        if target_side == "left"
        else AvisObstacleLaneChangeController.LEFT_LANE
    )
    controller.left_lane_target_distance_m = 1000.0 if target_side == "right" else None

    def update_frame(observation_id, line_x, speed=0.0, sensors=None):
        distances = sensors or [1500, 1500, 1500]
        left_x = line_x if target_side == "left" else 100
        right_x = line_x if target_side == "right" else 220
        return controller.update(
            sensors=distances,
            speed_kmh=speed,
            dt=0.1,
            left_x=left_x,
            right_x=right_x,
            settings=settings,
            observation_id=observation_id,
            frame_width=320,
        )

    if target_side == "left":
        # Two pre-manoeuvre frames establish the old line in the LL history.
        update_frame(1, old_x, sensors=[1500, 600, 1500])
        state = update_frame(2, old_x, sensors=[1500, 600, 1500])
    else:
        # While driving in the left lane, build history for the return-side RL.
        update_frame(1, old_x)
        update_frame(2, old_x)
        controller.left_lane_target_distance_m = 0.0
        state = update_frame(3, old_x)

    if target_side == "left":
        assert state["phase"] == "STEER_LEFT"
    else:
        assert state["phase"] == "STEER_RIGHT"
    assert state["target_line_baseline_x"] == pytest.approx(old_x)

    # The old marking remains visible through the steering pulse and must be
    # tracked, not accepted as proof that the destination lane was reached.
    start_id = 2 if target_side == "left" else 3
    for observation_id in (start_id + 1, start_id + 2):
        state = update_frame(observation_id, old_x, speed=36.0)
    if target_side == "left":
        assert state["phase"] == "ACQUIRE_LEFT_LINE"
    else:
        assert state["phase"] == "ACQUIRE_RIGHT_LINE"

    for observation_id in range(start_id + 3, start_id + 6):
        state = update_frame(observation_id, old_x)
        assert state["phase"] != expected_phase
        assert state["line_confirm_frames"] == 0
        assert state["target_line_old_cleared"] is False

    # Once the old line has left the target ROI, a distinct new marking must
    # remain stable across the configured confirmation frames.
    for observation_id in (start_id + 6, start_id + 7):
        state = update_frame(observation_id, None)
    assert state["target_line_old_cleared"] is True
    state = update_frame(start_id + 8, new_x)
    assert state["phase"] != expected_phase
    assert state["line_confirm_frames"] == 1
    state = update_frame(start_id + 9, new_x)
    assert state["phase"] == expected_phase


def test_avis_obstacle_lane_change_returns_right_after_configured_distance():
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings()

    for observation_id in (1, 2):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=100, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    for observation_id in (3, 4):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=36.0, dt=0.1,
            left_x=None, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    # The old LL marking can reappear after a short detection gap. It must
    # still be ignored rather than being mistaken for the destination-lane line.
    for observation_id in (5, 6):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=100, right_x=None, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "ACQUIRE_LEFT_LINE"
    assert state["line_confirm_frames"] == 0
    assert state["target_line_old_cleared"] is False

    # A spatially distinct LL marking, stable across two inference frames,
    # confirms entry into the new lane.
    for observation_id in (7, 8):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=110, right_x=None, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "LEFT_LANE"

    # The first obstacle was detected at 6m; with 5m extra clearance,
    # the controller should return after 11m in the left lane (not a fixed 750m).
    for observation_id in range(9, 20):
        state = controller.update(
            sensors=[1500, 1500, 1500], speed_kmh=36.0, dt=0.1,
            left_x=100, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    assert state["left_lane_target_distance_m"] == pytest.approx(11.0)
    assert state["left_lane_distance_m"] == pytest.approx(11.0)
    assert state["phase"] == "STEER_RIGHT"
    assert state["steering_override"] == pytest.approx(0.30)

    for observation_id in (10, 11):
        state = controller.update(
            sensors=[1500, 1500, 1500], speed_kmh=36.0, dt=0.1,
            left_x=100, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "ACQUIRE_RIGHT_LINE"
    assert state["steering_override"] == pytest.approx(0.0)

    for observation_id in (12, 13):
        state = controller.update(
            sensors=[1500, 1500, 1500], speed_kmh=0.0, dt=0.0,
            left_x=None, right_x=210, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "RIGHT_LANE"
    assert state["pid_reset"] is True


def test_avis_obstacle_in_left_lane_forces_immediate_return_before_old_target():
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_trigger_confirm_frames=2,
        obstacle_sensor_clear_confirm_frames=2,
        obstacle_clearance_after_pass_m=5.0,
    )

    # First obstacle starts the right-to-left change at 6m sensor distance.
    for observation_id in (1, 2):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=100, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    for observation_id in (3, 4):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=36.0, dt=0.1,
            left_x=None, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    for observation_id in (5, 6):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=110, right_x=None, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "LEFT_LANE"
    assert state["left_lane_target_distance_m"] == pytest.approx(11.0)

    # Clear the first obstacle's latch; the original 11m travel target is not met.
    for observation_id in (7, 8):
        state = controller.update(
            sensors=[1500, 1500, 1500], speed_kmh=0.0, dt=0.0,
            left_x=110, right_x=None, settings=settings,
            observation_id=observation_id,
        )
    assert state["left_lane_distance_m"] == pytest.approx(0.0)

    # A second obstacle in front of the left lane must override the old target.
    for observation_id in (9, 10):
        state = controller.update(
            sensors=[1500, 450, 1500], speed_kmh=0.0, dt=0.0,
            left_x=110, right_x=None, settings=settings,
            allow_new_maneuver=False,
            observation_id=observation_id,
        )
    assert state["phase"] == "STEER_RIGHT"
    assert state["return_reason"] == "OBSTACLE_IN_LEFT_LANE"
    assert state["steering_override"] == pytest.approx(0.30)
    assert state["left_lane_distance_m"] < state["left_lane_target_distance_m"]


def test_avis_obstacle_lane_change_keeps_moving_when_target_roi_line_is_missing():
    controller = AvisObstacleLaneChangeController()
    settings = _obstacle_lane_change_test_settings(
        obstacle_lane_line_search_max_distance_m=1.0,
    )
    for observation_id in (1, 2):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=0.0, dt=0.0,
            left_x=100, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    for observation_id in (3, 4):
        state = controller.update(
            sensors=[1500, 600, 1500], speed_kmh=36.0, dt=0.1,
            left_x=None, right_x=220, settings=settings,
            observation_id=observation_id,
        )
    assert state["phase"] == "ACQUIRE_LEFT_LINE"
    state = controller.update(
        sensors=[1500, 600, 1500], speed_kmh=36.0, dt=0.1,
        left_x=None, right_x=220, settings=settings,
        observation_id=5,
    )
    assert state["phase"] == "STEER_LEFT"
    assert state["steering_override"] == pytest.approx(-0.20)
    assert state["steering_pulse_number"] == 2
    assert state["search_limit_reached"] is True
    assert state["safe_stop"] is False


def test_avis_dashboard_lane_change_settings_are_persistent_and_validated(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    updated = state.update_settings({
        "obstacle_lane_change_enabled": True,
        "obstacle_front_threshold_cm": 950,
        "obstacle_clearance_after_pass_m": 6.5,
        "obstacle_lane_change_left_steer": 0.24,
    })
    assert updated["obstacle_front_threshold_cm"] == 950
    assert updated["obstacle_clearance_after_pass_m"] == pytest.approx(6.5)
    assert updated["obstacle_lane_change_left_steer"] == pytest.approx(0.24)

    restored = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    restored_settings, _ = restored.settings_snapshot()
    assert restored_settings["obstacle_clearance_after_pass_m"] == pytest.approx(6.5)
    assert restored_settings["obstacle_lane_change_enabled"] is True

    # The front threshold may exceed the configured clear threshold; runtime
    # applies hysteresis automatically instead of rejecting the form.
    updated = state.update_settings({
        "obstacle_front_threshold_cm": 1200,
        "obstacle_sensor_clear_threshold_cm": 900,
    }, persist=False)
    assert updated["obstacle_front_threshold_cm"] == 1200


def test_avis_dashboard_accepts_decimal_obstacle_tuning_without_step_restrictions():
    updated = validate_avis_settings(
        DEFAULT_AVIS_SETTINGS,
        {
            "obstacle_lane_change_speed_kmh": 4.2,
            "obstacle_lane_change_steer_distance_m": 1.37,
            "obstacle_lane_change_left_steer": 0.237,
            "obstacle_lane_change_right_steer": 0.193,
            "obstacle_clearance_after_pass_m": 0.0,
            "obstacle_front_threshold_cm": 1499,
            "obstacle_sensor_clear_threshold_cm": 500,
        },
    )
    assert updated["obstacle_lane_change_speed_kmh"] == pytest.approx(4.2)
    assert updated["obstacle_lane_change_steer_distance_m"] == pytest.approx(1.37)
    assert updated["obstacle_lane_change_left_steer"] == pytest.approx(0.237)
    assert updated["obstacle_lane_change_right_steer"] == pytest.approx(0.193)
    assert updated["obstacle_clearance_after_pass_m"] == pytest.approx(0.0)


def test_avis_dashboard_migrates_legacy_fixed_lane_return_distance(tmp_path):
    settings_path = tmp_path / "avis_settings.json"
    settings_path.write_text(
        json.dumps({
            "obstacle_return_distance_m": 750,
            "obstacle_slowdown_start_cm": 1600,
            "obstacle_front_threshold_cm": 850,
            "obstacle_clearance_after_pass_m": 7.0,
            "obstacle_lane_change_steer_distance_m": 3.0,
            "obstacle_lane_change_retry_pulse_distance_m": 0.30,
        }),
        encoding="utf-8",
    )
    state = AvisDashboardState(settings_path=settings_path)
    settings, _ = state.settings_snapshot()
    assert settings["obstacle_front_threshold_cm"] == 850
    assert settings["obstacle_clearance_after_pass_m"] == pytest.approx(7.0)
    assert "obstacle_return_distance_m" not in settings
    assert "obstacle_slowdown_start_cm" not in settings
    assert settings["obstacle_lane_change_steer_distance_m"] == pytest.approx(1.0)
    assert settings["obstacle_lane_change_retry_pulse_distance_m"] == pytest.approx(0.15)
    assert settings["obstacle_lane_change_speed_kmh"] == pytest.approx(4.5)


def test_avis_import_profile_migrates_removed_obstacle_slowdown_setting(tmp_path):
    state = AvisDashboardState(
        settings_path=tmp_path / "avis_settings.json",
        profile_path=tmp_path / "avis_profiles.json",
    )
    old_settings = dict(DEFAULT_AVIS_SETTINGS)
    old_settings["obstacle_slowdown_start_cm"] = 1600

    imported = state.import_profile({
        "schema_version": 1,
        "name": "Older Speed Profile",
        "settings": old_settings,
    })

    assert imported["settings"]["obstacle_front_threshold_cm"] == 950
    assert "obstacle_slowdown_start_cm" not in imported["settings"]


def test_avis_dashboard_exposes_obstacle_lane_change_settings(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    html = create_avis_dashboard_app(state).test_client().get("/").get_data(as_text=True)
    assert 'id="obstacle_lane_change_enabled" type="checkbox" data-setting="obstacle_lane_change_enabled"' in html
    assert 'id="obstacle_detection_enabled" type="checkbox" data-setting="obstacle_detection_enabled"' in html
    assert "Controls the ONNX classifier itself" in html
    assert 'id="drivable_recovery_enabled" data-setting="drivable_recovery_enabled"' in html
    assert "five-inference median" in html
    assert "1.5-second persistence gate" in html
    assert 'id="obstacle_model_confidence_threshold"' in html
    assert 'id="obstacle_lane_confidence_threshold"' in html
    assert 'id="obstacle_pass_sensor_angle" data-setting="obstacle_pass_sensor_angle"' in html
    assert 'id="obstacle_pass_sensor_presence_threshold_cm" data-setting="obstacle_pass_sensor_presence_threshold_cm"' in html
    assert 'id="obstacle_pass_sensor_clear_threshold_cm" data-setting="obstacle_pass_sensor_clear_threshold_cm"' in html
    assert 'id="obstacle_return_delay_seconds" data-setting="obstacle_return_delay_seconds"' in html
    assert 'id="obstacle_pass_clearance_distance_m" data-setting="obstacle_pass_clearance_distance_m"' in html
    assert 'id="obstacle_lane_change_return_distance_m" data-setting="obstacle_lane_change_return_distance_m" type="number" min="0" max="1000" step="0.5"' in html
    assert "Right-side sensor readings and sensor timeouts do not control this return." in html
    assert 'id="obstacle_lane_change_retry_steer"' in html
    assert 'id="obstacle_lane_change_retry_pulse_distance_m"' in html
    assert 'id="obstacle_slowdown_start_cm"' not in html
    assert 'id="obstacle_clearance_after_pass_m" data-setting="obstacle_clearance_after_pass_m"' in html
    assert 'id="obstacle_return_distance_m"' not in html
    assert 'id="obstacle_front_threshold_cm" data-setting="obstacle_front_threshold_cm"' in html
    assert "Right-side sensor readings and sensor timeouts do not control this return." in html
    assert 'id="obstacle_lane_line_search_max_distance_m" data-setting="obstacle_lane_line_search_max_distance_m"' in html
    assert "dedicated low lane-change speed" in html
    assert 'id="settingsForm" novalidate' in html
    assert 'id="obstacle_lane_change_speed_kmh" data-setting="obstacle_lane_change_speed_kmh" type="number" min="1" max="20" step=".5"' in html
    assert 'id="obstacle_lane_change_steer_distance_m" data-setting="obstacle_lane_change_steer_distance_m" type="number" min=".1" max="100" step="any"' in html
    assert 'id="obstacle_lane_change_left_steer" data-setting="obstacle_lane_change_left_steer" type="number" min=".001" max="1" step="any"' in html
    assert 'id="obstacle_lane_change_retry_steer" data-setting="obstacle_lane_change_retry_steer" type="number" min=".001" max="1" step="any"' in html
    assert 'id="obstacle_lane_change_retry_pulse_distance_m" data-setting="obstacle_lane_change_retry_pulse_distance_m" type="number" min=".05" max="10" step=".05"' in html
    assert 'id="frameReadFpsValue"' in html
    assert 'id="inferenceFpsValue"' in html
    assert 'id="controlLoopFpsValue"' in html


def test_avis_dashboard_keeps_each_completed_model_prediction_in_status(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    client = create_avis_dashboard_app(state).test_client()

    state.publish_model_prediction({
        "request_id": 1,
        "frame_id": 12,
        "recorded_at": 1000.0,
        "backbone": "resnet18",
        "obstacle": {"label": "yes", "confidence": 0.94},
        "lane": {"label": "left", "confidence": 0.89},
    })
    state.publish_model_prediction({
        "request_id": 2,
        "frame_id": 15,
        "recorded_at": 1000.1,
        "backbone": "resnet18",
        "obstacle": {"label": "no", "confidence": 0.91},
        "lane": {"label": "right", "confidence": 0.87},
    })
    # A repeated control-loop tick must not duplicate an inference result.
    state.publish_model_prediction({
        "request_id": 2,
        "frame_id": 15,
        "recorded_at": 1000.2,
        "backbone": "resnet18",
        "obstacle": {"label": "no", "confidence": 0.91},
        "lane": {"label": "right", "confidence": 0.87},
    })

    response = client.get("/api/status")
    assert response.status_code == 200
    history = response.get_json()["model_prediction_history"]
    assert len(history) == 2
    assert [item["request_id"] for item in history] == [1, 2]
    assert [item["frame_id"] for item in history] == [12, 15]
    assert history[-1]["obstacle"]["label"] == "no"
    assert history[-1]["lane"]["label"] == "right"


def test_avis_dashboard_model_output_panel_shows_current_and_recent_predictions(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    html = create_avis_dashboard_app(state).test_client().get("/").get_data(as_text=True)

    assert "Model inference outputs" in html
    assert 'id="modelObstacleLabel"' in html
    assert 'id="modelObstacleConfidence"' in html
    assert 'id="modelLaneLabel"' in html
    assert 'id="modelLaneConfidence"' in html
    assert 'id="modelCurrentLane"' in html
    assert 'id="modelPredictionMeta"' in html
    assert 'id="modelPredictionHistory"' in html
    assert "each completed inference" in html
    assert "renderModelPredictions(data.model_prediction_history || [], t)" in html


def test_avis_dashboard_prediction_history_is_bounded(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    for request_id in range(1, 36):
        state.publish_model_prediction({
            "request_id": request_id,
            "frame_id": request_id * 3,
            "recorded_at": 1000.0 + request_id,
            "obstacle": {"label": "no", "confidence": 0.9},
            "lane": {"label": "right", "confidence": 0.8},
        })

    history = state.snapshot()["model_prediction_history"]
    assert len(history) == 30
    assert history[0]["request_id"] == 6
    assert history[-1]["request_id"] == 35


def test_avis_dashboard_roi_settings_validate_each_rectangle():
    updated = validate_avis_settings(
        DEFAULT_AVIS_SETTINGS,
        {
            "ll_top_roi": 0.50,
            "ll_bottom_roi": 0.75,
            "rl_left_roi": 0.60,
            "rl_right_roi": 0.85,
        },
    )
    assert updated["ll_top_roi"] == pytest.approx(0.50)
    assert updated["rl_right_roi"] == pytest.approx(0.85)

    with pytest.raises(ValueError, match="LL ROI bottom"):
        validate_avis_settings(
            DEFAULT_AVIS_SETTINGS,
            {"ll_top_roi": 0.75, "ll_bottom_roi": 0.70},
        )

    with pytest.raises(ValueError, match="RL ROI right edge"):
        validate_avis_settings(
            DEFAULT_AVIS_SETTINGS,
            {"rl_left_roi": 0.80, "rl_right_roi": 0.70},
        )


def test_avis_dashboard_roi_editor_is_available_for_both_vision_backends(tmp_path):
    state = AvisDashboardState(settings_path=tmp_path / "avis_settings.json")
    client = create_avis_dashboard_app(state).test_client()
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'id="roiCanvas"' in html
    assert 'id="ll_top_roi"' in html
    assert 'id="rl_top_roi"' in html
    assert "shared by both AVIS vision backends" in html
    assert 'data-panel="live"' in html
    assert 'data-panel="settings"' in html
    assert 'data-panel="roi"' in html
    assert 'id="drivableAreaView"' in html
    assert 'src="/stream/drivable-area"' in html
    assert "optional, temporally filtered lane-centre correction" in html
    assert client.get("/stream/drivable-mask").status_code == 404
    state.publish_images({"drivable-area": b"test-jpeg"})
    assert state.image_snapshot("drivable-area")[0] == b"test-jpeg"
    drivable_stream = client.get("/stream/drivable-area", buffered=False)
    assert drivable_stream.status_code == 200
    drivable_stream.close()


def test_avis_classical_vision_stops_when_no_lane_is_detected():
    import numpy as np

    processor = AvisClassicalVisionProcessor()
    result = processor.detect(None, np.zeros((192, 320, 3), dtype=np.uint8))

    assert result["lane_valid"] is False
    assert result["error"] == 0.0
    assert result["debug"]["drivable_mask"] is None



def test_avis_client_sends_reverse_speed_only_for_manual_controls():
    api = SimpleNamespace(Car=FakeCar)
    client = AvisEngineClient(api, "127.0.0.1", 25001)
    fake_car = client.car

    client.send_manual_control(-0.3, -0.2)
    client.close()

    assert fake_car.speed_commands == [-30, 0]
    assert fake_car.steering_commands == [-20, 0]



@pytest.mark.parametrize("missing_side", ["left", "right"])
def test_avis_model_uses_hough_only_for_roi_without_enough_model_lane_pixels(
    monkeypatch, missing_side
):
    import config_city as avis_conf
    import vision.city_vision_processing as shared_vision

    class FakeVisionProcessor:
        def __init__(self, mode):
            self.mode = mode

    monkeypatch.setattr(shared_vision, "VisionProcessor", FakeVisionProcessor)
    for name, value in {
        "LL_TOP_ROI": 0.0,
        "LL_BOTTOM_ROI": 1.0,
        "LL_LEFT_ROI": 0.0,
        "LL_RIGHT_ROI": 0.5,
        "RL_TOP_ROI": 0.0,
        "RL_BOTTOM_ROI": 1.0,
        "RL_LEFT_ROI": 0.5,
        "RL_RIGHT_ROI": 1.0,
    }.items():
        monkeypatch.setattr(avis_conf, name, value, raising=False)

    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["min_side_pixels"] = 4
    processor = _create_avis_vision_processor("ultralytics", settings)
    processor.min_side_pixels = 4
    processor.lane_class_id = 2
    processor.drivable_class_id = None

    semantic_map = np.zeros((12, 20), dtype=np.uint8)
    present_side = "right" if missing_side == "left" else "left"
    if present_side == "left":
        semantic_map[2:8, 4] = 2
    else:
        semantic_map[2:8, 15] = 2
    if missing_side == "left":
        semantic_map[2, 2] = 2
        fallback_x = 3
    else:
        semantic_map[2, 17] = 2
        fallback_x = 16

    processor._predict_ultralytics = lambda _frame: [
        SimpleNamespace(semantic_mask=SimpleNamespace(data=semantic_map))
    ]
    frame = np.zeros((12, 20, 3), dtype=np.uint8)
    fallback_mask = np.zeros((12, 20), dtype=np.uint8)
    fallback_mask[3:9, fallback_x] = 255
    calls = []

    def fake_hough_fallback(camera_frame, sides, *, roi_settings):
        assert camera_frame.shape == frame.shape
        calls.append(tuple(sides))
        return {"lane_mask": fallback_mask}

    monkeypatch.setattr(
        processor._hough_fallback_processor,
        "detect_roi_fallbacks",
        fake_hough_fallback,
    )

    drivable_mask, merged_mask, vehicles_mask = (
        processor._extract_masks_from_ultralytics(frame)
    )

    assert drivable_mask is None
    assert vehicles_mask is None
    assert calls == [(missing_side,)]
    assert processor._last_hough_fallback_sides == (missing_side,)
    assert np.count_nonzero(merged_mask[:, fallback_x]) == 6
    if missing_side == "left":
        assert merged_mask[2, 2] == 0
        assert np.count_nonzero(merged_mask[:, 15]) == 6
    else:
        assert merged_mask[2, 17] == 0
        assert np.count_nonzero(merged_mask[:, 4]) == 6


def test_avis_model_extracts_lane_lines_and_optional_drivable_area_only(monkeypatch):
    import numpy as np
    import vision.city_vision_processing as shared_vision

    class FakeVisionProcessor:
        def __init__(self, mode):
            self.mode = mode

    monkeypatch.setattr(shared_vision, "VisionProcessor", FakeVisionProcessor)
    processor = _create_avis_vision_processor("ultralytics", {})

    # Both a lane-only checkpoint and an older multi-class checkpoint are valid.
    assert processor._class_ids_from_names({
        0: "background",
        2: "lane_lines",
    }) == (2, None, None)
    assert processor._class_ids_from_names({
        0: "background",
        1: "ego_drivable_area",
        2: "lane_lines",
        3: "vehicles",
    }) == (2, 1, None)

    processor.lane_class_id = 2
    processor.drivable_class_id = 1
    semantic_map = np.array([[0, 1, 2]], dtype=np.uint8)
    processor._predict_ultralytics = lambda _frame: [
        SimpleNamespace(semantic_mask=SimpleNamespace(data=semantic_map))
    ]

    drivable_mask, lane_mask, vehicles_mask = processor._extract_masks_from_ultralytics(
        np.zeros((1, 3, 3), dtype=np.uint8)
    )

    assert drivable_mask.tolist() == [[0, 255, 0]]
    assert lane_mask.tolist() == [[0, 0, 255]]
    assert vehicles_mask is None


def _shifted_drivable_mask(center_x=130, *, height=192, width=320):
    mask = np.zeros((height, width), dtype=np.uint8)
    top = int(0.60 * height)
    bottom = int(0.72 * height)
    half_width = 65
    left = max(0, int(center_x) - half_width)
    right = min(width, int(center_x) + half_width)
    mask[top:bottom, left:right] = 255
    return mask


def test_avis_drivable_area_measurement_rejects_isolated_edge_speckles():
    mask = _shifted_drivable_mask(center_x=130)
    mask[116, 0] = 255
    mask[117, 319] = 255
    mask[118, 1] = 255

    measured = AvisDrivableAreaRecoveryController.measure_road_centre(mask)

    assert measured is not None
    assert measured["center_x"] == pytest.approx(130.0, abs=1.0)
    assert measured["error_px"] == pytest.approx(30.0, abs=1.0)
    assert measured["valid_rows"] >= 7


def test_avis_drivable_area_uses_a_five_inference_median_to_reject_flicker():
    recovery = AvisDrivableAreaRecoveryController()
    shifted = _shifted_drivable_mask(center_x=130)
    centred = _shifted_drivable_mask(center_x=160)

    masks = (shifted, centred, centred, centred, centred)
    for observation_id, mask in enumerate(masks, start=1):
        state = recovery.update(
            mask,
            observation_id=observation_id,
            observation_timestamp=10.0 + (observation_id - 1) * 0.2,
            enabled=True,
            allow_recovery=True,
            now=10.0 + (observation_id - 1) * 0.2,
        )

    assert state["active"] is False
    assert state["filtered_error_px"] == pytest.approx(0.0, abs=1.0)
    assert state["reason"] == "error_below_threshold"


def test_avis_drivable_area_requires_sustained_error_and_ignores_one_frame_dropout():
    recovery = AvisDrivableAreaRecoveryController()
    mask = _shifted_drivable_mask(center_x=130)

    for observation_id, timestamp in ((1, 10.0), (2, 10.2), (3, 10.4)):
        state = recovery.update(
            mask,
            observation_id=observation_id,
            observation_timestamp=timestamp,
            enabled=True,
            allow_recovery=True,
            now=timestamp,
        )
    assert state["active"] is False

    dropout = recovery.update(
        None,
        observation_id=4,
        observation_timestamp=10.5,
        enabled=True,
        allow_recovery=True,
        now=10.5,
    )
    assert dropout["active"] is False
    assert dropout["reason"] == "isolated_mask_dropout_ignored"

    for observation_id, timestamp in ((5, 11.0), (6, 11.5), (7, 11.9)):
        active = recovery.update(
            mask,
            observation_id=observation_id,
            observation_timestamp=timestamp,
            enabled=True,
            allow_recovery=True,
            now=timestamp,
        )
    assert active["active"] is True
    assert active["steering_override"] == pytest.approx(-0.35)
    assert active["active_remaining_seconds"] == pytest.approx(10.0)
    assert active["trigger_count"] == 1


def test_avis_drivable_area_does_not_retrigger_duplicate_control_ticks():
    recovery = AvisDrivableAreaRecoveryController()
    mask = _shifted_drivable_mask(center_x=130)
    state = None
    for observation_id, timestamp in (
        (1, 2.0), (2, 2.2), (3, 2.4), (4, 2.9), (5, 3.4), (6, 3.9)
    ):
        state = recovery.update(
            mask,
            observation_id=observation_id,
            observation_timestamp=timestamp,
            enabled=True,
            allow_recovery=True,
            now=timestamp,
        )
    assert state is not None and state["active"] is True

    duplicate = recovery.update(
        np.zeros_like(mask),
        observation_id=6,
        observation_timestamp=3.9,
        enabled=True,
        allow_recovery=True,
        now=4.5,
    )
    assert duplicate["active"] is True
    assert duplicate["trigger_count"] == 1


def test_avis_drivable_area_only_corrects_when_road_centre_is_left_of_image_centre():
    recovery = AvisDrivableAreaRecoveryController()
    road_on_right = _shifted_drivable_mask(center_x=185)

    state = None
    for observation_id, timestamp in enumerate(
        (1.0, 1.5, 2.0, 2.5, 3.0, 3.5), start=1
    ):
        state = recovery.update(
            road_on_right,
            observation_id=observation_id,
            observation_timestamp=timestamp,
            enabled=True,
            allow_recovery=True,
            now=timestamp,
        )

    assert state is not None
    assert state["active"] is False
    assert state["reason"] == "error_below_threshold"


def test_avis_drivable_area_recovery_resets_when_disabled_or_lane_change_owns_control():
    recovery = AvisDrivableAreaRecoveryController()
    mask = _shifted_drivable_mask(center_x=130)
    state = None
    for observation_id, timestamp in enumerate(
        (1.0, 1.2, 1.4, 2.0, 2.4, 2.9, 3.0), start=1
    ):
        state = recovery.update(
            mask,
            observation_id=observation_id,
            observation_timestamp=timestamp,
            enabled=True,
            allow_recovery=True,
            now=timestamp,
        )
    assert state is not None and state["active"] is True

    disabled = recovery.update(
        mask,
        observation_id=8,
        observation_timestamp=3.2,
        enabled=False,
        allow_recovery=True,
        now=3.2,
    )
    assert disabled["active"] is False
    assert disabled["reason"] == "disabled"

    suspended = recovery.update(
        mask,
        observation_id=9,
        observation_timestamp=3.4,
        enabled=True,
        allow_recovery=False,
        now=3.4,
    )
    assert suspended["active"] is False
    assert suspended["reason"] == "lane_change_or_non_lane_follow_control"


def test_avis_steering_override_uses_existing_rate_limit_and_tracks_error():
    controller = AvisSteeringController(max_steer_step=0.10)
    controller.last_steer = 0.20

    first = controller.update_override(-0.35, tracking_error=12.0)
    second = controller.update_override(-0.35, tracking_error=13.0)
    third = controller.update_override(-0.35, tracking_error=14.0)

    assert first == pytest.approx(0.10)
    assert second == pytest.approx(0.0)
    assert third == pytest.approx(-0.10)
    assert controller.last_steer == pytest.approx(-0.10)
    assert controller.prev_error == pytest.approx(14.0)
    assert controller.integral == pytest.approx(0.0)


@pytest.mark.parametrize("active_side", [None, "left", "right"])
def test_avis_model_lane_center_uses_midpoint_regardless_of_sticky_side(
    monkeypatch, active_side
):
    import vision.city_vision_processing as shared_vision

    class FakeVisionProcessor:
        def __init__(self, mode):
            self.mode = mode
            self.active_side = None
            self.last_lane_center = None
            self.vehicles_class_id = None

    monkeypatch.setattr(shared_vision, "VisionProcessor", FakeVisionProcessor)
    processor = _create_avis_vision_processor("ultralytics", {})
    processor.active_side = active_side

    lane_type, lane_center = processor._pick_sticky_lane(
        left_x=100,
        right_x=220,
        frame_center=160.0,
        lane_offset_px=20.0,
    )

    assert lane_type == "both"
    assert lane_center == pytest.approx(160.0)
    assert processor.last_lane_half_width == pytest.approx(60.0)
    assert processor.active_side is None


def test_avis_model_single_boundary_uses_last_measured_lane_half_width(monkeypatch):
    import vision.city_vision_processing as shared_vision

    class FakeVisionProcessor:
        def __init__(self, mode):
            self.mode = mode
            self.active_side = None
            self.last_lane_center = None
            self.vehicles_class_id = None

    monkeypatch.setattr(shared_vision, "VisionProcessor", FakeVisionProcessor)
    processor = _create_avis_vision_processor("ultralytics", {})

    processor._pick_sticky_lane(100, 220, 160.0, 20.0)

    lane_type, left_only_center = processor._pick_sticky_lane(
        left_x=100,
        right_x=None,
        frame_center=160.0,
        lane_offset_px=20.0,
    )
    assert lane_type == "only_left"
    assert left_only_center == pytest.approx(160.0)

    processor.active_side = "right"
    lane_type, right_only_center = processor._pick_sticky_lane(
        left_x=None,
        right_x=220,
        frame_center=160.0,
        lane_offset_px=20.0,
    )
    assert lane_type == "only_right"
    assert right_only_center == pytest.approx(160.0)


def test_avis_model_debug_shows_drivable_area_and_keeps_lane_pixels_red(monkeypatch):
    import numpy as np
    import vision.city_vision_processing as shared_vision

    received = {}

    class FakeVisionProcessor:
        def __init__(self, mode):
            received["mode"] = mode

        def _draw_debug(self, **kwargs):
            received["line_mask"] = kwargs.get("line_mask")
            received["drivable_mask"] = kwargs.get("drivable_mask")
            received["vehicles_mask"] = kwargs.get("vehicles_mask")
            return np.ascontiguousarray(kwargs["frame"]).copy()

    monkeypatch.setattr(shared_vision, "VisionProcessor", FakeVisionProcessor)
    processor = _create_avis_vision_processor("ultralytics", {})
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    lane_mask = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    result = processor._draw_debug(
        frame=frame,
        line_mask=lane_mask,
        drivable_mask=np.full((2, 3), 255, dtype=np.uint8),
        left_x=None,
        right_x=None,
        lane_center=1.5,
        lane_type="none",
        vehicles_mask=np.full((2, 3), 255, dtype=np.uint8),
    )

    assert received["mode"] == "ultralytics"
    assert received["line_mask"] is None
    assert np.array_equal(
        received["drivable_mask"],
        np.full((2, 3), 255, dtype=np.uint8),
    )
    assert received["vehicles_mask"] is None
    assert tuple(result[0, 0]) == (0, 0, 255)
    assert tuple(result[0, 1]) == (0, 0, 0)


def test_avis_lane_mask_preview_is_black_with_pure_red_selected_pixels():
    import cv2
    import numpy as np
    from avis_runtime import _colorize_avis_lane_mask

    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    preview = _colorize_avis_lane_mask(cv2, np, mask, mask.shape)

    assert preview.shape == (2, 2, 3)
    assert tuple(preview[0, 0]) == (0, 0, 0)
    assert tuple(preview[0, 1]) == (0, 0, 255)
    assert tuple(preview[1, 0]) == (0, 0, 255)


def test_avis_drivable_area_preview_uses_green_pixels_only():
    import cv2
    import numpy as np
    from avis_runtime import _colorize_avis_drivable_mask

    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    preview = _colorize_avis_drivable_mask(cv2, np, mask, mask.shape)

    assert preview.shape == (2, 2, 3)
    assert tuple(preview[0, 0]) == (0, 0, 0)
    assert tuple(preview[0, 1]) == (0, 255, 0)
    assert tuple(preview[1, 0]) == (0, 255, 0)


def test_avis_adaptive_roi_uses_last_seven_frames_to_expand_toward_escape():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    frame_width = 1000
    left, right = settings["ll_left_roi"], settings["ll_right_roi"]
    positions = (0.68, 0.54, 0.39, 0.25, 0.17, 0.11, 0.08)
    for ratio in positions:
        x = (left + (right - left) * ratio) * frame_width
        adaptive.observe(x, None, frame_width)

    snapshot = adaptive.snapshot()
    assert snapshot["ll"]["history_frames"] == 7
    assert snapshot["ll"]["expanded_left"] > 0
    assert snapshot["ll"]["expanded_right"] == 0
    assert snapshot["ll"]["left"] < left


def test_avis_adaptive_roi_restores_slowly_after_line_returns_to_base_roi_center():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    frame_width = 1000
    left, right = settings["ll_left_roi"], settings["ll_right_roi"]
    for ratio in (0.60, 0.42, 0.24, 0.16, 0.10):
        adaptive.observe((left + (right - left) * ratio) * frame_width, None, frame_width)

    before = adaptive.snapshot()["ll"]["expanded_left"]
    assert before > 0
    center_x = (left + (right - left) * 0.50) * frame_width
    for _ in range(7):
        adaptive.observe(center_x, None, frame_width)

    after = adaptive.snapshot()["ll"]["expanded_left"]
    assert 0 <= after < before
    for _ in range(20):
        adaptive.observe(center_x, None, frame_width)
    assert adaptive.snapshot()["ll"]["expanded_left"] == 0


def test_avis_adaptive_roi_expands_the_correct_edge_of_each_independent_roi():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    frame_width = 1000
    rl_left, rl_right = settings["rl_left_roi"], settings["rl_right_roi"]
    for ratio in (0.36, 0.50, 0.68, 0.82, 0.91):
        x = (rl_left + (rl_right - rl_left) * ratio) * frame_width
        adaptive.observe(None, x, frame_width)

    snapshot = adaptive.snapshot()
    assert snapshot["rl"]["expanded_right"] > 0
    assert snapshot["rl"]["expanded_left"] == 0
    assert snapshot["ll"]["expanded_left"] == 0
    assert snapshot["ll"]["expanded_right"] == 0


def test_avis_adaptive_roi_never_expands_the_inner_edges_toward_the_other_lane():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    frame_width = 1000

    # RL marking escapes toward the left, but its left edge is the inner edge.
    rl_left, rl_right = settings["rl_left_roi"], settings["rl_right_roi"]
    for ratio in (0.70, 0.54, 0.38, 0.22, 0.12, 0.08):
        adaptive.observe(
            None,
            (rl_left + (rl_right - rl_left) * ratio) * frame_width,
            frame_width,
        )

    # LL marking escapes toward the right, but its right edge is the inner edge.
    ll_left, ll_right = settings["ll_left_roi"], settings["ll_right_roi"]
    for ratio in (0.30, 0.48, 0.64, 0.80, 0.92, 0.96):
        adaptive.observe(
            (ll_left + (ll_right - ll_left) * ratio) * frame_width,
            None,
            frame_width,
        )

    snapshot = adaptive.snapshot()
    active = adaptive.active_settings()
    assert snapshot["rl"]["expanded_left"] == 0.0
    assert snapshot["ll"]["expanded_right"] == 0.0
    assert active["rl_left_roi"] == pytest.approx(rl_left)
    assert active["ll_right_roi"] == pytest.approx(ll_right)


def test_avis_adaptive_roi_can_be_disabled_without_changing_base_rectangles():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["adaptive_roi_enabled"] = False
    adaptive = AvisAdaptiveROIController(settings)
    frame_width = 1000
    left, right = settings["ll_left_roi"], settings["ll_right_roi"]
    for ratio in (0.60, 0.42, 0.24, 0.16, 0.10):
        adaptive.observe((left + (right - left) * ratio) * frame_width, None, frame_width)

    active = adaptive.active_settings()
    assert active["ll_left_roi"] == pytest.approx(left)
    assert active["ll_right_roi"] == pytest.approx(right)


def test_avis_named_profiles_save_load_import_export_and_persist(tmp_path):
    settings_path = tmp_path / "avis_settings.json"
    profile_path = tmp_path / "avis_profiles.json"
    state = AvisDashboardState(
        settings_path=settings_path,
        profile_path=profile_path,
    )
    state.update_settings(
        {
            "vision_backend": "classical",
            "min_speed_kmh": 7.5,
            "adaptive_roi_max_expansion_ratio": 0.18,
            "drivable_recovery_enabled": False,
        }
    )
    saved = state.save_profile("Night Track")
    assert saved["name"] == "Night Track"
    assert saved["settings"]["vision_backend"] == "classical"

    state.update_settings({"vision_backend": "ultralytics", "min_speed_kmh": 10.0})
    loaded = state.load_profile("Night Track")
    assert loaded["vision_backend"] == "classical"
    assert loaded["min_speed_kmh"] == pytest.approx(7.5)
    assert loaded["adaptive_roi_max_expansion_ratio"] == pytest.approx(0.18)
    assert loaded["drivable_recovery_enabled"] is False

    exported = state.export_profile("Night Track")
    restored = AvisDashboardState(
        settings_path=tmp_path / "other_settings.json",
        profile_path=tmp_path / "other_profiles.json",
    )
    imported = restored.import_profile(exported)
    assert imported["settings"]["min_speed_kmh"] == pytest.approx(7.5)
    assert restored.load_profile("Night Track")["vision_backend"] == "classical"
    assert restored.load_profile("Night Track")["drivable_recovery_enabled"] is False

    reloaded = AvisDashboardState(
        settings_path=tmp_path / "reloaded_settings.json",
        profile_path=profile_path,
    )
    assert any(
        profile["name"] == "Night Track"
        for profile in reloaded.profiles_snapshot()
    )
    reloaded.delete_profile("Night Track")
    assert all(
        profile["name"] != "Night Track"
        for profile in reloaded.profiles_snapshot()
    )


def test_dashboard_state_uses_and_protects_the_selected_mode_baseline(tmp_path):
    state = AvisDashboardState(
        initial_settings={"vision_backend": "ultralytics"},
        settings_path=tmp_path / "avis_settings_city.json",
        profile_path=tmp_path / "avis_profiles_city_local.json",
        default_profile_name="AVIS_StableV2-city",
    )
    assert state.active_profile_name() == "AVIS_StableV2-city"
    assert any(
        item["name"] == "AVIS_StableV2-city"
        for item in state.profiles_snapshot()
    )
    with pytest.raises(ValueError, match="baseline"):
        state.delete_profile("AVIS_StableV2-city")


@pytest.mark.parametrize(
    ("mode", "profile_name"),
    [("city", "AVIS_StableV2-city"), ("road", "AVIS_StableV2-road")],
)
def test_mode_startup_ignores_stale_local_settings_and_profile_selection(
    tmp_path, mode, profile_name
):
    local_settings = tmp_path / f"avis_settings_{mode}.json"
    local_settings.write_text(json.dumps({"min_speed_kmh": 2.0}), encoding="utf-8")
    profile_path = tmp_path / f"avis_profiles_{mode}_local.json"
    profile_path.write_text(json.dumps({
        "active_profile": "Old local profile",
        "profiles": [{"name": "Old local profile", "settings": {"min_speed_kmh": 3.0}}],
    }), encoding="utf-8")
    baseline = load_avis_mode_profile(mode)["settings"]
    state = AvisDashboardState(
        initial_settings=baseline,
        settings_path=local_settings,
        profile_path=profile_path,
        default_profile_name=profile_name,
        load_saved_settings=False,
    )
    settings, _ = state.settings_snapshot()
    assert state.active_profile_name() == profile_name
    assert settings["min_speed_kmh"] == baseline["min_speed_kmh"]
    assert settings["min_speed_kmh"] != 2.0
    assert any(item["name"] == "Old local profile" for item in state.profiles_snapshot())


def test_deleting_active_custom_city_profile_restores_city_baseline_settings(tmp_path):
    baseline = load_avis_mode_profile("city")["settings"]
    state = AvisDashboardState(
        initial_settings=baseline,
        settings_path=tmp_path / "city.json",
        profile_path=tmp_path / "profiles.json",
        default_profile_name="AVIS_StableV2-city",
        load_saved_settings=False,
    )
    state.update_settings({"min_speed_kmh": 3.0})
    state.save_profile("Custom City")
    state.update_settings({"min_speed_kmh": 2.0})
    restored = state.delete_profile("Custom City")
    assert state.active_profile_name() == "AVIS_StableV2-city"
    assert restored["min_speed_kmh"] == baseline["min_speed_kmh"]
    assert state.settings_snapshot()[0]["min_speed_kmh"] == baseline["min_speed_kmh"]


def test_maneuver_runtime_apply_isolated_and_profile_save_publishes_complete_profile(tmp_path):
    class RecordingGitHubSync:
        def __init__(self):
            self.published = []

        def publish_profile(self, profile):
            self.published.append(json.loads(json.dumps(profile)))
            return {"html_url": "https://github.com/example/profile"}

    sync = RecordingGitHubSync()
    profile_path = tmp_path / "profiles.json"
    state = AvisDashboardState(
        settings_path=tmp_path / "settings.json",
        profile_path=profile_path,
        github_sync=sync,
    )
    client = create_avis_dashboard_app(state).test_client()
    sequence = {"STRAIGHT": [{"distance_m": -4.0, "steering_value": 1.0}]}
    response = client.post("/api/maneuvers/apply", json={
        "city_maneuver_sequences_json": json.dumps(sequence),
        "city_maneuver_distance_scale": 1.2,
    })
    assert response.status_code == 200
    assert response.get_json()["settings"]["city_maneuver_distance_scale"] == pytest.approx(1.2)
    assert json.loads(response.get_json()["settings"]["city_maneuver_sequences_json"])["STRAIGHT"][0]["distance_m"] == -4.0
    assert response.get_json()["profile_saved"] is False
    assert sync.published == []
    assert not profile_path.exists()

    save = client.post("/api/profiles/save", json={
        "name": "Complete City",
        "settings": response.get_json()["settings"],
    })
    assert save.status_code == 200
    assert save.get_json()["github_synced"] is True
    assert len(sync.published) == 1
    published = sync.published[0]
    assert published["name"] == "Complete City"
    assert published["maneuvers"]["STRAIGHT"][0]["distance_m"] == -4.0
    assert json.loads(published["settings"]["city_maneuver_sequences_json"]) == published["maneuvers"]


def test_city_steering_skips_rate_limit_for_pid_and_override_while_road_keeps_it():
    city = AvisSteeringController(steer_limit=1.0, max_steer_step=0.1, rate_limit_enabled=False)
    assert city.update_override(-1.0) == -1.0
    assert city.update_override(1.0) == 1.0
    city.reset()
    city.kp, city.ki, city.kd = 1.0, 0.0, 0.0
    assert city.update(10.0) == 1.0
    assert city.update(-10.0) == -1.0

    road = AvisSteeringController(steer_limit=1.0, max_steer_step=0.1, rate_limit_enabled=True)
    assert road.update_override(1.0) == pytest.approx(0.1)


def test_city_crosswalk_and_obstacle_model_settings_are_validated_and_visible():
    updated = validate_avis_settings(
        dict(DEFAULT_AVIS_SETTINGS),
        {
            "obstacle_detection_enabled": False,
            "city_crosswalk_enabled": True,
            "city_crosswalk_stop_seconds": 5.0,
            "city_crosswalk_confirm_frames": 3,
            "cw_top_roi": 0.52,
        },
    )
    assert updated["obstacle_detection_enabled"] is False
    assert updated["city_crosswalk_enabled"] is True
    assert updated["city_crosswalk_stop_seconds"] == pytest.approx(5.0)
    assert updated["city_crosswalk_confirm_frames"] == 3
    assert updated["cw_top_roi"] == pytest.approx(0.52)
    for key in (
        "obstacle_detection_enabled",
        "city_crosswalk_enabled",
        "city_crosswalk_stop_seconds",
        "city_crosswalk_confirm_frames",
        "cw_top_roi", "cw_bottom_roi", "cw_left_roi", "cw_right_roi",
    ):
        assert f'data-setting="{key}"' in DASHBOARD_HTML
    with pytest.raises(ValueError, match="city_crosswalk_stop_seconds"):
        validate_avis_settings(
            dict(DEFAULT_AVIS_SETTINGS),
            {"city_crosswalk_stop_seconds": 0.1},
        )


def test_avis_named_profiles_reject_invalid_names_and_protect_baseline(tmp_path):
    state = AvisDashboardState(
        settings_path=tmp_path / "avis_settings.json",
        profile_path=tmp_path / "avis_profiles.json",
    )
    for name in ("", "../escape", "bad/name", "x" * 49):
        with pytest.raises(ValueError):
            state.save_profile(name)
    with pytest.raises(ValueError, match="cannot be deleted"):
        state.delete_profile("AVIS_StableV2")


def test_avis_profile_api_import_export_and_listing(tmp_path):
    state = AvisDashboardState(
        settings_path=tmp_path / "avis_settings.json",
        profile_path=tmp_path / "avis_profiles.json",
    )
    client = create_avis_dashboard_app(state).test_client()
    assert client.get("/api/profiles").status_code == 200
    imported = client.post(
        "/api/profiles/import",
        json={
            "schema_version": 1,
            "name": "Imported CV",
            "settings": {"vision_backend": "classical", "min_speed_kmh": 6.5},
        },
    )
    assert imported.status_code == 200
    assert imported.get_json()["settings"]["vision_backend"] == "classical"
    exported = client.get("/api/profiles/export?name=Imported%20CV")
    assert exported.status_code == 200
    document = json.loads(exported.get_data(as_text=True))
    assert document["name"] == "Imported CV"
    assert document["settings"]["min_speed_kmh"] == pytest.approx(6.5)


def test_avis_adaptive_roi_reconfiguration_resets_stale_expansion():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    width = 1000
    left, right = settings["ll_left_roi"], settings["ll_right_roi"]
    for ratio in (0.60, 0.42, 0.24, 0.16, 0.10):
        adaptive.observe((left + (right-left)*ratio)*width, None, width)
    assert adaptive.snapshot()["ll"]["expanded_left"] > 0

    adaptive.configure({"adaptive_roi_enabled": False})
    assert adaptive.snapshot()["ll"]["expanded_left"] == 0
    adaptive.configure({"adaptive_roi_enabled": True})
    assert adaptive.snapshot()["ll"]["expanded_left"] == 0


@pytest.mark.parametrize(
    ("phase", "expected_direction"),
    [
        ("STEER_LEFT", "left"),
        ("ACQUIRE_LEFT_LINE", "left"),
        ("STEER_RIGHT", "right"),
        ("ACQUIRE_RIGHT_LINE", "right"),
        ("WAIT_RETURN_DISTANCE", None),
        ("LEFT_LANE", None),
        ("RIGHT_LANE", None),
        ("FAILED", None),
    ],
)
def test_lane_change_phase_selects_only_its_destination_roi_for_adaptation(
    phase, expected_direction
):
    assert _avis_roi_lock_direction(phase) == expected_direction


def test_adaptive_roi_freezes_right_roi_during_left_change_and_restores_afterward():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    width = 1000
    ll_left, ll_right = settings["ll_left_roi"], settings["ll_right_roi"]
    rl_left, rl_right = settings["rl_left_roi"], settings["rl_right_roi"]

    adaptive.set_lane_change_direction("left")
    for _ in range(7):
        adaptive.observe(
            (ll_left + (ll_right - ll_left) * 0.05) * width,
            (rl_left + (rl_right - rl_left) * 0.98) * width,
            width,
        )

    state = adaptive.snapshot()
    active = adaptive.active_settings()
    assert state["rl"]["locked_by_lane_change"] is True
    assert state["rl"]["expanded"] is False
    assert state["rl"]["expanded_left"] == 0.0
    assert state["rl"]["expanded_right"] == 0.0
    assert active["rl_left_roi"] == pytest.approx(rl_left)
    assert active["rl_right_roi"] == pytest.approx(rl_right)
    assert state["ll"]["expanded_left"] > 0.0

    adaptive.set_lane_change_direction(None)
    for _ in range(3):
        adaptive.observe(
            None,
            (rl_left + (rl_right - rl_left) * 0.98) * width,
            width,
        )
    assert adaptive.snapshot()["rl"]["locked_by_lane_change"] is False
    assert adaptive.snapshot()["rl"]["expanded_right"] > 0.0


def test_adaptive_roi_freezes_left_roi_during_right_change():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    width = 1000
    ll_left, ll_right = settings["ll_left_roi"], settings["ll_right_roi"]
    rl_left, rl_right = settings["rl_left_roi"], settings["rl_right_roi"]

    adaptive.set_lane_change_direction("right")
    for _ in range(7):
        adaptive.observe(
            (ll_left + (ll_right - ll_left) * 0.02) * width,
            (rl_left + (rl_right - rl_left) * 0.98) * width,
            width,
        )

    state = adaptive.snapshot()
    active = adaptive.active_settings()
    assert state["ll"]["locked_by_lane_change"] is True
    assert state["ll"]["expanded"] is False
    assert state["ll"]["expanded_left"] == 0.0
    assert state["ll"]["expanded_right"] == 0.0
    assert active["ll_left_roi"] == pytest.approx(ll_left)
    assert active["ll_right_roi"] == pytest.approx(ll_right)
    assert state["rl"]["expanded_right"] > 0.0



def test_classical_roi_fallback_uses_houghlinesp_only_for_requested_roi(monkeypatch):
    import avis_lane_line_selection as selector_module

    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings.update({
        "ll_top_roi": 0.0,
        "ll_bottom_roi": 1.0,
        "ll_left_roi": 0.0,
        "ll_right_roi": 0.5,
        "rl_top_roi": 0.0,
        "rl_bottom_roi": 1.0,
        "rl_left_roi": 0.5,
        "rl_right_roi": 1.0,
    })
    processor = AvisClassicalVisionProcessor(settings)
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    hough_calls = []

    def fake_hough(binary, *, rho, theta, threshold, minLineLength, maxLineGap):
        hough_calls.append((binary.shape, threshold, minLineLength, maxLineGap))
        return np.asarray([[[20, 10, 20, 110]]], dtype=np.int32)

    monkeypatch.setattr(selector_module.cv2, "HoughLinesP", fake_hough)
    result = processor.detect_roi_fallbacks(
        frame,
        ["left"],
        roi_settings=settings,
    )

    assert len(hough_calls) == 1
    assert hough_calls[0][0] == (120, 100)
    assert hough_calls[0][1] == settings["hough_threshold"]
    assert result["left_x"] == pytest.approx(20.0)
    assert result["right_x"] is None
    assert np.count_nonzero(result["lane_mask"]) > 0
    assert np.count_nonzero(result["lane_mask"][:, 100:]) == 0


def test_avis_classical_vision_runs_hough_inside_temporarily_expanded_roi(monkeypatch):
    settings = dict(DEFAULT_AVIS_SETTINGS)
    adaptive = AvisAdaptiveROIController(settings)
    frame_width = 200
    left, right = settings["ll_left_roi"], settings["ll_right_roi"]
    for ratio in (0.60, 0.42, 0.24, 0.16, 0.10):
        adaptive.observe(
            (left + (right - left) * ratio) * frame_width,
            None,
            frame_width,
        )
    expected_width = int(round(
        (right - left + adaptive.snapshot()["ll"]["expanded_left"]) * frame_width
    ))
    assert adaptive.snapshot()["ll"]["expanded_left"] > 0

    processor = AvisClassicalVisionProcessor(
        settings,
        adaptive_roi_controller=adaptive,
    )
    observed_shapes = []
    def fake_threshold(roi_frame, _settings):
        observed_shapes.append(roi_frame.shape[:2])
        return np.zeros(roi_frame.shape[:2], dtype=np.uint8)

    monkeypatch.setattr(
        AvisClassicalVisionProcessor,
        "_threshold_roi",
        staticmethod(fake_threshold),
    )
    monkeypatch.setattr(
        "avis_classical_vision.cv2.HoughLinesP",
        lambda *args, **kwargs: None,
    )
    frame = np.zeros((100, frame_width, 3), dtype=np.uint8)
    processor.detect(None, rgb_frame=frame)

    base_width = int(round((right - left) * frame_width))
    assert expected_width > base_width
    assert observed_shapes[0][1] == expected_width


def test_avis_github_profile_paths_encode_spaces_once():
    from avis_profiles import AvisGitHubProfileSync

    sync = AvisGitHubProfileSync()
    assert sync._filename("Night Track") == "Night Track.json"
    assert sync._url("avis_profiles/Night Track.json").endswith(
        "/avis_profiles/Night%20Track.json?ref=main"
    )
    assert sync._url("avis_profiles/پروفایل.json").endswith(
        "/avis_profiles/%D9%BE%D8%B1%D9%88%D9%81%D8%A7%DB%8C%D9%84.json?ref=main"
    )



def _model_obstacle_prediction(
    obstacle_yes=0.95,
    lane_left=0.90,
):
    return {
        "valid": True,
        "obstacle_ahead": {
            "label": "yes" if obstacle_yes >= 0.5 else "no",
            "confidence": max(obstacle_yes, 1.0 - obstacle_yes),
            "probabilities": {"no": 1.0 - obstacle_yes, "yes": obstacle_yes},
        },
        "lane": {
            "label": "left" if lane_left >= 0.5 else "right",
            "confidence": max(lane_left, 1.0 - lane_left),
            "probabilities": {"right": 1.0 - lane_left, "left": lane_left},
        },
    }


def test_model_based_obstacle_trigger_requires_repeated_obstacle_yes_predictions():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_model_confirm_frames"] = 2
    # The lane head still reports RIGHT before the vehicle changes lanes.
    prediction = _model_obstacle_prediction(lane_left=0.10)

    first = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=prediction,
        observation_id=1, frame_width=320, now=10.0,
    )
    assert first["phase"] == controller.RIGHT_LANE
    assert first["obstacle_model_confirm_frames"] == 1

    second = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=prediction,
        observation_id=2, frame_width=320, now=10.1,
    )
    assert second["phase"] == controller.STEER_LEFT
    assert second["obstacle_trigger_sensor"] == "MODEL"
    assert second["steering_override"] < 0


def test_obstacle_model_confidence_threshold_blocks_low_confidence_yes_and_allows_high_confidence():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_model_confirm_frames"] = 1
    settings["obstacle_model_confidence_threshold"] = 0.96

    below_threshold = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=_model_obstacle_prediction(obstacle_yes=0.90, lane_left=0.10),
        observation_id=1, frame_width=320, now=10.0,
    )
    assert below_threshold["phase"] == controller.RIGHT_LANE
    assert below_threshold["obstacle_model_confirm_frames"] == 0
    assert below_threshold["obstacle_model_accepted"] is False
    assert below_threshold["obstacle_model_confidence_threshold"] == pytest.approx(0.96)
    assert below_threshold["steering_override"] is None

    settings["obstacle_model_confidence_threshold"] = 0.85
    above_threshold = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=_model_obstacle_prediction(obstacle_yes=0.90, lane_left=0.10),
        observation_id=2, frame_width=320, now=10.1,
    )
    assert above_threshold["phase"] == controller.STEER_LEFT
    assert above_threshold["obstacle_model_accepted"] is True
    assert above_threshold["obstacle_model_confidence_threshold"] == pytest.approx(0.85)
    assert above_threshold["steering_override"] < 0


def test_increasing_obstacle_confidence_threshold_resets_pending_confirmations():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_model_confirm_frames"] = 2
    settings["obstacle_model_confidence_threshold"] = 0.85
    prediction = _model_obstacle_prediction(obstacle_yes=0.90, lane_left=0.10)

    first = controller.update(
        sensors=[1500, 1500, 1500], speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=prediction, observation_id=1, frame_width=320, now=10.0,
    )
    assert first["obstacle_model_confirm_frames"] == 1
    assert first["obstacle_model_accepted"] is True

    settings["obstacle_model_confidence_threshold"] = 0.95
    second = controller.update(
        sensors=[1500, 1500, 1500], speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=prediction, observation_id=2, frame_width=320, now=10.1,
    )
    assert second["phase"] == controller.RIGHT_LANE
    assert second["obstacle_model_confirm_frames"] == 0
    assert second["obstacle_model_accepted"] is False
    assert second["obstacle_model_confidence_threshold"] == pytest.approx(0.95)


def test_obstacle_yes_starts_left_change_without_requiring_lane_head_to_say_left():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_model_confirm_frames"] = 1
    prediction = _model_obstacle_prediction(lane_left=0.10)

    state = controller.update(
        sensors=[100, 100, 100],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=settings,
        classifier_output=prediction,
        observation_id=1, frame_width=320, now=10.0,
    )
    assert state["phase"] == controller.STEER_LEFT
    assert state["obstacle_trigger_sensor"] == "MODEL"
    assert state["steering_override"] == pytest.approx(-settings["obstacle_lane_change_left_steer"])


def test_disabling_obstacle_avoidance_aborts_and_blocks_model_lane_changes():
    controller = AvisModelObstacleLaneChangeController()
    enabled = dict(DEFAULT_AVIS_SETTINGS)
    enabled["obstacle_model_confirm_frames"] = 1
    prediction = _model_obstacle_prediction(obstacle_yes=0.96, lane_left=0.10)

    active = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=enabled,
        classifier_output=prediction,
        observation_id=1, frame_width=320, now=10.0,
    )
    assert active["phase"] == controller.STEER_LEFT
    assert active["steering_override"] is not None

    disabled = dict(enabled)
    disabled["obstacle_lane_change_enabled"] = False
    cancelled = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=disabled,
        classifier_output=prediction,
        observation_id=2, frame_width=320, now=10.1,
    )
    assert cancelled["phase"] == controller.RIGHT_LANE
    assert cancelled["steering_override"] is None
    assert cancelled["active"] is False
    assert cancelled["safe_stop"] is False
    assert cancelled["obstacle_latched"] is False
    assert cancelled["obstacle_model_probability"] == pytest.approx(0.96)
    assert cancelled["obstacle_lane_prediction"] == "right"

    still_disabled = controller.update(
        sensors=[1500, 1500, 1500],
        speed_kmh=8.0, dt=0.1,
        left_x=100, right_x=220, settings=disabled,
        classifier_output=prediction,
        observation_id=3, frame_width=320, now=10.2,
    )
    assert still_disabled["phase"] == controller.RIGHT_LANE
    assert still_disabled["steering_override"] is None


def test_model_lane_output_drives_gentle_retries_in_both_directions():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings.update({
        "obstacle_model_confirm_frames": 1,
        "obstacle_lane_line_confirm_frames": 2,
        "obstacle_lane_change_steer_distance_m": 0.2,
        "obstacle_lane_change_retry_pulse_distance_m": 0.1,
        "obstacle_lane_change_retry_steer": 0.2,
        "obstacle_lane_line_search_max_distance_m": 10.0,
    })

    first = controller.update(
        sensors=[1500, 1500, 200], speed_kmh=0.0, dt=0.0,
        left_x=None, right_x=None, settings=settings,
        classifier_output=_model_obstacle_prediction(lane_left=0.10),
        observation_id=1, frame_width=320, now=10.0,
    )
    assert first["phase"] == controller.STEER_LEFT
    assert first["lane_change_attempt_number"] == 1
    assert first["steering_override"] == pytest.approx(-0.30)

    second_attempt = controller.update(
        sensors=[1500, 1500, 200], speed_kmh=8.0, dt=0.1,
        left_x=None, right_x=None, settings=settings,
        classifier_output=_model_obstacle_prediction(lane_left=0.10),
        observation_id=2, frame_width=320, now=10.1,
    )
    assert second_attempt["phase"] == controller.STEER_LEFT
    assert second_attempt["lane_change_attempt_number"] == 2
    assert second_attempt["steering_override"] == pytest.approx(-0.20)

    third_attempt = controller.update(
        sensors=[1500, 1500, 200], speed_kmh=8.0, dt=0.1,
        left_x=None, right_x=None, settings=settings,
        classifier_output=_model_obstacle_prediction(lane_left=0.10),
        observation_id=3, frame_width=320, now=10.2,
    )
    assert third_attempt["phase"] == controller.STEER_LEFT
    assert third_attempt["lane_change_attempt_number"] == 3
    assert third_attempt["steering_override"] == pytest.approx(-0.20)

    first_left_vote = controller.update(
        sensors=[1500, 1500, 200], speed_kmh=0.0, dt=0.0,
        left_x=None, right_x=None, settings=settings,
        classifier_output=_model_obstacle_prediction(obstacle_yes=0.05, lane_left=0.90),
        observation_id=4, frame_width=320, now=10.3,
    )
    assert first_left_vote["phase"] == controller.STEER_LEFT
    assert first_left_vote["model_lane_confirm_frames"] == 1

    left_confirmed = controller.update(
        sensors=[1500, 1500, 200], speed_kmh=0.0, dt=0.0,
        left_x=None, right_x=None, settings=settings,
        classifier_output=_model_obstacle_prediction(obstacle_yes=0.05, lane_left=0.90),
        observation_id=5, frame_width=320, now=10.4,
    )
    assert left_confirmed["phase"] == controller.WAIT_RETURN_DISTANCE
    assert left_confirmed["return_distance_stage"] == "WAITING_FOR_RETURN_DISTANCE"
    assert left_confirmed["return_distance_remaining_m"] == pytest.approx(4.0)

    def wait_tick(sensors, observation_id, speed, dt, lane_left=0.90):
        return controller.update(
            sensors=sensors, speed_kmh=speed, dt=dt,
            left_x=None, right_x=None, settings=settings,
            classifier_output=_model_obstacle_prediction(
                obstacle_yes=0.05, lane_left=lane_left
            ),
            observation_id=observation_id, frame_width=320,
            now=1000.0 + observation_id,
        )

    # Sensor readings are deliberately contradictory; only travelled distance
    # controls when the return manoeuvre starts.
    wait_25 = wait_tick([0, 0, 0], 6, 36.0, 0.25)
    assert wait_25["phase"] == controller.WAIT_RETURN_DISTANCE
    assert wait_25["return_distance_travelled_m"] == pytest.approx(2.5)
    assert wait_25["return_distance_remaining_m"] == pytest.approx(1.5)

    wait_35 = wait_tick([None, None, None], 7, 36.0, 0.1)
    assert wait_35["phase"] == controller.WAIT_RETURN_DISTANCE
    assert wait_35["return_distance_travelled_m"] == pytest.approx(3.5)
    assert wait_35["return_distance_remaining_m"] == pytest.approx(0.5)

    wait_399 = wait_tick([1500, 1500, 1500], 8, 36.0, 0.049)
    assert wait_399["phase"] == controller.WAIT_RETURN_DISTANCE
    assert wait_399["return_distance_travelled_m"] == pytest.approx(3.99)
    assert wait_399["return_distance_remaining_m"] == pytest.approx(0.01)

    return_started = wait_tick([0, 0, 0], 9, 36.0, 0.001, lane_left=0.10)
    assert return_started["phase"] == controller.STEER_RIGHT
    assert return_started["return_reason"] == "CONFIGURED_DISTANCE_AFTER_LEFT_LANE"
    assert return_started["steering_override"] == pytest.approx(0.30)
    assert return_started["lane_change_attempt_number"] == 1

    right_retry = wait_tick([0, 0, 0], 11, 8.0, 0.1, lane_left=0.90)
    assert right_retry["phase"] == controller.STEER_RIGHT
    assert right_retry["lane_change_attempt_number"] == 2
    assert right_retry["steering_override"] == pytest.approx(0.20)

    another_right_retry = wait_tick([0, 0, 0], 12, 8.0, 0.1, lane_left=0.90)
    assert another_right_retry["phase"] == controller.STEER_RIGHT
    assert another_right_retry["lane_change_attempt_number"] == 3
    assert another_right_retry["steering_override"] == pytest.approx(0.20)

    first_right_vote = wait_tick([0, 0, 0], 13, 0.0, 0.0, lane_left=0.10)
    assert first_right_vote["phase"] == controller.STEER_RIGHT
    assert first_right_vote["model_lane_confirm_frames"] == 1

    right_confirmed = wait_tick([0, 0, 0], 14, 0.0, 0.0, lane_left=0.10)
    assert right_confirmed["phase"] == controller.RIGHT_LANE
    assert right_confirmed["steering_override"] is None
    assert right_confirmed["return_reason"] == "RIGHT_LANE_CONFIRMED_BY_MODEL"


def test_configured_return_distance_ignores_right_sensor_and_has_no_sensor_timeout():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_pass_sensor_timeout_seconds"] = 0.1
    settings["obstacle_lane_line_search_max_distance_m"] = 40.0
    controller.phase = controller.WAIT_RETURN_DISTANCE
    controller.left_lane_distance_m = 0.0
    controller.return_distance_stage = "WAITING_FOR_RETURN_DISTANCE"

    for observation_id in range(1, 3):
        state = controller.update(
            sensors=[0, 0, 0],
            speed_kmh=36.0,
            dt=0.1,
            left_x=None,
            right_x=None,
            settings=settings,
            classifier_output=None,
            observation_id=observation_id,
            frame_width=320,
            now=1000.0 * observation_id,
        )
        assert state["phase"] == controller.WAIT_RETURN_DISTANCE
        assert state["safe_stop"] is False

    just_before_return = controller.update(
        sensors=[0, 0, 0],
        speed_kmh=36.0,
        dt=0.19,
        left_x=None,
        right_x=None,
        settings=settings,
        classifier_output=None,
        observation_id=3,
        frame_width=320,
        now=3000.0,
    )
    assert just_before_return["phase"] == controller.WAIT_RETURN_DISTANCE
    assert just_before_return["return_distance_travelled_m"] == pytest.approx(3.9)

    state = controller.update(
        sensors=[0, 0, 0],
        speed_kmh=3.6,
        dt=0.1,
        left_x=None,
        right_x=None,
        settings=settings,
        classifier_output=None,
        observation_id=4,
        frame_width=320,
        now=4000.0,
    )
    assert state["phase"] == controller.STEER_RIGHT
    assert state["return_distance_travelled_m"] == 0.0
    assert state["safe_stop"] is False
    assert state["steering_override"] == pytest.approx(
        settings["obstacle_lane_change_right_steer"]
    )


def test_model_lane_change_uses_configured_return_distance():
    controller = AvisModelObstacleLaneChangeController()
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings["obstacle_lane_change_return_distance_m"] = 2.0
    controller.phase = controller.WAIT_RETURN_DISTANCE

    state = controller.update(
        sensors=None,
        speed_kmh=36.0,
        dt=0.2,
        left_x=None,
        right_x=None,
        settings=settings,
        classifier_output=None,
        observation_id=1,
        frame_width=320,
    )

    assert state["phase"] == controller.STEER_RIGHT
    assert state["return_after_distance_m"] == pytest.approx(2.0)
    assert state["return_reason"] == "CONFIGURED_DISTANCE_AFTER_LEFT_LANE"



def test_model_lane_changes_retry_past_search_distance_without_sensors_or_failed():
    settings = dict(DEFAULT_AVIS_SETTINGS)
    settings.update({
        "obstacle_lane_line_confirm_frames": 2,
        "obstacle_lane_change_steer_distance_m": 0.10,
        "obstacle_lane_change_speed_kmh": 4.5,
        "obstacle_lane_change_retry_pulse_distance_m": 0.05,
        "obstacle_lane_change_retry_steer": 0.20,
        # This legacy UI/config value must no longer stop model-controlled turns.
        "obstacle_lane_line_search_max_distance_m": 0.10,
    })

    for target_side in ("left", "right"):
        controller = AvisModelObstacleLaneChangeController()
        controller.phase = (
            controller.STEER_LEFT if target_side == "left"
            else controller.STEER_RIGHT
        )
        controller._start_target_line_tracking(target_side)

        previous_lane = "right" if target_side == "left" else "left"
        lane_left_probability = 0.10 if previous_lane == "right" else 0.90
        expected_sign = -1.0 if target_side == "left" else 1.0

        for observation_id in range(1, 9):
            state = controller.update(
                sensors=None,
                speed_kmh=36.0,
                dt=0.001 if observation_id == 1 else 0.25,
                left_x=None,
                right_x=None,
                settings=settings,
                classifier_output=_model_obstacle_prediction(
                    obstacle_yes=0.05,
                    lane_left=lane_left_probability,
                ),
                observation_id=observation_id,
                frame_width=320,
                now=1000.0 + observation_id,
            )
            assert state["phase"] in {
                controller.STEER_LEFT, controller.ACQUIRE_LEFT_LINE,
                controller.STEER_RIGHT, controller.ACQUIRE_RIGHT_LINE,
            }
            assert state["failed"] is False
            assert state["safe_stop"] is False
            assert state["search_limit_reached"] is False
            assert state["steering_override"] * expected_sign > 0.0
            assert state["sensor_distances_cm"] == [None, None, None]

        assert controller.line_search_distance_m > settings[
            "obstacle_lane_line_search_max_distance_m"
        ]
        assert state["lane_change_attempt_number"] >= 7


def test_avis_onnx_classifier_uses_roadforge_task_metadata_and_training_preprocess(
    tmp_path, monkeypatch
):
    tasks = [
        {
            "key": "obstacle_ahead",
            "name": "Obstacle ahead",
            "classes": ["no", "yes"],
            "output_name": "logits_obstacle_ahead",
            "output_index": 0,
        },
        {
            "key": "lane",
            "name": "Lane",
            "classes": ["right", "left"],
            "output_name": "logits_lane",
            "output_index": 1,
        },
    ]
    metadata = {
        "task": "classification",
        "roadforge_format": "avis_multitask_classification_v1",
        "backbone": "resnet18",
        "input_size": "224",
        "normalization_mean": json.dumps([0.485, 0.456, 0.406]),
        "normalization_std": json.dumps([0.229, 0.224, 0.225]),
        "tasks": json.dumps(tasks),
    }

    class FakeSession:
        def __init__(self):
            self.feed = None

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map=metadata)

        def get_inputs(self):
            return [
                SimpleNamespace(
                    name="images",
                    type="tensor(float)",
                    shape=["batch", 3, 224, 224],
                )
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="logits_obstacle_ahead"),
                SimpleNamespace(name="logits_lane"),
            ]

        def get_providers(self):
            return self.providers

        def run(self, output_names, feeds):
            assert output_names == ["logits_obstacle_ahead", "logits_lane"]
            self.feed = feeds["images"]
            return [
                np.asarray([[0.0, 2.0]], dtype=np.float32),
                np.asarray([[2.0, 0.0]], dtype=np.float32),
            ]

    fake_session = FakeSession()
    dll_events = []

    def create_session(_path, providers):
        dll_events.append("session")
        fake_session.providers = list(providers)
        return fake_session

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        preload_dlls=lambda: dll_events.append("preload"),
        InferenceSession=create_session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    checkpoint = tmp_path / "avis_classifier.onnx"
    checkpoint.write_bytes(b"mock ONNX placeholder")

    classifier = AvisObstacleLaneClassifier(checkpoint)
    assert dll_events == ["preload", "session"]
    assert classifier.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    frame_bgr = np.empty((32, 48, 3), dtype=np.uint8)
    frame_bgr[:] = [10, 128, 240]  # BGR input must become RGB [240, 128, 10].
    prediction = classifier.predict(frame_bgr)

    assert prediction["valid"] is True
    assert prediction["backbone"] == "resnet18"
    assert prediction["obstacle_ahead"]["label"] == "yes"
    assert prediction["lane"]["label"] == "right"
    assert prediction["obstacle_ahead"]["probabilities"]["yes"] > 0.85
    assert prediction["lane"]["probabilities"]["right"] > 0.85

    assert fake_session.feed.shape == (1, 3, 224, 224)
    assert fake_session.feed.dtype == np.float32
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    rgb_values = np.asarray([240.0, 128.0, 10.0], dtype=np.float32) / 255.0
    expected = (rgb_values - mean) / std
    for channel in range(3):
        np.testing.assert_allclose(
            fake_session.feed[0, channel],
            expected[channel],
            rtol=0.0,
            atol=1e-6,
        )
