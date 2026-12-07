import json
import math
import shutil
import sys
import unittest
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import TaskDisabledException, og
from ok.core.events import communicate
from ok.device.capture_methods.bitblt import ForegroundBitBltCaptureMethod
from ok.task.exceptions import FinishedException
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.tasks import config_form
from ok.util.config import Config
from PySide6.QtCore import QEvent, QTimer
from PySide6.QtWidgets import QApplication

from src.combat import META as COMBAT_META
from src.core.base_mixin.map_mixin import MapLocalizationError, MapLockedError, MapUnavailableError, WaypointLockedError
from src.core.config_migration import migrate_config_file_keys
from src.core.game_window import ManualCaptureError
from src.data.feature_list import FeatureList
from src.data.game_map import map_catalog
from src.data.lang import LangAccessor
from src.gui.route_tab import RouteTab, _NewRouteDialog
from src.image.kibo_hunt import (
    has_kibo_target_lock,
    hunt_view,
    shiny_badge_rim,
    special_kibo_markers,
)
from src.image.route_navigation import (
    MinimapLocator,
    SceneMatch,
    _rotation_fields,
    encode_scene,
    minimap_heading,
    scene_image,
)
from src.patches import cascade_dropdown_patch
from src.route import store as route_storage
from src.route.base_scheduler import BaseScheduler, RoutePause
from src.route.default_scheduler import DefaultScheduler, PointResult
from src.route.navigation import (
    FlightControl,
    RecordedLine,
    RouteKeys,
    RouteNavigationError,
    RoutePathBlocked,
    RouteRecorder,
    RouteSteering,
    _flight_hovers,
)
from src.route.registry import route_labels
from src.route.shiny_scheduler import ShinyRouteCombat, ShinyScheduler
from src.route.store import RoutePoint, RoutePose, RouteStore
from src.route.task import BaseRouteTask, RecordingControl
from src.tasks.onetime.run_route_task import RunRouteTask

FIXTURES = Path(__file__).parent / "fixtures"
TWO_TYPES = """from src.route import DefaultScheduler
from src.route.shiny_scheduler import ShinyScheduler

META = {
    "shiny": {"name": "刷闪", "scheduler": ShinyScheduler},
    "walk": {"name": "Walk", "scheduler": DefaultScheduler},
}
"""


class TestRouteTransfer(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = RouteStore(self.root / "source" / "route")
        self.area = map_catalog()[100000]
        self.waypoint = self.area.waypoint(1000003)
        self.route = self.store.create("北线", self.area, self.waypoint, self.waypoint.spawn_xz, type_id="shiny")
        self.start = self.route.start(0)
        self.site = (self.start[0]+23, self.start[1])
        self.segment = (RoutePose(self.start, False), RoutePose(self.site, False))

    def manager(self):
        tab = RouteTab(self.store)
        task = RunRouteTask(Mock(), Mock())
        task.config = task.default_config.copy()
        tab.executor = SimpleNamespace(device_manager=SimpleNamespace(capture_method=object()),
                                       current_task=None, current_job=None, exclusive_owner=None, onetime_tasks=[task],
                                       get_task_by_class=lambda cls: task if isinstance(task, cls) else None)
        self.addCleanup(tab.close)
        return tab

    def test_same_type_uses_each_folders_code_and_reloads_on_next_run(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        shutil.copytree(route.directory, self.store.directory / "重命名-副本")
        other = self.store.load("重命名-副本")
        source = """from pathlib import Path
from src.route import BaseScheduler
Path(__file__).with_suffix(".started").touch()

class Local(BaseScheduler):
    def run(self):
        from .helper import value
        self.task.events.append((__name__, value + 1))

META = {"shiny": {"name": "自定义", "scheduler": Local}}
"""
        for i, item in enumerate((route, other)):
            item.meta_file.write_text(source, encoding="utf-8")
            (item.directory / "helper.py").write_text(f"value = {i}", encoding="utf-8")
        task = RunRouteTask(Mock(), SimpleNamespace(tr=str))
        task.events = []
        with patch("src.tasks.onetime.run_route_task.route_store", self.store):
            self.assertEqual(set(task.route_choices()), set(self.store.folders()))
            self.assertEqual(route_labels(route), {"shiny": "自定义"})
            self.assertFalse(list(self.store.directory.glob("*/meta.started")))
            for item in (route, other, route):
                task.config = {"路线队列": [item.directory.name]}
                task.run()
                route.meta_file.write_text(source.replace("value + 1", "value + 9"), encoding="utf-8")
        self.assertEqual([value for _, value in task.events], [1, 2, 9])
        for name, _ in task.events:
            self.assertNotIn(name, sys.modules)
            self.assertNotIn(name + ".helper", sys.modules)

    def test_only_local_meta_is_used_and_missing_v3_meta_gets_the_default(self):
        folder = self.store.directory
        shared = folder / "meta.py"
        shared.write_text(TWO_TYPES, encoding="utf-8")
        (folder / "helper.py").touch()
        self.route.meta_file.unlink()
        route = self.store.load(self.route.directory.name)
        self.assertEqual(route_labels(route), {"shiny": "刷闪"})
        self.assertFalse((route.directory / "helper.py").exists())
        route.meta_file.write_text(TWO_TYPES, encoding="utf-8")
        self.assertEqual(route_labels(self.store.load(route.directory.name))["walk"], "Walk")
        self.assertEqual(shared.read_text(encoding="utf-8"), TWO_TYPES)
        self.assertFalse((folder / "meta.py.bak").exists())

    def test_invalid_meta_only_blocks_its_own_route_and_folder_stays_accessible(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        route = self.store.save_segment(self.route, 0, self.segment)
        other = self.store.create("正常", self.area, self.waypoint, self.start, type_id="shiny")
        self.store.save_segment(other, 0, self.segment)
        task = RunRouteTask(Mock(), SimpleNamespace(tr=str))
        for source in ("META = []", "META = {'scheduler': str}", "META = {'scheduler': lambda *_: None}",
                       "raise RuntimeError('broken')", "META = {"):
            route.meta_file.write_text(source, encoding="utf-8")
            with self.assertRaises(RouteNavigationError) as error:
                task.run_route(route)
            self.assertIn(str(route.meta_file), str(error.exception))
            self.assertEqual(route.meta_file.read_text(encoding="utf-8"), source)
        tab._refresh(route.directory.name)
        self.assertIn(str(route.meta_file), tab.config_error.text())
        self.assertFalse(tab.run_button.isEnabled())
        self.assertTrue(tab.new.isEnabled())
        with patch("src.gui.route_tab.QDesktopServices.openUrl") as open_url:
            tab.open_folder.click()
            self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), route.directory.resolve())
        tab.routes.setCurrentIndex(tab.routes.findData(other.directory.name))
        self.assertTrue(tab.config_error.isHidden())
        self.assertTrue(tab.run_button.isEnabled())
        with task.watching("shiny", other) as instance:
            self.assertIsInstance(instance, ShinyScheduler)

    def test_copied_folder_includes_its_own_configuration(self):
        self.store.save_segment(self.route, 0, self.segment)
        fresh = RouteStore(self.root / "fresh" / "route")
        shutil.copytree(self.route.directory, fresh.directory / "renamed-on-copy")
        shutil.rmtree(self.store.directory)
        route = fresh.load(fresh.folders()[0])
        self.assertEqual(route.waypoint_id, self.waypoint.id)
        self.assertEqual(route.segment(0), self.segment)
        self.assertEqual({p.name for p in route.directory.iterdir()}, {"route.json", "0001.jsonl", "meta.py"})
        manifest = json.loads((route.directory / "route.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest), {"name", "area", "waypoint", "origin", "version", "type", "options"})
        self.assertEqual((manifest["version"], manifest["type"]), (3, "shiny"))
        self.assertEqual(route.points, (RoutePoint(self.site),))

    def test_task_ignores_previous_task_and_selection_key(self):
        old = self.root / "ShinyRouteTask.json"
        old.write_text(json.dumps({"刷闪路线": self.route.directory.name}), encoding="utf-8")
        with patch.object(Config, "config_folder", str(self.root)):
            task = RunRouteTask(Mock(), Mock())
            task.load_config()
            self.assertEqual(task.config["路线队列"], [])
            (self.root / "RunRouteTask.json").write_bytes(old.read_bytes())
            task.load_config()
            self.assertEqual(task.config["路线队列"], [])

    def test_existing_v3_selection_becomes_first_queue_item_without_overwriting_saved_queue(self):
        key = self.route.directory.name
        path = self.root / "RunRouteTask.json"
        with patch.object(Config, "config_folder", str(self.root)):
            task = RunRouteTask(Mock(), Mock())
            path.write_text(json.dumps({"路线": key}), encoding="utf-8")
            migrate_config_file_keys("RunRouteTask", task.config_key_migrations)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["路线队列"], key)
            task.load_config()
            self.assertEqual(task.config["路线队列"], [key])
            self.assertFalse(task.config["循环运行"])
            task.config["路线队列"] = [key, "other", key]
            task.config["循环运行"] = True
            task.load_config()
            self.assertEqual(task.config["路线队列"], [key, "other", key])
            self.assertTrue(task.config["循环运行"])
            path.write_text(json.dumps({"路线": ""}), encoding="utf-8")
            task.load_config()
            self.assertEqual(task.config["路线队列"], [])

    def test_run_route_pauses_for_a_shiny_during_a_teleport_retry(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        task = RunRouteTask(Mock(), SimpleNamespace(tr=str))
        task.config = {"路线队列": [route.directory.name] * 2, "循环运行": True}
        task.loop = lambda **_: range(3)
        task._can_drive = Mock(return_value=True)
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg"))
        candidates = list(special_kibo_markers(hunt_view(frame)))
        self.assertTrue(any(math.dist(p, (345, 295)) < 8 for p in candidates))
        task._map_hud = Mock(return_value=False)
        task._map_text = Mock(return_value=[])
        task.log_info = Mock()
        task.replay_segment = Mock()

        def teleport(area, waypoint):
            if task.teleport_to.call_count == 1:
                raise MapUnavailableError("map covered")
            task._inspect_frame(frame)

        task.teleport_to = Mock(side_effect=teleport)
        with patch("src.tasks.onetime.run_route_task.route_store", self.store):
            task.run()
        self.assertEqual(task.teleport_to.call_args_list, [call(route.area_id, route.waypoint_id)] * 2)
        task.replay_segment.assert_not_called()
        task.executor.pause.assert_called_once()
        self.assertTrue(task.log_info.call_args.kwargs["notify"])
        self.assertIs(task.log_info.call_args.kwargs["images"], frame)
        self.assertIsNone(task.scheduler)
        self.assertIsNone(task.running_route_key)

    def test_one_off_scheduler_owns_the_whole_run_and_does_not_replace_the_registered_type(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        route = self.store.save_segment(route, 1, self.segment[::-1])
        task = RunRouteTask(Mock(), Mock())
        task.info_set = Mock()
        task.teleport_to = Mock()
        task.replay_segment = Mock()
        task.rejoin_segment = Mock()
        task.loop = Mock(side_effect=AssertionError("Custom scheduler must own the loop"))
        instances = []

        class CustomScheduler(BaseScheduler):
            def run(self):
                instances.append(self)
                self.go_to_point(1, rejoin=True)
                self.go_to_start()
                self.go_to_point(0)

        for _ in range(2):
            task.run_route(route, scheduler=CustomScheduler)
            self.assertIsNone(task.scheduler)
        self.assertIsNot(instances[0], instances[1])
        self.assertEqual(task.teleport_to.call_count, 2)
        self.assertEqual(task.rejoin_segment.call_args_list, [call(route, 1, self.segment[::-1])] * 2)
        self.assertEqual(task.replay_segment.call_args_list, [call(route, 0, self.segment)] * 2)
        with task.watching("shiny", route) as scheduler:
            self.assertIsInstance(scheduler, ShinyScheduler)
        with self.assertRaises(ValueError):
            task.run_route(route, scheduler=lambda *_: instances[0])
        with self.assertRaises(TypeError):
            task.run_route(route, scheduler=lambda *_: object())

    def test_registry_replacement_controls_preview_frames_inputs_and_execution(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        task = RunRouteTask(Mock(), Mock())
        task.events = events = []
        route.meta_file.write_text("""from src.route import BaseScheduler

class Observer(BaseScheduler):
    def on_frame(self, frame):
        self.task.events.append(("frame", frame))

    def before_input(self):
        self.task.events.append("input")

    def run(self):
        self.task.events.append("custom run")

META = {"name": "观察", "scheduler": lambda task, route: Observer(task, route)}
""", encoding="utf-8")
        self.assertEqual(route_labels(route), {"shiny": "观察"})
        def record(*_):
            task.scheduler.on_frame("record")
            return self.segment

        with patch.object(task, "_record_motion", side_effect=record):
            task.edit_segment(route, 0, RecordingControl(), Mock(), self.store)
        task.replay_segment = Mock()
        with patch("src.route.navigation.capture_manual_frame", return_value="preview"):
            task.preview_segment(route, 0)
        self.assertEqual(events, [("frame", "record"), ("frame", "preview")])
        self.assertIsNone(task.scheduler)
        with task.watching("shiny", route), patch("src.core.base_game_task.BaseGameTask.send_key"):
            task.send_key("t")
        task.run_route(route)
        self.assertEqual(events, [("frame", "record"), ("frame", "preview"), "input", "custom run"])

    def test_existing_route_switches_type_without_changing_its_points_or_options(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        route = self.store.save_segment(self.route, 0, self.segment, options={"actions": ["visit"]})
        segment = route.directory / "0001.jsonl"
        original = segment.read_bytes()
        tab = self.manager()
        tab.show()
        app.processEvents()
        self.assertFalse(tab.route_type.isVisible())
        with route.meta_file.open("a", encoding="utf-8") as stream:
            stream.write('\nMETA["walk"] = {"name": "Walk", "scheduler": DefaultScheduler}\n')
        with patch.object(tab, "isActiveWindow", return_value=True):
            tab.changeEvent(QEvent(QEvent.ActivationChange))
        self.assertTrue(tab.route_type.isVisible())
        tab.route_type.setCurrentIndex(tab.route_type.findData("walk"))
        tab.route_type.activated.emit(tab.route_type.currentIndex())
        changed = self.store.load(route.directory.name)
        self.assertEqual(changed.type_id, "walk")
        self.assertEqual(changed.points, route.points)
        self.assertEqual(segment.read_bytes(), original)
        self.assertEqual(self.store.set_type(changed, "shiny"), route)

    def test_rejects_other_versions_without_modifying_files_or_offering_the_route(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        manifest = route.directory / "route.json"
        data = json.loads(manifest.read_bytes())
        route.meta_file.unlink()
        task = RunRouteTask(Mock(), Mock())
        for version in (1, 2, 3.0, 4, None):
            with self.subTest(version=version), patch("src.tasks.onetime.run_route_task.route_store", self.store):
                manifest.write_text(json.dumps(dict(data, version=version)), encoding="utf-8")
                original = {p.name: p.read_bytes() for p in route.directory.iterdir()}
                with self.assertRaisesRegex(ValueError, "Unsupported route version"):
                    self.store.load(route.directory.name)
                with self.assertRaises(ValueError):
                    self.store.set_type(route, "walk")
                self.assertEqual(task.route_choices(), {})
                self.assertEqual({p.name: p.read_bytes() for p in route.directory.iterdir()}, original)

    def test_v3_requires_the_current_manifest_fields(self):
        manifest = self.route.directory / "route.json"
        data = json.loads(manifest.read_bytes())
        for key in data:
            with self.subTest(missing=key):
                incomplete = data.copy()
                del incomplete[key]
                manifest.write_text(json.dumps(incomplete), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.load(self.route.directory.name)
        manifest.write_text(json.dumps(dict(data, kibo="portrait")), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.load(self.route.directory.name)

    def test_navigation_only_type_runs_once_and_rejects_mismatched_tasks_before_movement(self):
        route = self.store.create("walk", self.area, self.waypoint, self.start, type_id="walk")
        route = self.store.save_segment(route, 0, self.segment)
        walk = RunRouteTask(Mock(), SimpleNamespace(tr=str))
        walk.teleport_to = Mock()
        walk.replay_segment = Mock()
        walk.info_set = Mock()
        walk.loop = lambda **_: range(3)
        walk.config = {"路线队列": [route.directory.name]}
        with patch("src.tasks.onetime.run_route_task.route_store", self.store):
            self.assertEqual(walk.route_choices(), {})
            with self.assertRaises(RouteNavigationError):
                walk.run()
            walk.teleport_to.assert_not_called()
            route.meta_file.write_text(TWO_TYPES, encoding="utf-8")
            self.assertEqual(walk.route_choices(), {route.directory.name: "walk"})
            with patch("src.route.shiny_scheduler.ShinyRouteCombat") as combat:
                walk.run()
                combat.assert_not_called()
        walk.teleport_to.assert_called_once_with(route.area_id, route.waypoint_id)
        walk.replay_segment.assert_called_once_with(route, 0, self.segment)
        self.assertIsNone(walk.scheduler)
        self.assertIsNone(walk.running_route_key)

    def test_queue_runs_each_entry_once_and_only_repeats_after_the_last_entry(self):
        first = self.store.save_segment(self.route, 0, self.segment)
        second = self.store.create("南线", self.area, self.waypoint, self.start, type_id="walk")
        second.meta_file.write_text(TWO_TYPES, encoding="utf-8")
        second = self.store.save_segment(second, 0, self.segment)
        queue = [first, first, second]
        for repeat in (False, True):
            with self.subTest(repeat=repeat), patch("src.tasks.onetime.run_route_task.route_store", self.store), \
                    patch.object(ShinyScheduler, "_clear_site", return_value=False):
                task = RunRouteTask(Mock(), SimpleNamespace(tr=str))
                task.config = {"路线队列": [r.directory.name for r in queue], "循环运行": repeat}
                task.teleport_to = Mock()
                visits = []
                task.replay_segment = lambda route, *_: visits.append((route, task.scheduler))
                # Stop at the boundary after two passes, even for a scheduler that never takes frames.
                task.executor.check_enabled.side_effect = [None] * 6 + [TaskDisabledException()]
                if repeat:
                    with self.assertRaises(TaskDisabledException):
                        task.run()
                else:
                    task.run()
                self.assertEqual([r for r, _ in visits], queue * (2 if repeat else 1))
                self.assertEqual(len({scheduler for _, scheduler in visits}), len(visits))
                self.assertEqual(task.info["轮次"], "2" if repeat else "1")
                self.assertEqual(task.info["路线"], "3/3 · 南线")
                self.assertIsNone(task.scheduler)
                self.assertIsNone(task.running_route_key)

    def test_queue_rejects_empty_rows_and_stops_on_missing_route(self):
        task = RunRouteTask(Mock(), SimpleNamespace(tr=str))
        task.run_route = Mock()
        key = self.route.directory.name
        task.config = {"循环运行": True}
        with patch("src.tasks.onetime.run_route_task.route_store", self.store):
            for queue in ([], [key, ""], ["missing", key]):
                task.config["路线队列"] = queue
                with self.assertRaises(RouteNavigationError):
                    task.run()
                task.run_route.assert_not_called()

    def test_pause_and_stop_between_entries_prevent_loading_the_next_route(self):
        task = RunRouteTask(Mock(), SimpleNamespace(tr=str))
        key = self.route.directory.name
        task.config = {"路线队列": [key, "next"], "循环运行": True}
        task.run_route = Mock(side_effect=lambda _: setattr(task, "_paused", True))
        task.executor.sleep.side_effect = TaskDisabledException()
        with (
            patch("src.tasks.onetime.run_route_task.route_store", self.store),
            self.assertRaises(TaskDisabledException),
        ):
            task.run()
        task.run_route.assert_called_once()
        task.executor.sleep.assert_called_once()

    def test_existing_custom_actions_can_rejoin_but_cannot_repeat_a_completed_route(self):
        route = self.store.create("walk", self.area, self.waypoint, self.start, type_id="walk",
                                  options={"laps": 3})
        route = self.store.save_segment(route, 0, self.segment, options={"actions": ["visit", "return"]})
        route = self.store.save_segment(route, 1, self.segment[::-1])
        self.store.save_segment(route, 0, self.segment)
        route = self.store.load(route.directory.name)
        route.meta_file.write_text("""from src.route import DefaultScheduler, PointResult

class CustomScheduler(DefaultScheduler):
    def on_point(self, index, lap):
        self.task.events.append((lap, index, self.route.points[index].options.get("actions")))
        if lap == 2:
            return PointResult.STOP
        return PointResult.REJOIN

    def should_repeat(self, lap):
        return lap < self.route.options["laps"]

META = {"walk": {"name": "Walk", "scheduler": CustomScheduler}}
""", encoding="utf-8")
        task = RunRouteTask(Mock(), Mock())
        task.events = events = []
        task.teleport_to = Mock()
        task.replay_segment = Mock()
        task.rejoin_segment = Mock()
        task.info_set = Mock()
        task.loop = lambda **_: range(4)
        task.run_route(route)
        self.assertEqual(events, [(1, 0, ["visit", "return"]), (1, 1, None)])
        task.teleport_to.assert_called_once()
        task.rejoin_segment.assert_called_once_with(route, 1, self.segment[::-1])

    def test_v3_flight_recording_round_trips_exact_format_and_actual_start(self):
        first = (self.start[0] + 1, self.start[1])
        path = (RoutePose(first, False, jump=True), RoutePose(self.site, True, scene=b"abc", lift=-1))
        route = self.store.save_segment(self.route, 0, path, options={"visit": True})
        rows = (route.directory / "0001.jsonl").read_bytes().splitlines()
        self.assertEqual(list(map(json.loads, rows)), [
            {"start": list(first), "end": list(self.site), "options": {"visit": True}},
            [list(first), False, True, "", 0],
            [list(self.site), True, False, "YWJj", -1],
        ])
        loaded = self.store.load(route.directory.name)
        self.assertEqual(loaded.origin, first)
        self.assertEqual(loaded.segment(0), path)

    def test_v3_rejects_mixed_or_incomplete_segment_headers(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        file = route.directory / "0002.jsonl"
        for header in ({"site": self.start}, {"start": self.site, "end": self.start},
                       {"start": self.site, "end": self.start, "options": {}, "site": self.start}):
            with self.subTest(header=header):
                rows = [header, self.segment[1].dump(), self.segment[0].dump()]
                file.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "0002.jsonl"):
                    self.store.load(route.directory.name)

    def test_timed_lift_round_trips_alongside_untimed_v3_samples(self):
        timed = RoutePose(self.start, True, scene=b"abc", lift=-1, lift_seconds=0.215)
        old = RoutePose(self.site, True, scene=b"def", lift=1)
        saved = self.store.save_segment(self.route, 0, [timed, old])
        self.assertEqual(self.store.load(saved.directory.name).segment(0), (timed, old))
        self.assertEqual(len(old.dump()), 5)
        for duration in (-1, True, None, float("nan"), float("inf"), 999):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                RoutePose.load([*old.dump(), duration])
        with self.assertRaises(ValueError):
            RoutePose.load([*self.segment[0].dump(), 0.2])

    def test_v3_rejects_old_observations_before_movement(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        file = route.directory / "0001.jsonl"
        header, first, _ = file.read_text(encoding="utf-8").splitlines()
        task = RunRouteTask(Mock(), Mock())
        task.teleport_to = Mock()
        for tail in ([], [1]):
            with self.subTest(tail=tail):
                row = [self.site, True, False, 5, "YWJj", [480, 270], *tail]
                file.write_text("\n".join([header, first, json.dumps(row)]), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "five fields"):
                    task.run_route(route)
                task.teleport_to.assert_not_called()

    def test_gap_between_segments_can_be_repaired_before_playback(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        x, z = self.site
        start = (x + 20, z)
        rows = [{"start": start, "end": self.start, "options": {}},
                RoutePose(start, False).dump(), self.segment[0].dump()]
        (route.directory / "0002.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        route = self.store.load(route.directory.name)
        task = RunRouteTask(Mock(), Mock())
        task.teleport_to = Mock()
        with self.assertRaisesRegex(ValueError, "segment 2"):
            task.run_route(route)
        task.teleport_to.assert_not_called()
        repaired = self.store.save_segment(route, 1, self.segment[::-1])
        self.assertEqual(repaired.segment(1)[0].xz, repaired.start(1))

    def test_invalid_observation_cannot_replace_a_saved_segment(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        for pose in (RoutePose(self.site, True), RoutePose(self.site, False, lift=2),
                     RoutePose(self.site, False, jump=1)):
            with self.subTest(pose=pose):
                with self.assertRaises(ValueError):
                    self.store.save_segment(route, 0, (self.segment[0], pose))
                self.assertEqual(route.segment(0), self.segment)

    def test_task_menu_lists_only_recorded_routes_and_uses_route_combat(self):
        task = RunRouteTask(Mock(), Mock())
        with task.watching("shiny", self.route) as scheduler:
            self.assertIsInstance(scheduler.combat, ShinyRouteCombat)
        choices = task.config_type["路线队列"]["options_provider"]
        with patch("src.tasks.onetime.run_route_task.route_store", self.store):
            self.assertEqual(choices(), {})
            self.store.save_segment(self.route, 0, self.segment)
            self.assertEqual(choices(), {self.route.directory.name: self.route.name})

    def queue_form(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        self.enterContext(patch.object(og, "app", SimpleNamespace(tr=str)))
        self.enterContext(patch.object(Config, "config_folder", str(self.root)))
        self.enterContext(patch.object(route_storage, "ROUTE_PLANS_FILE", self.root / "configs" / "route_plans.json"))
        self.enterContext(patch("src.tasks.onetime.run_route_task.route_store", self.store))
        self.enterContext(patch.object(config_form, "config_editor", config_form.config_editor))
        self.enterContext(patch.object(cascade_dropdown_patch, "_PATCH_INSTALLED", False))
        cascade_dropdown_patch.install_cascade_dropdown_patch()
        task = RunRouteTask(Mock(), og.app)
        task.load_config()
        form = config_form.ConfigForm(task, task.config, task.default_config, task.config_description, task.config_type)
        self.addCleanup(form.close)
        form.resize(480, 100)
        form.show()
        app.processEvents()
        return app, task, form

    def test_queue_editor_adds_reorders_removes_refreshes_and_resets(self):
        app, task, form = self.queue_form()
        editor = form.config_widget_by_key["路线队列"]
        repeat = form.config_widget_by_key["循环运行"].switch_button
        self.assertFalse(repeat.isChecked())
        first = editor.rows.itemAt(0).widget()
        combo = first.combo
        self.assertIsInstance(combo, ComboBox)
        width = combo.width()
        self.assertEqual(combo.placeholderText(), "选择路线")
        self.assertEqual(combo.currentIndex(), -1)
        self.assertFalse(combo.model().item(0).isEnabled())
        changes = []
        editor.value_changed.connect(changes.append)

        self.store.save_segment(self.route, 0, self.segment)
        long_name = "很长的路线名称" * 30
        other = self.store.create(long_name, self.area, self.waypoint, self.start, type_id="shiny")
        self.store.save_segment(other, 0, self.segment)
        combo.showPopup()
        self.assertTrue(combo.view().isVisible())
        self.assertEqual(combo.count(), 2)
        self.assertEqual(combo.currentIndex(), -1)
        self.assertEqual(changes, [])
        combo.setCurrentIndex(combo.findData(other.directory.name))
        combo.hidePopup()
        app.processEvents()
        self.assertEqual(combo.currentText(), long_name)
        self.assertEqual(combo.toolTip(), long_name)
        self.assertEqual(combo.width(), width)
        self.assertEqual(form.width(), 480)
        a, b = self.route.directory.name, other.directory.name
        self.assertEqual(task.config["路线队列"], [b])
        self.assertEqual(changes, [[b]])
        editor.add_button.click()
        app.processEvents()
        self.assertEqual(editor.rows.count(), 2)
        second = editor.rows.itemAt(1).widget()
        self.assertTrue(second.isVisible())
        self.assertEqual(second.combo.currentIndex(), -1)
        second.combo.setCurrentIndex(second.combo.findData(a))
        self.assertEqual(task.config["路线队列"], [b, a])
        second.up.click()
        self.assertEqual(task.config["路线队列"], [a, b])
        first.down.click()
        self.assertEqual(task.config["路线队列"], [b, a])
        second.combo.setCurrentIndex(second.combo.findData(b))
        self.assertEqual(task.config["路线队列"], [b, b])
        first.remove.click()
        self.assertEqual(task.config["路线队列"], [b])
        repeat.setChecked(True)
        self.assertTrue(task.config["循环运行"])

        form.hide()
        task.config["路线队列"] = [a, "missing"]
        form.show()
        app.processEvents()
        self.assertEqual(combo.currentText(), self.route.name)
        self.assertIn("missing", editor.rows.itemAt(1).widget().combo.currentText())
        self.assertEqual(task.config["路线队列"], [a, "missing"])
        changes.clear()
        form.reset_clicked()
        self.assertEqual(editor.rows.count(), 1)
        self.assertEqual(combo.currentIndex(), -1)
        self.assertEqual(task.config["路线队列"], [])
        self.assertFalse(repeat.isChecked())
        self.assertEqual(changes, [])

    def test_named_plans_restore_queue_and_repeat_after_reopening_task(self):
        self.store.save_segment(self.route, 0, self.segment)
        other = self.store.create(self.route.name, self.area, self.waypoint, self.start, type_id="shiny")
        self.store.save_segment(other, 0, self.segment)
        a, b = self.route.directory.name, other.directory.name
        app, task, form = self.queue_form()
        editor = form.config_widget_by_key["路线队列"]

        def choose(form, button, name):
            def select():
                dialog = next(d for d in form.findChildren(Dialog) if d.isVisible())
                choice = dialog.findChild(ComboBox)
                choice.setCurrentText(name)
                if choice.currentText() == name and dialog.ok_button.isEnabled():
                    dialog.ok_button.click()
                else:
                    dialog.reject()

            QTimer.singleShot(0, select)
            button.click()
            app.processEvents()

        task.config["路线队列"] = [a, b, a]
        task.config["循环运行"] = True
        form.update_config()
        choose(form, editor.save_button, "  循环  ")
        task.config["路线队列"] = [a]
        task.config["循环运行"] = False
        form.update_config()
        choose(form, editor.save_button, "单次")
        self.assertCountEqual(route_storage.route_plan_names(), ["循环", "单次"])
        form.reset_clicked()
        form.close()
        other.directory.rename(self.root / "removed")

        _, task, form = self.queue_form()
        editor = form.config_widget_by_key["路线队列"]
        repeat = form.config_widget_by_key["循环运行"].switch_button
        choose(form, editor.load_button, "循环")
        self.assertTrue(repeat.isChecked())
        self.assertEqual(task.config["路线队列"], [a, b, a])
        self.assertEqual(editor.rows.count(), 3)
        self.assertEqual(editor.rows.itemAt(1).widget().combo.currentText(), f"不可用 · {b}")
        reopened = RunRouteTask(Mock(), og.app)
        reopened.load_config()
        self.assertEqual(reopened.config["路线队列"], [a, b, a])
        self.assertTrue(reopened.config["循环运行"])
        choose(form, editor.load_button, "单次")
        self.assertFalse(repeat.isChecked())
        self.assertEqual(task.config["路线队列"], [a])
        self.assertEqual(editor.rows.count(), 1)

    def test_plan_overwrite_requires_confirmation_and_failed_write_preserves_plans(self):
        _, task, form = self.queue_form()
        editor = form.config_widget_by_key["路线队列"]
        editor.load_button.click()
        self.assertEqual(editor.message.text(), "尚未保存路线方案。")
        editor.save_button.click()
        self.assertIn("第 1 项", editor.message.text())
        self.assertFalse(route_storage.ROUTE_PLANS_FILE.exists())
        route_storage.save_route_plan("常用", ["old"], True)
        task.config["路线队列"] = [self.route.directory.name]
        with patch.object(editor, "_plan_name", return_value="常用"), patch.object(Dialog, "exec", return_value=False):
            editor.save_button.click()
        self.assertEqual(route_storage.load_route_plan("常用"), (["old"], True))
        with patch.object(editor, "_plan_name", return_value="常用"), patch.object(Dialog, "exec", return_value=True):
            editor.save_button.click()
        self.assertEqual(route_storage.load_route_plan("常用"), ([self.route.directory.name], False))
        path = route_storage.ROUTE_PLANS_FILE
        original = path.read_bytes()
        with patch("src.workshop.store.os.replace", side_effect=OSError), self.assertRaises(OSError):
            route_storage.save_route_plan("其他", ["other"], False)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_invalid_plan_leaves_current_settings_and_file_intact(self):
        _, task, form = self.queue_form()
        editor = form.config_widget_by_key["路线队列"]
        task.config["路线队列"] = [self.route.directory.name]
        task.config["循环运行"] = True
        form.update_config()
        before = dict(task.config)
        path = route_storage.ROUTE_PLANS_FILE
        path.parent.mkdir()
        with patch.object(editor, "_plan_name", return_value="bad"):
            for data in ('{"bad":{"queue":["../outside"],"repeat":false}}',
                         '{"bad":{"queue":["valid"],"repeat":"false"}}', '{'):
                path.write_text(data, encoding="utf-8")
                editor.load_button.click()
                self.assertIn("格式有误", editor.message.text())
                self.assertEqual(task.config, before)
            editor.save_button.click()
            self.assertEqual(path.read_text(encoding="utf-8"), "{")

    def test_failed_rerecord_keeps_previous_and_following_segments(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        second = self.site[0], self.site[1]+22
        next_segment = (RoutePose(self.site, False), RoutePose(second, False))
        route = self.store.save_segment(route, 1, next_segment)
        for target in (second, (900, 800)):
            with self.assertRaises(ValueError):
                self.store.save_segment(route, 0, (self.segment[0], RoutePose(target, False)))
        self.assertEqual(route.segment(0), self.segment)
        midway = RoutePose((self.start[0]+10, self.start[1]+2), False)
        moved = (self.site[0]+2, self.site[1]-1)
        updated = (self.segment[0], midway, RoutePose(moved, False))
        new = self.store.save_segment(route, 0, updated)
        self.assertEqual(new.start(1), moved)
        self.assertEqual(self.store.load(new.directory.name).segment(0), updated)
        self.assertEqual(new.segment(1), next_segment)
        with self.assertRaises(OSError), patch("src.workshop.store.os.replace", side_effect=OSError):
            self.store.save_segment(new, 0, self.segment)
        self.assertEqual(new.segment(0), updated)

    def recording(self, positions):
        control = RecordingControl()
        task = Mock(tr=str)
        task.watching.return_value = nullcontext()
        task._record_motion = BaseRouteTask._record_motion.__get__(task)
        task._manual_frame = BaseRouteTask._manual_frame.__get__(task)
        task._riding.return_value = False
        task.active_time.return_value = 1
        task._recording_frame.return_value = "moving"
        frames = self.enterContext(patch("src.route.navigation.capture_manual_frame"))
        frames.side_effect = ["start", "save"]
        locator = self.enterContext(patch("src.route.navigation.MinimapLocator"))
        locator.return_value.locate.side_effect = positions
        self.enterContext(patch("src.route.navigation.win32api.GetAsyncKeyState", return_value=0))

        def loop(**kwargs):
            yield None
            yield None
            control.save.set()
            yield None

        task.loop = loop
        return task, control, frames

    def test_direct_recording_uses_fresh_start_and_save_fixes_even_for_a_small_final_step(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        start = tuple(round(v, 2) for v in self.site)
        end = round(start[0]+32.21, 2), start[1]
        task, control, frames = self.recording([start, (end[0]-0.12, end[1]), end])
        report = Mock()
        saved = BaseRouteTask.edit_segment(task, route, 1, control, report, self.store)
        self.assertEqual(report.call_args.args[0], "recording")
        self.assertEqual(frames.call_count, 2)
        self.assertEqual([c.args[0] for c in task._riding.call_args_list], ["start", "moving", "save"])
        self.assertEqual(saved.start(2), end)
        self.assertEqual(saved.segment(1), (RoutePose(start, False), RoutePose(end, False)))
        task.click.assert_not_called()
        task.send_key.assert_not_called()
        task.get_player_position.assert_not_called()
        task._route_turn.assert_not_called()

    def test_save_during_dismount_uses_the_landing_fix_and_keeps_flight_scenery(self):
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg"))
        x, z = self.site
        end = round(x+1.5, 2), round(z, 2)
        task, control, frames = self.recording([self.start, self.site, (x+1, z), end, end])
        frames.side_effect = [frame, frame]
        task._recording_frame.return_value = frame
        task._riding.side_effect = [False, True, False, False, False]

        def loop(**kwargs):
            for i in range(5):
                task.active_time.return_value = i * 0.5
                if i == 2:
                    control.save.set()
                yield None

        task.loop = loop
        saved = BaseRouteTask.edit_segment(task, self.route, 0, control, Mock(), self.store)
        path = saved.segment(0)
        self.assertEqual(saved.points, (RoutePoint(end),))
        self.assertTrue(path[1].flying)
        self.assertEqual(path[1].scene, encode_scene(scene_image(frame)))
        self.assertEqual(path[-1], RoutePose(end, False))

    def test_wrong_recording_origin_rejected_before_movement(self):
        task, control, _ = self.recording([self.site])
        report = Mock()
        with self.assertRaises(RouteNavigationError):
            BaseRouteTask.edit_segment(task, self.route, 0, control, report, self.store)
        report.assert_not_called()
        task._recording_frame.assert_not_called()
        self.assertFalse((self.route.directory / "0001.jsonl").exists())

    def test_failed_save_capture_cannot_publish_the_last_background_fix(self):
        route = self.store.save_segment(self.route, 0, self.segment)
        task, control, frames = self.recording([self.start, self.site])
        frames.side_effect = ["start", ManualCaptureError("focus lost")]
        with self.assertRaises(ManualCaptureError):
            BaseRouteTask.edit_segment(task, route, 0, control, Mock(), self.store)
        self.assertEqual(route.segment(0), self.segment)

    def test_saving_in_place_keeps_recording_until_the_player_moves(self):
        end = tuple(round(v, 2) for v in self.site)
        task, control, frames = self.recording([self.start, self.start, self.start, end])
        frames.side_effect = ["start", "save", "save again"]

        def loop(**kwargs):
            yield None
            yield None
            control.save.set()
            yield None
            self.assertFalse(control.save.is_set())
            control.save.set()
            yield None

        task.loop = loop
        saved = BaseRouteTask.edit_segment(task, self.route, 0, control, Mock(), self.store)
        self.assertEqual(saved.points, (RoutePoint(end),))

    def test_manager_lists_transferred_segments_and_recording_controls(self):
        self.store.save_segment(self.route, 0, self.segment)
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        tab.show()
        app.processEvents()
        self.assertEqual(tab.name, "路线管理")
        self.assertEqual(tab.segments.accessibleName(), "途径点")
        self.assertEqual(tab.segments.count(), 1)
        self.assertIn("途径点 1", tab.segments.item(0).text())
        self.assertEqual(tab.run_button.text(), "运行路线")
        self.assertLess(tab.run_button.y(), tab.delete.y())
        self.assertTrue(tab.preview.isEnabled())
        self.assertTrue(tab.delete.isEnabled())
        task = Mock()
        with patch.object(tab, "_launch", side_effect=lambda action, _: action(task, RecordingControl())):
            tab.preview.click()
        self.assertEqual(task.preview_segment.call_args.args, (tab.route, 0))
        self.assertIsInstance(task.preview_segment.call_args.kwargs["control"], RecordingControl)
        tab.control = RecordingControl()
        with patch.object(tab, "_launch", side_effect=lambda action, _: action(task, tab.control)):
            tab.append.click()
        self.assertEqual(task.edit_segment.call_args.args[:3], (tab.route, 1, tab.control))
        tab._progress("recording", "")
        self.assertFalse(tab.preview.isEnabled())
        self.assertFalse(tab.run_button.isEnabled())
        tab.save.click()
        self.assertTrue(tab.control.save.is_set())
        tab.close()

    def test_manager_starts_selected_type_as_normal_task_and_can_stop_pending_run(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        walk = tab.route_task
        route = self.store.create("walk", self.area, self.waypoint, self.start, type_id="walk")
        route.meta_file.write_text(TWO_TYPES, encoding="utf-8")
        tab._refresh(route.directory.name)
        self.assertFalse(tab.run_button.isEnabled())
        self.store.save_segment(route, 0, self.segment)
        tab.show()
        app.processEvents()
        with (patch("src.gui.route_tab.start_task") as start, patch("src.gui.route_tab.stop_task") as stop,
              patch("src.gui.route_tab.start_pending", return_value=False) as pending):
            walk.config = {"路线队列": ["saved"], "循环运行": True}
            start.side_effect = lambda *_: setattr(pending, "return_value", True)
            tab.executor.current_task = object()  # An unrelated trigger check yields to the scheduler.
            tab.run_button.click()
            start.assert_called_once_with(walk, tab)
            self.assertEqual(walk.single_route_key, route.directory.name)
            self.assertEqual(walk.config, {"路线队列": ["saved"], "循环运行": True})
            self.assertEqual(tab.executor.onetime_tasks, [walk])
            tab._buttons()
            self.assertFalse(tab.delete.isEnabled())
            self.assertEqual(tab.run_button.text(), "停止路线")
            tab.run_button.click()
            stop.assert_called_once_with(walk)
            tab.hide()
            pending.return_value = False
            communicate.task.emit(walk)
            self.assertIsNone(walk.single_route_key)

    def test_editor_runs_once_without_changing_the_next_task_queue(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        task = tab.route_task
        route = self.store.save_segment(self.route, 0, self.segment)
        tab._refresh(route.directory.name)
        task.config = {"路线队列": ["saved"], "循环运行": True}
        task.loop = lambda **_: range(2)
        task.run_route = Mock()
        with (patch("src.gui.route_tab.start_task", side_effect=lambda *_: task.run()),
              patch("src.tasks.onetime.run_route_task.route_store", self.store)):
            tab.run_button.click()
        task.run_route.assert_called_once_with(route)
        self.assertIsNone(task.single_route_key)
        self.assertEqual(task.config, {"路线队列": ["saved"], "循环运行": True})

    def test_stop_tracks_running_route_when_next_task_selection_changes(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        task = tab.executor.onetime_tasks[0]
        route = self.store.save_segment(self.route, 0, self.segment)
        other = self.store.create("南线", self.area, self.waypoint, self.start, type_id="shiny")
        self.store.save_segment(other, 0, self.segment)
        tab._refresh(route.directory.name)
        tab.executor.current_task = task
        task.config["路线队列"] = [route.directory.name]

        def during_run(*_):
            task.config["路线队列"] = [other.directory.name]
            tab.routes.setCurrentIndex(tab.routes.findData(other.directory.name))
            self.assertFalse(tab.run_button.isEnabled())
            tab.routes.setCurrentIndex(tab.routes.findData(route.directory.name))
            self.assertEqual(tab.run_button.text(), "停止路线")
            with patch("src.gui.route_tab.stop_task") as stop:
                tab.run_button.click()
                stop.assert_called_once_with(task)
            raise TaskDisabledException()

        task.teleport_to = during_run
        task.loop = lambda **_: range(1)
        with self.assertRaises(TaskDisabledException):
            task.run_route(route)
        self.assertIsNone(task.running_route_key)

    def test_unknown_type_remains_visible_without_running_shiny_actions(self):
        _app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        route = self.store.create("future", self.area, self.waypoint, self.start, type_id="future")
        self.store.save_segment(route, 0, self.segment)
        tab._refresh(route.directory.name)
        self.assertIn("future", tab.origin.text())
        self.assertFalse(tab.run_button.isEnabled())
        self.assertFalse(tab.preview.isEnabled())
        self.assertFalse(tab.append.isEnabled())
        self.assertTrue(tab.delete.isEnabled())

    def test_new_route_dialog_selects_type_and_finds_actual_node(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = self.manager()
        tab.show()
        app.processEvents()
        dialog = _NewRouteDialog(tab)
        self.assertEqual(dialog.route_type.count(), 1)
        self.assertEqual(dialog.route_type.currentText(), "刷闪")
        dialog.setParent(None)
        dialog.deleteLater()
        task = tab.route_task
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[35:211, 56:233] = cv2.imread(str(FIXTURES / "map/nightfall_spawn_minimap.png"))
        task._manual_frame = Mock(side_effect=[frame, frame.copy()])
        task.get_player_position = Mock()
        def submit(work, **_):
            job = SimpleNamespace(future=Future())
            job.future.set_result(work())
            return job
        tab.executor.submit = submit
        states = []

        def fill_dialog():
            dialog = tab.findChild(_NewRouteDialog)
            dialog.name_edit.setText("  ")
            states.append(dialog.ok_button.isEnabled())
            dialog.name_edit.setText(" 南线 ")
            dialog.ok_button.click()

        QTimer.singleShot(0, fill_dialog)
        tab.new.click()
        app.processEvents()
        self.assertEqual(states, [False])
        self.assertEqual(task._manual_frame.call_count, 2)
        task.get_player_position.assert_not_called()
        self.assertEqual((tab.route.name, tab.route.waypoint_id), ("南线", 1001005))
        self.assertEqual(tab.route.type_id, "shiny")
        self.assertEqual(route_labels(tab.route), {"shiny": "刷闪"})
        self.assertEqual(tab.phase, "idle")
        tab.close()

    def test_delete_requires_confirmation_and_only_recycles_selected_route(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        other = self.store.create("南线", self.area, self.waypoint, self.start, type_id="shiny")
        tab = self.manager()
        tab.show()
        app.processEvents()
        key = self.route.directory.name
        tab.routes.setCurrentIndex(tab.routes.findData(key))
        task = tab.executor.onetime_tasks[0]
        task.config = {"路线队列": [key, other.directory.name, key]}

        def press(confirm):
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            (dialog.ok_button if confirm else dialog.cancel_button).click()

        def recycle(path):
            Path(path).rename(self.root / "recycled")
            return True

        with patch("src.route.store.QFile", side_effect=lambda p: SimpleNamespace(
                moveToTrash=lambda: recycle(p))) as move:
            QTimer.singleShot(0, lambda: press(False))
            tab.delete.click()
            move.assert_not_called()
            self.assertEqual(task.config["路线队列"], [key, other.directory.name, key])
            QTimer.singleShot(0, lambda: press(True))
            tab.delete.click()
            move.assert_called_once_with(str(self.route.directory.resolve()))
        self.assertEqual(self.store.folders(), [other.directory.name])
        self.assertEqual(tab.route.name, "南线")
        self.assertEqual(task.config["路线队列"], [other.directory.name])
        tab.close()

    def test_delete_rejects_paths_outside_route_library(self):
        with patch("src.route.store.QFile.moveToTrash") as move:
            for key in ("..", "../source", str(self.root)):
                with self.assertRaises(ValueError):
                    self.store.delete(key)
            move.assert_not_called()

    def test_unreadable_minimap_falls_back_to_actual_map_position(self):
        task = RunRouteTask(Mock(), Mock())
        task._manual_frame = Mock()
        task.get_player_position = Mock()
        task._manual_frame.return_value = np.zeros((540, 960, 3), np.uint8)
        task.get_player_position.return_value = SimpleNamespace(area_id=self.area.id, x=self.start[0], z=self.start[1])
        route = task.create_route("南线", "shiny", self.store)
        self.assertEqual(route.waypoint_id, self.waypoint.id)
        task.get_player_position.assert_called_once()

    def test_single_minimap_fix_cannot_create_route_away_from_a_teleport(self):
        task = RunRouteTask(Mock(), Mock())
        task._manual_frame = Mock()
        task.get_player_position = Mock()
        scene = np.zeros((1080, 1920, 3), np.uint8)
        scene[35:211, 56:233] = cv2.imread(str(FIXTURES / "map/nightfall_spawn_minimap.png"))
        task._manual_frame.side_effect = [scene, np.zeros_like(scene)]
        task.get_player_position.return_value = SimpleNamespace(area_id=self.area.id, x=1200, z=900)
        store = Mock()
        with self.assertRaises(RouteNavigationError):
            task.create_route("南线", "shiny", store)
        store.create.assert_not_called()

    def test_foreground_debug_job_restores_overlay_after_failure(self):
        task = RunRouteTask(Mock(), Mock())
        task.executor.method = Mock(spec=ForegroundBitBltCaptureMethod)
        overlay = Mock()
        app = SimpleNamespace(overlay_window=overlay, ok_config={"use_overlay": True})
        with (patch("src.route.task.og", SimpleNamespace(app=app)),
              self.assertRaises(TaskDisabledException), task.watching("shiny")):
            overlay.set_boxes_enabled.assert_called_once_with(False)
            raise TaskDisabledException()
        self.assertTrue(app.ok_config["use_overlay"])
        self.assertEqual([c.args for c in overlay.set_boxes_enabled.call_args_list], [(False,), (True,)])


class TestMovementObservations(unittest.TestCase):
    def test_minimap_keeps_camera_and_body_separate_after_turning_in_place(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[55:192, 77:214] = cv2.imread(str(FIXTURES / "map/turned_camera_minimap.png"))
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            scaled = cv2.resize(frame, size)
            self.assertAlmostEqual(minimap_heading(scaled, camera=True), 85, delta=3)
            self.assertAlmostEqual(minimap_heading(scaled), 46, delta=5)
        self.assertIsNone(minimap_heading(np.zeros_like(frame), camera=True))

    def test_takeoff_aligns_camera_even_if_body_already_faces_departure(self):
        task, keys = Mock(), Mock()
        task._face_departure = BaseRouteTask._face_departure.__get__(task)
        task.loop.side_effect = [range(4), [4]]
        locator = Mock()
        locator.locate.return_value = (0, 0)
        locator.area.projection.rotation_deg = 0
        poses = [RoutePose((0, 0), True), RoutePose((5, 0), True)]

        def heading(frame, *, camera=False):
            return (0, 36, 72, 90)[frame] if camera else 90

        with patch("src.route.navigation.minimap_heading", side_effect=heading):
            BaseRouteTask._face_takeoff(task, locator, poses, keys)
        self.assertGreater(task._route_turn.call_count, 0)
        self.assertTrue(all(dx > 0 and dy == 0 for (dx, dy), _ in task._route_turn.call_args_list))
        self.assertNotIn(call("w"), keys.set.call_args_list)

    def test_heading_reads_rotated_player_chevrons_at_different_resolutions(self):
        for fixture, expected in (("forest_node", 232), ("nightfall_spawn", 0)):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            frame[35:211, 56:233] = cv2.imread(str(FIXTURES / f"map/{fixture}_minimap.png"))
            for size in ((1920, 1080), (2560, 1440), (1280, 720)):
                heading = minimap_heading(cv2.resize(frame, size))
                self.assertIsNotNone(heading)
                self.assertLess(abs((heading - expected + 180) % 360 - 180), 14)
        self.assertIsNone(minimap_heading(np.zeros_like(frame)))

    def test_lookahead_keeps_order_at_hairpin(self):
        poses = [RoutePose(p, False) for p in ((0, 0), (0, 8), (2, 8), (2, 0))]
        line = RecordedLine(poses)
        # Despite being on top of the return branch, there are two bends still ahead.
        np.testing.assert_allclose(line.steer((2, 4), 6), (0, 8))
        self.assertEqual(line.edge, 0)
        np.testing.assert_allclose(line.steer((0, 8), 6), (2, 8))
        np.testing.assert_allclose(line.steer((2, 8), 4), (2, 4))

    def test_dismount_inertia_can_pass_nearby_samples_but_not_the_next_turn(self):
        poses = [RoutePose(p, False) for p in ((0, 0), (1, 0), (3, 0), (10, 0), (10, 3))]
        line = RecordedLine(poses)
        line.join_after_mount_change((6.8, 0.3))
        self.assertEqual(line.edge, 2)
        np.testing.assert_allclose(line.steer((6.8, 0.3), 5), (10, 0))
        line = RecordedLine(poses)
        line.join_after_mount_change((10, 2.6))
        self.assertEqual(line.edge, 0)

    def test_airborne_bend_rejoins_the_next_edge_instead_of_circling_a_missed_fix(self):
        points = [(-608.46, -49.65), (-606.89, -51.20), (-603.23, -52.78), (-600.58, -52.37)]
        line = RecordedLine([RoutePose(p, True) for p in points])
        target = line.steer((-604.1, -49.2), 6)
        self.assertEqual(line.edge, 1)
        np.testing.assert_allclose(target, points[-1])
        # A slightly wider take-off crosses two fixes before returning to the corridor.
        points = [(-610.52, -48.32), *points, (-598.36, -51.81)]
        line = RecordedLine([RoutePose(p, True) for p in points])
        target = line.steer((-602.3, -50.7), 7)
        self.assertGreaterEqual(line.edge, 3)
        np.testing.assert_allclose(target, points[-1])
        hairpin = RecordedLine([RoutePose(p, True) for p in ((0, 0), (0, 5), (5, 5), (0, 0))])
        hairpin.steer((4, 5), 6)
        self.assertEqual(hairpin.edge, 0)

    def test_dense_samples_keep_forward_held_across_every_waypoint(self):
        poses = [RoutePose((0, z), False) for z in range(0, 21, 2)]
        device = Mock()
        task = Mock()
        frames = [(0, z) for z in np.arange(0, 21, 0.8)]
        clock = iter(np.arange(0, 8, 0.09))
        task.active_time.side_effect = lambda: next(clock)
        task.loop.return_value = iter(frames)
        locator = Mock(position=(0, 0))
        locator.locate.side_effect = lambda f, **_: f
        locator.area.projection.rotation_deg = 0
        with RouteKeys(device, lambda: True) as keys, patch(
            "src.route.navigation.minimap_heading", return_value=0,
        ):
            BaseRouteTask._follow_line(task, locator, poses, keys)
            self.assertEqual(keys.held, {"w"})
        device.send_key_down.assert_called_once_with("w", activate=False)
        device.send_key_up.assert_called_once_with("w")

    def test_flight_clears_a_stall_and_dismounts_on_the_recorded_course(self):
        task, flight, keys = Mock(), Mock(), Mock()
        poses = [RoutePose((0, z), True) for z in range(0, 31, 2)]
        task.loop.return_value = [(0, z) for z in [*range(6), *([5] * 30), *range(6, 31)]]
        task.active_time.side_effect = iter(np.arange(0, 10, 0.1))
        flight.in_motion.side_effect = lambda frame, *_: (int(frame[1] == 5), 0)
        locator = Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        with patch("src.route.navigation.minimap_heading", return_value=0):
            self.assertTrue(BaseRouteTask._follow_line(task, locator, poses, keys, flight,
                                                        dismount_at=(0, 31)))
        commands = keys.set.call_args_list
        stalled = commands[5:36]
        self.assertEqual(stalled[0], call("w", "space"))
        released = stalled.index(call("w"))
        self.assertIn(call("w", "space"), stalled[released+1:])  # one clearance probe
        self.assertEqual(stalled[-8:], [call("w")] * 8)

    def test_blocked_climb_and_level_rejoin_back_away_and_rise_once_before_resuming(self):
        for lift in (0, 1):
            with self.subTest(lift=lift):
                task, flight, keys = Mock(), Mock(), Mock()
                poses = [RoutePose((0, z), True, lift=lift) for z in (0, 6, 30)]
                task.loop.return_value = [(0, z) for z in [0, 3, *([5] * 68), *range(6, 31)]]
                task.active_time.side_effect = iter(np.arange(0, 20, 0.1))
                flight.in_motion.return_value = lift, 0
                locator = Mock(position=(0, 0))
                locator.area.projection.rotation_deg = 0
                locator.locate.side_effect = lambda frame, **_: frame
                with patch("src.route.navigation.minimap_heading", return_value=0):
                    BaseRouteTask._follow_line(task, locator, poses, keys, flight)
                groups = [key for key, _ in groupby(keys.set.call_args_list)]
                start = groups.index(call("s", "space"))
                self.assertEqual(groups[start + 1], call("space"))
                self.assertEqual(groups.count(call("s", "space")), 1)
                forward = call("w", "space") if lift else call("w")
                self.assertIn(forward, groups[start + 2:])

    def test_moving_dismount_accepts_a_stop_at_the_measured_release(self):
        poses = [RoutePose((0, z), True) for z in (0, 10)]
        for release, stopped, expected in [((0, 13), (0, 13), True), ((4, 10), (0, 10), False)]:
            task, keys, flight = Mock(), Mock(), Mock()
            locator = Mock(position=stopped)
            locator.area.projection.rotation_deg = 0
            locator.locate.return_value = stopped
            task.loop.return_value = range(20)
            task.active_time.side_effect = iter(np.arange(0, 5, 0.1))
            flight.in_motion.return_value = 0, 0
            with patch("src.route.navigation.minimap_heading", return_value=0):
                result = BaseRouteTask._follow_line(task, locator, poses, keys, flight,
                                                     dismount_at=release)
            self.assertIs(result, expected)

    def test_hover_and_landing_use_only_landmarks(self):
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg"))
        pose = RoutePose((4, 5), True, scene=encode_scene(scene_image(frame)))
        task, keys = Mock(), Mock()
        task.loop.return_value = [frame] * 5
        locator = Mock()
        locator.locate.return_value = pose.xz
        flight = FlightControl()
        BaseRouteTask._settle_flight(task, locator, pose, keys, flight)
        task.active_time.side_effect = [0., 0.1, 0.35, 0.7]
        BaseRouteTask._landed(task, locator)

    def test_short_hover_correction_waits_for_drift_to_stop(self):
        task, locator, keys = Mock(), Mock(), Mock()
        pose = RoutePose((0, 8), True, scene=b"reference")
        locator.locate.side_effect = [(0, 4), pose.xz, pose.xz]
        task._resting_position.side_effect = [(0, 4), pose.xz]
        task.loop.return_value = range(3)
        flight = Mock()
        flight.scenery.return_value.rotation_and_parallax.return_value = np.zeros(2), 0
        BaseRouteTask._settle_flight(task, locator, pose, keys, flight)
        task._pulse.assert_called_once_with(("w",), 0.2)
        self.assertEqual(task._resting_position.call_count, 2)
        task._follow_line.assert_not_called()

    def test_unmeasurable_hover_releases_the_probe_and_keeps_its_reference(self):
        pose = RoutePose((0, 8), True, scene=b"reference", lift=1)
        task, keys, locator, flight = Mock(), Mock(), Mock(), Mock()
        locator.locate.return_value = pose.xz
        task.loop.return_value = range(12)
        task.active_time.side_effect = iter(i/10 for i in range(12))
        match = flight.scenery.return_value
        match.rotation_and_parallax.return_value = np.zeros(2), 10
        match.vertical_steps.return_value = None
        with self.assertRaises(RouteNavigationError):
            BaseRouteTask._settle_flight(task, locator, pose, keys, flight)
        self.assertIn(call("space"), keys.set.call_args_list)
        self.assertEqual(keys.set.call_args_list[-6:], [call()] * 6)

    def test_short_airborne_correction_moves_backwards_with_the_camera_still(self):
        task, keys, flight = Mock(), Mock(), Mock()
        poses = [RoutePose((0, z), True) for z in (8, 0)]
        locator = Mock(position=poses[0].xz)
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, z) for z in range(8, -1, -1)]
        task.active_time.side_effect = iter(np.arange(0, 5, 0.1))
        flight.in_motion.return_value = 0, 0
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight)
        commands = keys.set.call_args_list
        first_release = commands.index(call())
        self.assertGreater(first_release, 0)
        self.assertEqual(commands[:first_release], [call("s")] * first_release)
        task._route_turn.assert_not_called()

    def test_airborne_arrival_releases_the_brake_between_probes_while_still_gliding(self):
        task, keys, flight = Mock(), Mock(), Mock()
        poses = [RoutePose((0, 0), True), RoutePose((0, 30), True)]
        locator = Mock(position=poses[0].xz)
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, z) for z in (*range(31), *([30] * 15))]
        task.active_time.side_effect = iter(np.arange(0, 8, 0.1))
        flight.in_motion.return_value = 0, 0
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight, stop_at_end=True)
        self.assertIn(call("w"), keys.set.call_args_list)
        self.assertIn(call(), keys.set.call_args_list)
        pulses = [len(list(group)) for command, group in groupby(keys.set.call_args_list) if command == call("s")]
        self.assertTrue(pulses)
        self.assertLessEqual(max(pulses), 2)

    def test_flight_recovers_an_overshot_corner_without_turning_or_lifting(self):
        task, keys, flight = Mock(), Mock(), Mock()
        poses = [RoutePose(p, True, lift=1) for p in ((0, 0), (0, 10), (10, 10))]
        locator = Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        # A delayed fix puts the mount past a right-angle bend. It must first go back.
        task.loop.return_value = [(0, 0), (0, 3), (0, 6), (0, 15), (0, 16), (0, 15),
                                  (0, 10), (3, 10), (6, 10), (9, 10)]
        task.active_time.side_effect = iter(np.arange(0, 5, 0.16))
        flight.in_motion.return_value = 1, 0
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight)
        self.assertIn(call("s"), keys.set.call_args_list)
        self.assertNotIn(call("s", "space"), keys.set.call_args_list)
        task._face_departure.assert_called_once()

    def test_takeoff_and_slow_forward_climb_do_not_request_a_stationary_hover(self):
        # These fixes from a moving take-off contain two sub-metre runs and a camera tilt.
        xz = [(-612.15, -49.07), (-611.33, -48.75), (-610.06, -48.05), (-608.06, -47.19),
              (-606.19, -46.31), (-606.13, -45.51), (-605.95, -44.90), (-604.88, -44.33)]
        poses = [RoutePose(p, True, lift=int(i >= 2)) for i, p in enumerate(xz)]
        self.assertEqual(list(_flight_hovers(poses)), [])

    def test_stationary_hover_requires_vertical_motion_and_accepts_old_recordings(self):
        poses = [RoutePose((x, 1), True, lift=1) for x in (0, 1.0, 1.8, 2.0, 2.12, 2.14, 3.0)]
        self.assertEqual(list(_flight_hovers(poses)), [(2, 5)])
        # An old route can still show a vertical displacement without a lift key.
        a = RoutePose((1, 2), True, scene=b"first")
        b = RoutePose((1.05, 2), True, scene=b"last")
        with patch("src.route.navigation.Scenery.decode") as decode:
            match = decode.return_value.match.return_value
            match.rotation_and_parallax.side_effect = [((10, 25), 0.4), ((1, 2), 3.1)]
            self.assertEqual(list(_flight_hovers([a, b])), [])
            self.assertEqual(list(_flight_hovers([a, b])), [(0, 1)])

    def test_recording_keeps_lift_duration_and_release_without_landmarks(self):
        recorder = RouteRecorder()
        blank = np.zeros((270, 480), np.uint8)
        for now, lift in [(1., 1), (1.11, 1), (1.39, 0), (3., -1), (3.23, 0)]:
            recorder.observe((1, 2), True, False, blank, lift=lift, now=now)
        path = recorder.finish()
        self.assertEqual([(p.lift, p.lift_seconds) for p in path],
                         [(1, 0.11), (1, 0.28), (0, None), (-1, 0.23), (0, None)])
        self.assertEqual(list(_flight_hovers(path)), [(0, 4)])

    def test_hover_replays_each_direction_once_without_waiting_for_intermediate_photos(self):
        task, locator, keys, flight = Mock(), Mock(), Mock(), Mock()
        locator.locate.return_value = (0, 0)
        task.loop.side_effect = lambda **kwargs: [object()]
        path = [RoutePose((0, 0), True, lift=lift, lift_seconds=dt)
                for lift, dt in [(1, 0.25), (1, 0.5), (0, None), (-1, 0.125), (0, None)]]
        with patch("src.route.navigation.scene_image"), patch("src.route.navigation.Scenery"):
            BaseRouteTask._replay_hover(task, locator, path, keys, flight)
        self.assertEqual([c.kwargs["time_out"] for c in task.loop.call_args_list], [0.75, 0.125])
        self.assertEqual(keys.set.call_args_list, [call("space"), call(), call("ctrl"), call()])
        task._settle_flight.assert_not_called()

    def test_hover_keeps_last_timed_interval_when_release_drifts_outside_stationary_cluster(self):
        path = [RoutePose((x, 0), True, lift=1, lift_seconds=0.25) for x in (0, 0.1, 0.2)]
        path.extend([RoutePose((0.9, 0), True), RoutePose((4, 0), True)])
        self.assertEqual(list(_flight_hovers(path)), [(0, 3)])

    def test_untimed_hover_can_climb_when_old_photos_do_not_match_current_lighting(self):
        task, locator, keys, flight = Mock(), Mock(), Mock(), Mock()
        path = [RoutePose((0, 0), True, lift=1)] * 8 + [RoutePose((0, 0), True)]
        locator.locate.return_value = (0, 0)
        task.loop.return_value = range(3)
        task.active_time.side_effect = [0., 0.25, 0.5]
        with patch("src.route.navigation.scene_image"), patch("src.route.navigation.Scenery") as scene:
            scene.return_value.match.return_value.rotation_and_parallax.return_value = ((0, 0), 3)
            BaseRouteTask._replay_hover(task, locator, path, keys, flight)
        task.loop.assert_called_once_with(time_out=2., raise_if_time_out=False)
        self.assertEqual(keys.set.call_args_list, [call("space")] * 3 + [call()])
        task._settle_flight.assert_not_called()

    def test_untimed_hover_requires_live_movement_and_releases_on_lost_position(self):
        path = [RoutePose((0, 0), True, lift=1)] * 12
        for lost in (True, False):
            task, locator, keys = Mock(tr=str), Mock(), Mock()
            task.loop.return_value = range(5)
            task.active_time.side_effect = (0., 0.3, 0.6, 0.9, 1.2)
            locator.locate.side_effect = [(0, 0), None] if lost else [(0, 0)] * 5
            with patch("src.route.navigation.scene_image"), patch("src.route.navigation.Scenery") as scene:
                scene.return_value.match.return_value = None
                with self.assertRaises(RouteNavigationError):
                    BaseRouteTask._replay_hover(task, locator, path, keys, Mock())
            self.assertIn(call("space"), keys.set.call_args_list)
            self.assertEqual(keys.set.call_args, call())

    def test_navigation_failure_distinguishes_lost_fixes_from_a_stalled_leg(self):
        poses = [RoutePose(p, False) for p in ((0, 0), (0, 12))]
        for fix, reason in ((None, "小地图定位中断"), ((0, 0), "连续 6 秒")):
            with self.subTest(fix=fix), patch("src.route.navigation.minimap_heading", return_value=0):
                task, keys, locator = Mock(), Mock(), Mock(position=(0, 0))
                task.tr = str
                task.loop.return_value = range(10)
                task.active_time.side_effect = iter(range(20))
                locator.locate.return_value = fix
                task.find_one.return_value = None
                locator.area.projection.rotation_deg = 0
                with self.assertRaisesRegex(RouteNavigationError, reason) as stopped:
                    BaseRouteTask._follow_line(task, locator, poses, keys)
                self.assertEqual(keys.set.call_args, call())
                if fix is not None:
                    self.assertIsInstance(stopped.exception, RoutePathBlocked)
                    self.assertIn("0.0, 12.0", str(stopped.exception))
                else:
                    self.assertNotIsInstance(stopped.exception, RoutePathBlocked)

    def test_boss_intro_releases_movement_and_resumes_from_a_fresh_fix(self):
        task, keys, locator = Mock(tr=str), Mock(), Mock(position=(0, 0))
        locator.area.projection.rotation_deg = 0
        poses = [RoutePose((0, z), False) for z in (0, 20)]
        clock = 0.
        frames = iter([(0.1, (0, 0)), (0.4, None), (3.2, None), (15., None),
                       (36., (0, 0)), (37., (0, 10)), (38., (0, 20))])

        def next_frame():
            nonlocal clock
            clock, position = next(frames)
            if clock in (15., 36.):
                self.assertEqual(keys.set.call_args, call())
            return clock, position

        task.active_time.side_effect = lambda: clock
        task.next_frame.side_effect = next_frame
        task.loop = BaseRouteTask.loop.__get__(task)
        locator.locate.side_effect = lambda frame, **_: frame[1]
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys)
        task.find_one.assert_called_once_with(FeatureList.skip_dialog, frame=(3.2, None))
        task.click.assert_not_called()
        self.assertEqual(keys.set.call_args, call("w"))

    def test_boss_intro_wait_is_bounded_and_propagates_a_shiny_pause(self):
        for pause in (False, True):
            with self.subTest(pause=pause):
                task, keys, locator = Mock(tr=str), Mock(), Mock(position=(0, 0))
                task.loop = BaseRouteTask.loop.__get__(task)
                times = iter((0., 3.1, 65.))
                task.now = next(times)
                task.active_time.side_effect = lambda: task.now

                def next_frame():
                    task.now = next(times)
                    if pause and task.now > 60:
                        raise RoutePause("found", None)
                    return object()

                task.next_frame.side_effect = next_frame
                locator.locate.return_value = None
                poses = [RoutePose((0, z), False) for z in (0, 20)]
                with self.assertRaises(RoutePause if pause else RouteNavigationError):
                    BaseRouteTask._follow_line(task, locator, poses, keys)
                keys.set.assert_called_once_with()
                task.click.assert_not_called()

    def test_ground_steering_releases_a_persistent_target_lock_before_rejoining(self):
        poses = [RoutePose((0., z), False) for z in (0., 20.)]
        for still_locked in (True, False):
            with self.subTest(still_locked=still_locked):
                task, keys = Mock(), Mock()
                locator = Mock(position=(0., 0.))
                locator.area.projection.rotation_deg = 0
                locator.locate.side_effect = lambda frame, **_: frame
                task.active_time.side_effect = iter(np.arange(0, 8, 0.2))
                task.loop.return_value = [(0., 0.)] * 9 + [(0., 7.), (0., 19.5)]
                confirmation = task.next_frame.return_value

                def lock_visible(frame, confirmation=confirmation, keys=keys, still_locked=still_locked):
                    if frame is confirmation:
                        self.assertEqual(keys.set.call_args, call())
                        return still_locked
                    return True

                task.has_target_lock.side_effect = lock_visible
                with patch("src.route.navigation.minimap_heading", return_value=90.):
                    BaseRouteTask._follow_line(task, locator, poses, keys)
                task.next_frame.assert_called()
                if still_locked:
                    task.middle_click.assert_called_once()
                    task._face_departure.assert_called_once()
                else:
                    task.middle_click.assert_not_called()
                    task._face_departure.assert_not_called()

    def test_steering_converges_with_delayed_heading_and_different_sensitivities(self):
        for flying, sensitivity in ((True, 0.065), (True, 0.145), (False, 0.045), (False, 0.22)):
            steer = RouteSteering(flying)
            pending = deque()
            heading = 0.
            for step in range(60):
                now = step * 0.1
                while pending and now - pending[0][0] >= steer.delay:
                    heading += pending.popleft()[1] * sensitivity
                dx = steer.turn(now, 0.1, heading, 85)
                if dx:
                    steer.sent(now, dx)
                    pending.append((now, dx))
                if step >= 40:
                    self.assertAlmostEqual(heading, 85, delta=2.2)
                    self.assertEqual(dx, 0)

    def test_held_keys_release_without_another_frame_and_on_exception(self):
        foreground, released = Event(), Event()
        foreground.set()
        device = Mock()
        device.send_key_up.side_effect = lambda _: released.set()
        with self.assertRaises(RoutePause), RouteKeys(device, foreground.is_set) as keys:
            keys.set("w", "space")
            keys.set("w")
            released.clear()
            foreground.clear()
            self.assertTrue(released.wait(1))
            foreground.set()
            keys.set("w")
            raise RoutePause("found", None)
        self.assertEqual([c.args[0] for c in device.send_key_up.call_args_list], ["space", "w", "w"])

    def test_minimap_fixes_world_position_across_resolutions_and_rejects_hidden_map(self):
        mini = cv2.imread(str(FIXTURES / "map/forest_node_minimap.png"))
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[35:211, 56:233] = mini
        area = map_catalog()[100000]
        spawn = area.waypoint(1000003).spawn_xz
        for size in ((1920, 1080), (2560, 1440), (1280, 720)):
            locator = MinimapLocator(area, (spawn[0]+4, spawn[1]-6))
            pos = locator.locate(cv2.resize(frame, size))
            self.assertIsNotNone(pos)
            self.assertLess(math.dist(pos, spawn), 1.7)
            self.assertIsNone(locator.locate(np.zeros_like(frame)))

    def test_stationary_time_drops_out_and_ground_bend_stays(self):
        recorder = RouteRecorder()
        positions = [(0, 0)]*90 + [(2, 0), (4, 0), (6, 0), (6, 2), (6, 4)]
        for p in positions:
            recorder.observe(p, False, False)
        self.assertEqual([p.xz for p in recorder.finish()], [(0, 0), (6, 0), (6, 4)])

    def test_ground_simplification_keeps_a_return_along_the_same_road(self):
        recorder = RouteRecorder()
        for x in (0, 4, 8, 12, 8, 4, 8, 12, 16):
            recorder.observe((x, 0), False, False)
        self.assertEqual([p.xz[0] for p in recorder.finish()], [0, 12, 4, 16])

    def test_aligned_departure_does_not_turn_back_to_the_stationary_body_arrow(self):
        task, locator, keys = Mock(), Mock(position=(0, 0)), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, 0), (0, 0), (0, 19.5)]
        task.active_time.side_effect = iter(np.arange(0, 3, 0.1))
        with patch("src.route.navigation.minimap_heading", side_effect=lambda f, camera=False: 0 if camera else 180):
            BaseRouteTask._follow_line(task, locator, [RoutePose((0, z), False) for z in (0, 20)],
                                       keys, align_departure=True)
        task._face_departure.assert_called_once()
        task._route_turn.assert_not_called()

    def test_hover_approach_can_stop_just_short_of_dense_last_fixes(self):
        task, locator, keys, flight = Mock(), Mock(position=(0, 0)), Mock(), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.side_effect = lambda frame, **_: frame
        task.loop.return_value = [(0, z) for z in [0, 3, 6, 8, *([8.4] * 25)]]
        task.active_time.side_effect = iter(np.arange(0, 15, 0.1))
        flight.in_motion.return_value = (0, 0)
        poses = [RoutePose((0, z), True) for z in (0, 6, 9.6, 9.8, 10)]
        with patch("src.route.navigation.minimap_heading", return_value=0):
            BaseRouteTask._follow_line(task, locator, poses, keys, flight, stop_at_end=True)
        self.assertIn(call("w"), keys.set.call_args_list)
        self.assertEqual(keys.set.call_args, call())

    def test_hovering_drops_animated_scenery_and_keeps_pitched_forward_climb(self):
        recorder = RouteRecorder()
        frame = np.zeros((270, 480), np.uint8)
        with patch("src.route.navigation.Scenery") as scenery:
            scenery.return_value.match.return_value.rotation_and_parallax.return_value = ((0, 1), 3)
            for _ in range(12):
                recorder.observe((0, 0), True, False, frame)
            self.assertEqual(len(recorder.path), 1)
            recorder.observe((0, 0), True, False, frame, steering=True)
        self.assertEqual(len(recorder.path), 2)

    def test_vertical_feedback_separates_pitch_from_measured_mount_speed(self):
        points = np.random.default_rng(18).uniform((86, 54), (396, 219), (65, 2))
        fields = _rotation_fields(points)
        depth_flow = np.column_stack((np.zeros(65), np.linspace(1, 9, 65)))
        for speed in (0.5, 1.5):
            goal = points + 3*depth_flow + fields @ [3, -2]
            after = points + speed*depth_flow + fields @ [1, 2]
            ids = np.arange(len(points))
            steps = SceneMatch(ids, goal, points).vertical_steps(SceneMatch(ids, goal, after))
            self.assertAlmostEqual(steps, (3-speed)/speed, delta=0.35)

class TestHuntSequence(unittest.TestCase):
    @staticmethod
    def boss_on_foot_frame():
        frame = np.zeros((1080, 1920, 3), np.uint8)
        bar = cv2.imread(str(FIXTURES / "combat/boss_bar.png"))
        frame[82:82 + bar.shape[0], 643:643 + bar.shape[1]] = bar
        attack = cv2.imread(str(FIXTURES / "combat/attack_mouse.png"))
        frame[1028:1057, 1437:1466] = attack
        return frame

    def test_boss_can_hide_mount_prompt_before_landing_or_site_search(self):
        frame = self.boss_on_foot_frame()
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                task = Mock()
                task._riding.return_value = None
                task.loop.return_value = [cv2.resize(frame, size)]
                self.assertTrue(BaseRouteTask._set_mounted(task, False))
                task.send_key.assert_not_called()
                task.sleep.assert_not_called()

    def test_boss_dismount_requires_both_signals_on_one_frame_and_cannot_confirm_takeoff(self):
        frame = self.boss_on_foot_frame()
        task = Mock()
        task._riding.return_value = None
        task.loop.return_value = [frame]
        self.assertFalse(BaseRouteTask._set_mounted(task, True))
        no_bar = frame.copy()
        no_bar[:900] = 0
        no_attack = frame.copy()
        no_attack[900:] = 0
        task.loop.return_value = [no_bar, no_attack]
        self.assertFalse(BaseRouteTask._set_mounted(task, False))
        task.send_key.assert_not_called()

    def test_flight_prompt_takes_precedence_until_boss_hides_mount_controls(self):
        frame = self.boss_on_foot_frame()
        task = Mock()
        task.loop.return_value = [frame, frame]
        task._riding.side_effect = [True, None]
        task.active_time.return_value = 10
        self.assertTrue(BaseRouteTask._set_mounted(task, False))
        task.send_key.assert_called_once_with("t", down_time=0.09, after_sleep=0.55)

    def test_dismount_does_not_remount_when_altitude_hints_linger(self):
        task = Mock(lang=LangAccessor())
        task.loop.return_value = [object(), object()]
        task._riding.side_effect = lambda frame: BaseRouteTask._riding(task, frame)
        task.active_time.return_value = 10
        task.ocr.side_effect = [[SimpleNamespace(name=word) for word in ("提升高度", "降低高度", action)]
                                for action in ("退出骑乘", "骑乘")]
        self.assertTrue(BaseRouteTask._set_mounted(task, False))
        task.send_key.assert_called_once()

    def test_preview_corrects_drift_to_the_last_player_fix(self):
        route, task = Mock(), Mock()
        a, b = RoutePose((0, 0), False), RoutePose((8, 4), False)
        route.segment.return_value = (a, b)
        route.start.return_value = task._position_at.return_value.position = a.xz
        task._resting_position.side_effect = [(12, 7), b.xz]
        task.watching.return_value = nullcontext()
        task.replay_segment.side_effect = lambda *args: BaseRouteTask.replay_segment(task, *args)
        BaseRouteTask.preview_segment(task, route, 2)
        task._manual_frame.assert_called_once()
        task._position_at.assert_called_once_with(route, a.xz)
        recorded, correction = task._follow_line.call_args_list
        self.assertEqual(recorded.args[1], [a, b])
        self.assertEqual(correction.args[1], [RoutePose((12, 7), False), b])
        route.segment.assert_called_once_with(2)

    def test_preview_rejects_a_wrong_origin_before_moving(self):
        route, task = Mock(), Mock()
        task._position_at.side_effect = RouteNavigationError("wrong origin")
        task.watching.return_value = nullcontext()
        task.replay_segment.side_effect = lambda *args: BaseRouteTask.replay_segment(task, *args)
        with self.assertRaisesRegex(RouteNavigationError, "wrong origin"):
            BaseRouteTask.preview_segment(task, route, 0)
        task._set_mounted.assert_not_called()
        task._follow_line.assert_not_called()

    @staticmethod
    def run_hunt(task, route):
        scheduler = ShinyScheduler(task, route)
        scheduler._clear_site = task._clear_site
        scheduler.execute()

    def test_shiny_route_visits_each_point_once(self):
        task, route = Mock(), Mock()
        task.loop = lambda **_: range(2)
        task.tr = str
        route.area_id, route.waypoint_id, route.points = 100000, 1000003, [(1, 0), (2, 0)]
        first, second = ((RoutePose(site, False),) for site in route.points)
        task._clear_site.return_value = False
        route.segment.side_effect = [first, second]
        self.run_hunt(task, route)
        events = [c for c in task.mock_calls if c[0] in ("teleport_to", "replay_segment", "_clear_site")]
        self.assertEqual(events, [call.teleport_to(100000, 1000003), call.replay_segment(route, 0, first),
                                  call._clear_site(), call.replay_segment(route, 1, second),
                                  call._clear_site()])
        task._position_at.assert_not_called()

    def test_failed_teleport_fix_requires_matching_minimap_before_departure(self):
        task, route = Mock(), Mock()
        route.points = [(10, 20)]
        task.loop.return_value = range(2)
        task.tr = str
        task.teleport_to.side_effect = [MapLocalizationError("arrow covered"), None]
        task._position_at.side_effect = [RouteNavigationError("wrong origin"), TaskDisabledException()]
        task.watching.return_value = nullcontext()
        task.replay_segment.side_effect = lambda *args: BaseRouteTask.replay_segment(task, *args)
        with self.assertRaises(TaskDisabledException):
            self.run_hunt(task, route)
        self.assertEqual(task.teleport_to.call_count, 2)
        task._return_map_hud.assert_called_once()
        task._set_mounted.assert_not_called()
        task._clear_site.assert_not_called()

    def test_custom_blocked_retry_remains_limited_to_once_per_segment(self):
        task, route = Mock(tr=str), Mock(points=[(4, 8), (9, 12)])
        task.loop.return_value = range(4)
        scheduler = DefaultScheduler(task, route)
        scheduler.retry_blocked = True
        blocked = RoutePathBlocked("ledge")
        task.replay_segment.side_effect = [None, blocked, blocked, blocked]
        with self.assertRaises(RoutePathBlocked):
            scheduler.execute()
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 1, 0, 0])
        self.assertEqual(task.teleport_to.call_count, 3)

    def test_hunt_restarts_even_when_the_same_segment_is_blocked_twice(self):
        task, route = Mock(tr=str), Mock(points=[(1, 2), (3, 4)])
        task.loop.return_value = range(3)
        task._clear_site.return_value = False
        blocked = RoutePathBlocked("obstacle")
        task.replay_segment.side_effect = [None, blocked, None, blocked, None, None]
        self.run_hunt(task, route)
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 1] * 3)
        self.assertEqual(task.teleport_to.call_count, 3)
        self.assertEqual(task._clear_site.call_count, 4)

    def test_hunt_retries_rejoin_and_point_actions_until_success(self):
        task, route = Mock(tr=str), Mock(points=[(1, 2), (3, 4)])
        task.loop.return_value = range(4)
        task.rejoin_segment.side_effect = RouteNavigationError("flight height")
        scheduler = ShinyScheduler(task, route)
        scheduler.on_point = Mock(side_effect=[
            PointResult.REJOIN,
            PointResult.NEXT, TimeoutError("combat"),
            PointResult.NEXT, PointResult.NEXT,
        ])
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_count, 3)
        self.assertEqual([c.args[1] for c in task.replay_segment.call_args_list], [0, 0, 1, 0, 1])
        task.rejoin_segment.assert_called_once_with(route, 1, route.segment.return_value)
        self.assertEqual(scheduler.on_point.call_args_list, [
            call(0, 1), call(0, 1), call(1, 1), call(0, 1), call(1, 1),
        ])

    def test_hunt_propagates_stop_pause_and_locked_destinations(self):
        for exc in (TaskDisabledException(), RoutePause("found", object()), FinishedException(),
                    MapLockedError(), WaypointLockedError()):
            with self.subTest(error=type(exc).__name__):
                task, route = Mock(tr=str), Mock(points=[(1, 2)])
                task.loop.return_value = range(2)
                task.teleport_to.side_effect = exc
                with self.assertRaises(type(exc)) as stopped:
                    self.run_hunt(task, route)
                self.assertIs(stopped.exception, exc)
                task.teleport_to.assert_called_once()
                task.replay_segment.assert_not_called()

    def test_blocked_route_with_lost_focus_does_not_start_a_new_lap(self):
        task, route = Mock(tr=str), Mock(points=[(4, 8)])
        task.loop.return_value = range(2)
        task._can_drive.return_value = False
        task.replay_segment.side_effect = RoutePathBlocked("ledge")
        with self.assertRaises(RoutePathBlocked):
            self.run_hunt(task, route)
        task.teleport_to.assert_called_once()
        task._clear_site.assert_not_called()

    def test_melee_displacement_joins_a_nearby_takeoff_from_the_live_position(self):
        task, route = Mock(), Mock()
        here = (23., -31.)
        task.loop.return_value = [object()]
        route.area_id = 100000
        ground = RoutePose((0., 0.), False)
        air = RoutePose((1., 0.), True)
        segment = (ground, air, RoutePose((25., 3.), False))
        with patch("src.route.navigation.MinimapLocator") as make_locator:
            locator = make_locator.return_value
            locator.locate.return_value = here
            BaseRouteTask.rejoin_segment(task, route, 1, segment)
            joined = task.replay_segment.call_args.args[2]
            self.assertEqual(joined, (RoutePose(here, False), RoutePose(here, True), *segment[1:]))
            self.assertEqual(segment[0], ground)
            task.replay_segment.assert_called_with(route, 1, joined, locator=locator, take_off=task._take_off_beyond_point)
            task._join_ground_path.assert_not_called()
            ledge = (RoutePose((-2.5, 0.), False), ground, *segment[1:])
            BaseRouteTask.rejoin_segment(task, route, 1, ledge)
            task.replay_segment.assert_called_with(route, 1, joined, locator=locator, take_off=task._take_off_beyond_point)
            locator.locate.return_value = (4., 4.)
            BaseRouteTask.rejoin_segment(task, route, 1, ledge)
            self.assertEqual(task.replay_segment.call_args.kwargs["take_off"], task._take_off_near_point)
            for first in (RoutePose((0., 0.), False, jump=True), RoutePose((-4., 0.), False)):
                approach = (first, *segment[1:])
                BaseRouteTask.rejoin_segment(task, route, 1, approach)
                task.replay_segment.assert_called_with(route, 1, approach, locator=locator, take_off=None)
        self.assertEqual(task._join_ground_path.call_count, 2)

    def test_ground_rejoin_detours_around_a_blocked_approach_after_combat(self):
        task = Mock()
        locator = Mock(position=(0., 0.))
        task._follow_line.side_effect = [RouteNavigationError("obstacle"), None]
        with patch("src.route.navigation.RouteKeys"):
            BaseRouteTask._join_ground_path(task, locator, (0., 15.))
        direct, detour = task._follow_line.call_args_list
        self.assertEqual([p.xz for p in direct.args[1]], [(0., 0.), (0., 15.)])
        self.assertEqual([p.xz for p in detour.args[1]], [(0., 0.), (6., 0.), (6., 15.), (0., 15.)])

    def test_cramped_takeoff_moves_aside_only_if_the_first_mount_fails(self):
        task = Mock()
        task.loop.side_effect = [[object()], [object()]]
        task._riding.side_effect = [False, False, False, True]
        self.assertTrue(BaseRouteTask._take_off_near_point(task))
        task._pulse.assert_called_once_with(("d",), 0.70)
        self.assertEqual(task.send_key.call_count, 2)
        task.click.assert_not_called()

    def test_takeoff_without_the_menu_icon_requires_on_foot_controls(self):
        for riding, party, heading in ((False, True, 46.), (None, True, 46.),
                                       (False, False, 46.), (False, True, None)):
            with self.subTest(riding=riding, party=party, heading=heading):
                task = Mock()
                task._map_hud.return_value = False
                task._riding.side_effect = [riding, True]
                task.loop.return_value = [object()]
                with patch("src.route.navigation.read_team_hud", return_value=(party,)), patch(
                    "src.route.navigation.minimap_heading", return_value=heading,
                ):
                    mounted = BaseRouteTask._take_off_near_point(task)
                self.assertEqual(mounted, riding is False and party and heading is not None)
                self.assertEqual(task.send_key.call_count, int(mounted))

    def test_takeoff_beyond_the_site_climbs_only_after_mounting(self):
        for mounted in (False, True):
            with self.subTest(mounted=mounted):
                task = Mock()
                task._take_off_near_point.return_value = mounted
                self.assertEqual(BaseRouteTask._take_off_beyond_point(task), mounted)
                expected = [call(("s", "space"), 0.8), call(("space",), 4.5)] if mounted else []
                self.assertEqual(task._pulse.call_args_list, expected)

    def test_empty_site_scans_four_views_in_place_and_leaves(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        frame = np.zeros((540, 960, 3), np.uint8)
        task.next_frame.return_value = scheduler.combat.acquire_target.return_value = frame
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None):
            self.assertFalse(scheduler._clear_site())
        task._set_mounted.assert_called_once_with(False)
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0)] * 3)
        self.assertEqual(scheduler.combat.acquire_target.call_count, 4)
        self.assertEqual(task.sleep.call_args_list, [call(0.08)] * 3)
        scheduler.combat.combat_once.assert_not_called()
        task.click.assert_not_called()
        task._pulse.assert_not_called()
        task.loop.assert_not_called()

    def test_combat_mid_sweep_resumes_remaining_views_once(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler._search_view = Mock(side_effect=[False, True, False, False])
        scheduler._wait_for_field_after_combat = Mock()
        # The second view locks east, then Combat leaves the camera facing west.
        with patch("src.route.shiny_scheduler.minimap_heading", side_effect=[350, 80, 260, 170, 260]):
            self.assertTrue(scheduler._clear_site())
        self.assertEqual(scheduler._search_view.call_count, 4)
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0), call(-1170, 0), call(1170, 0)])
        task._pulse.assert_not_called()
        task.loop.assert_not_called()

    def test_ending_combat_during_a_cutscene_waits_for_the_field_without_input(self):
        hidden = np.zeros((540, 960, 3), np.uint8)
        field = hidden.copy()
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        task.loop.return_value = [hidden, hidden, field]
        task._map_hud.side_effect = lambda frame: frame is field
        self.assertIs(scheduler._wait_for_field_after_combat(), field)
        task.loop.assert_called_once_with(time_out=6, raise_if_time_out=False)
        task.loop.return_value = [hidden] * 2
        with self.assertRaises(RouteNavigationError):
            scheduler._wait_for_field_after_combat()
        task._route_turn.assert_not_called()
        scheduler.combat.acquire_target.assert_not_called()

    def test_final_view_waits_for_the_field_before_releasing_the_site(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler._search_view = Mock(side_effect=[False, False, False, True])
        scheduler._wait_for_field_after_combat = Mock()
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None):
            scheduler._clear_site()
        scheduler._wait_for_field_after_combat.assert_called_once_with()

    def test_sweep_adapts_to_a_different_mouse_sensitivity_without_extra_turns(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler._search_view = Mock(return_value=False)
        scheduler._wait_for_field_after_combat = Mock()
        with patch("src.route.shiny_scheduler.minimap_heading", side_effect=[0, 120, 180, 270]):
            scheduler._clear_site()
        self.assertEqual(task._route_turn.call_args_list, [call(1170, 0), call(585, 0), call(878, 0)])

    def test_sweep_stops_on_focus_loss(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler._search_view = Mock(return_value=False)
        scheduler._wait_for_field_after_combat = Mock()
        task._route_turn.return_value = False
        with patch("src.route.shiny_scheduler.minimap_heading", return_value=None), self.assertRaises(RouteNavigationError):
            scheduler._clear_site()
        scheduler._search_view.assert_called_once()
        task._pulse.assert_not_called()

    def test_lock_on_a_neutral_kibo_dispatches_combat_before_any_attack(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        world = np.zeros((1080, 1920, 3), np.uint8)
        frame = world.copy()
        frame[246:334, 720:840] = cv2.imread(str(FIXTURES / "kibo/locked_butterfly.png"))
        scheduler.combat.acquire_target.return_value = frame
        self.assertTrue(scheduler._search_view(world))
        scheduler.combat.acquire_target.assert_called_once_with()
        scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)
        task.click.assert_not_called()
        task.sleep.assert_not_called()
        combat = ShinyRouteCombat.__new__(ShinyRouteCombat)
        combat.task = Mock(frame=frame)
        self.assertTrue(combat.detect_enter_combat())

    def test_arrival_in_combat_dispatches_before_search_inputs(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        frame = np.zeros((540, 960, 3), np.uint8)
        with patch("src.route.shiny_scheduler.battle_visible", return_value=True):
            self.assertTrue(scheduler._search_view(frame))
        scheduler.combat.combat_once.assert_called_once_with(raise_if_not_found=False)
        scheduler.combat.acquire_target.assert_not_called()
        task._route_turn.assert_not_called()
        task.click.assert_not_called()

    def test_prolonged_lock_leaves_combat_only_while_the_target_is_visible(self):
        combat = ShinyRouteCombat.__new__(ShinyRouteCombat)
        combat.task = Mock()
        combat.state = SimpleNamespace(started_at=20.)
        combat.raise_not_in_combat = Mock(side_effect=RuntimeError("reposition"))
        combat.task.active_time.side_effect = [50., 70., 70.]
        with patch("src.route.shiny_scheduler.has_kibo_target_lock", side_effect=[False, True]):
            self.assertTrue(combat.on_combat_check())
            self.assertTrue(combat.on_combat_check())
            with self.assertRaisesRegex(RuntimeError, "reposition"):
                combat.on_combat_check()
        combat.raise_not_in_combat.assert_called_once_with(ShinyRouteCombat.REPOSITION_REASON)

    def test_locked_boss_can_keep_losing_health_beyond_the_reposition_timeout(self):
        task = Mock()
        combat = ShinyRouteCombat(task)
        combat.state.started_at = 10.
        combat.raise_not_in_combat = Mock(side_effect=RuntimeError("reposition"))
        bar = self.boss_on_foot_frame()

        def check(now, end):
            task.active_time.return_value = now
            task.frame = bar.copy()
            task.frame[94:103, end:1265] = 0
            return combat.on_combat_check()

        with patch("src.route.shiny_scheduler.has_kibo_target_lock", return_value=True):
            self.assertTrue(check(11, 1265))
            self.assertTrue(check(20, 780))  # One frame obscured by a skill.
            self.assertTrue(check(21, 1265))
            self.assertTrue(check(39, 1020))
            self.assertTrue(check(40, 1020))
            self.assertTrue(check(56, 1020))
            self.assertTrue(check(76, 910))
            self.assertTrue(check(77, 910))
            self.assertTrue(check(121, 910))
            with self.assertRaisesRegex(RuntimeError, "reposition"):
                check(122, 910)
            combat.state.started_at = 123.
            self.assertTrue(check(124, 1265))
            with self.assertRaisesRegex(RuntimeError, "reposition"):
                check(168, 1265)

    def test_next_boss_bar_counts_damage_but_a_refill_alone_does_not_buy_time(self):
        for widths, still_fighting in [
            ([19, 3, 1, 594, 566, 535, 494], True),  # 柯瑞夏换血条后持续掉血。
            ([19, 3, 1, 594, 594, 594, 594], False),
            ([19, 3, 1, 594, 3, 3, 3], False),  # 单帧误读。
            ([19, 3, 1, 35, 35, 19, 19], False),  # 少量回血。
        ]:
            with self.subTest(widths=widths):
                task = Mock()
                combat = ShinyRouteCombat(task)
                combat.state.started_at = 0.
                combat.raise_not_in_combat = Mock(side_effect=RuntimeError("reposition"))
                with (patch("src.route.shiny_scheduler.boss_health_width", side_effect=widths),
                      patch("src.route.shiny_scheduler.has_kibo_target_lock", return_value=True)):
                    for now in (1., 2., 3., 4., 5., 6.):
                        task.active_time.return_value = now
                        self.assertTrue(combat.on_combat_check())
                    task.active_time.return_value = 48.
                    if still_fighting:
                        self.assertTrue(combat.on_combat_check())
                    else:
                        with self.assertRaisesRegex(RuntimeError, "reposition"):
                            combat.on_combat_check()

    def test_obstructed_target_moves_before_retry_and_stops_after_both_flanks(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler.combat.combat_once.return_value = True
        scheduler.combat.last_result.reason = ShinyRouteCombat.REPOSITION_REASON
        with patch("src.route.shiny_scheduler.has_kibo_target_lock", return_value=True):
            with self.assertRaises(RouteNavigationError):
                scheduler._search_view(object())
            self.assertEqual(scheduler.combat.combat_once.call_count, 3)
            self.assertEqual([c.args[0] for c in task._pulse.call_args_list],
                             [("s", "a"), ("w", "space"), ("s", "d"), ("w", "space")])
            task._pulse.reset_mock()
            task.next_frame.side_effect = RoutePause("found", None)
            with self.assertRaises(RoutePause):
                scheduler._search_view(object())
            task._pulse.assert_not_called()

    def test_hidden_hud_stops_search_before_input(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        task._map_hud.return_value = False
        with self.assertRaises(RouteNavigationError):
            scheduler._search_view(np.zeros((540, 960, 3), np.uint8))
        scheduler.combat.acquire_target.assert_not_called()
        task.click.assert_not_called()

    def test_on_foot_hud_can_confirm_a_sweep_against_bright_sky(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        for riding in (False, True, None):
            with self.subTest(riding=riding):
                task = Mock(tr=str)
                scheduler = ShinyScheduler(task, None)
                scheduler.combat = Mock()
                task._map_hud.return_value = False
                task._riding.return_value = riding
                scheduler.combat.acquire_target.return_value = frame
                with patch("src.route.navigation.read_team_hud", return_value=(212, 214, 104)), patch(
                    "src.route.navigation.minimap_heading", return_value=100.,
                ):
                    if riding is False:
                        self.assertFalse(scheduler._search_view(frame))
                        scheduler.combat.acquire_target.assert_called_once_with()
                    else:
                        with self.assertRaises(RouteNavigationError):
                            scheduler._search_view(frame)
                        scheduler.combat.acquire_target.assert_not_called()

    def test_lock_star_on_neutral_kibos_and_after_unlocking(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for name, locked in (("locked_butterfly", True), ("locked_purple_kibo", True), ("unlocked_butterfly", False)):
            frame[246:334, 720:840] = cv2.imread(str(FIXTURES / f"kibo/{name}.png"))
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                with self.subTest(name=name, size=size):
                    self.assertEqual(has_kibo_target_lock(cv2.resize(frame, size)), locked)

    def test_combat_effect_is_not_a_target_lock(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        frame[98:387, 352:477] = cv2.imread(str(FIXTURES / "kibo/combat_glow.webp"))
        self.assertFalse(has_kibo_target_lock(frame))

    def test_xiaoyu_attacks_after_last_kibo_do_not_extend_combat(self):
        # 实机清怪后，飞花和发饰轮流出现，间隔短于脱战等待时间。
        samples = np.vsplit(cv2.imread(str(FIXTURES / "kibo/xiaoyu_after_combat.webp")), 4)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                frame[246:334, 720:840] = cv2.imread(str(FIXTURES / "kibo/locked_butterfly.png"))
                task = SimpleNamespace(frame=cv2.resize(frame, size), active_time=Mock(return_value=0.))
                team = Mock()
                team.team_state.return_value = (True, 0, 3)
                combat = ShinyRouteCombat(task, COMBAT_META, team_manager=team)
                self.assertTrue(combat.detect_enter_combat())
                combat.state.active = True
                frame.fill(0)
                for now, sample in zip((.2, .5, .7, .9), samples, strict=True):
                    frame[360:472, 880:992] = sample
                    task.frame = cv2.resize(frame, size)
                    task.active_time.return_value = now
                    self.assertFalse(has_kibo_target_lock(task.frame))
                    self.assertEqual(combat.detect_in_combat(), now < .8)

    def test_shiny_after_lock_on_stops_before_attack(self):
        task = Mock(tr=str)
        scheduler = ShinyScheduler(task, None)
        scheduler.combat = Mock()
        scheduler.combat.acquire_target.side_effect = RoutePause("found", None)
        with self.assertRaises(RoutePause):
            scheduler._search_view(np.zeros((540, 960, 3), np.uint8))
        task.click.assert_not_called()
        scheduler.combat.combat_once.assert_not_called()

    def test_live_discovery_halo_stops_the_route_without_distance_ocr(self):
        # At 101 m the animated gold ring filled the gap below the badge's base.
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[808:968, 732:884] = cv2.imread(str(FIXTURES / "kibo/shiny_gold_ring.png"))
        task = RunRouteTask(Mock(), Mock())
        task.log_info = Mock()
        task._map_text = Mock()
        task._map_hud = Mock()
        task.tr = str
        task._map_text.return_value = []
        with self.assertRaises(RoutePause), task.watching("shiny"):
            task._inspect_frame(frame)
        task._map_text.assert_not_called()
        task.executor.pause.assert_called_once()
        self.assertIs(task.log_info.call_args.kwargs["images"], frame)

    def test_gold_background_without_ring_edge_still_needs_distance(self):
        view = np.zeros((540, 960, 3), np.uint8)
        crop = cv2.imread(str(FIXTURES / "kibo/shiny_gold_ring.png"))
        view[404:484, 366:442] = cv2.resize(crop, (76, 80), interpolation=cv2.INTER_AREA)
        rows, cols = np.ogrid[:540, :960]
        view[(cols - 402)**2 + (rows - 440)**2 >= 18**2] = (160, 230, 255)
        task = Mock(tr=str)
        task._map_text.return_value = []
        ShinyScheduler(task, None).on_frame(view)
        task._map_text.assert_called_once()
        task._map_text.return_value = [object()]
        with self.assertRaises(RoutePause):
            ShinyScheduler(task, None).on_frame(view)

    def test_flying_mount_wing_is_not_a_shiny_badge(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[34:118, 490:575] = cv2.imread(str(FIXTURES / "kibo/flying_wing.png"))
        self.assertFalse(shiny_badge_rim(view, 532, 61))
        task = Mock(tr=str)
        task._map_hud.return_value = False
        task._map_text.return_value = []
        ShinyScheduler(task, None).on_frame(view)

    def test_party_slot_over_companion_does_not_stop_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[95:235, 835:953] = cv2.imread(str(FIXTURES / "kibo/party_slots.png"))
        task = Mock(tr=str)
        task._map_hud.return_value = True
        task._map_text.return_value = []
        ShinyScheduler(task, None).on_frame(view)

    def test_visible_world_marker_beside_party_badges_still_stops_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[95:235, 835:953] = cv2.imread(str(FIXTURES / "kibo/party_slots.png"))
        source = hunt_view(cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg")))
        view[141:191, 837:884] = source[274:324, 321:368]
        task = Mock(tr=str)
        task._map_hud.return_value = True
        task._map_text.return_value = []
        with self.assertRaises(RoutePause):
            ShinyScheduler(task, None).on_frame(view)

    def test_combat_glow_does_not_stop_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[98:387, 352:477] = cv2.imread(str(FIXTURES / "kibo/combat_glow.webp"))
        task = Mock(tr=str)
        task._map_text.return_value = []
        ShinyScheduler(task, None).on_frame(view)

    def test_grass_lit_by_rainbow_attack_does_not_stop_the_hunt(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[332:400, 77:145] = cv2.imread(str(FIXTURES / "kibo/rainbow_grass.png"))
        task = Mock(tr=str)
        task._map_text.return_value = []
        ShinyScheduler(task, None).on_frame(view)

    def test_badge_ears_recognized_at_field_and_minimap_sizes(self):
        reference = hunt_view(cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg")))
        badge = reference[268:325, 315:377]
        for scale in (0.55, 0.70, 0.85, 1.0, 1.18):
            with self.subTest(scale=scale):
                sample = cv2.resize(badge, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                view = np.zeros((540, 960, 3), np.uint8)
                x, y = (45, 32) if scale < 0.8 else (420, 240)
                h, w = sample.shape[:2]
                view[y:y+h, x:x+w] = sample
                expected = (x + 32 * scale, y + 26 * scale)
                candidates = special_kibo_markers(view)
                self.assertTrue(any(math.dist(p, expected) <= 3 for p in candidates))

    def test_character_sleeve_is_not_a_field_marker_even_near_a_distance_label(self):
        view = np.zeros((540, 960, 3), np.uint8)
        view[282:367, 467:544] = cv2.imread(str(FIXTURES / "kibo/character_sleeve.webp"))
        task = Mock(tr=str)
        task._map_text.return_value = [object()]
        ShinyScheduler(task, None).on_frame(view)

    def test_quest_distance_over_xiaoyu_during_boss_fight_is_not_a_shiny(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[780:920, 850:1010] = cv2.imread(str(FIXTURES / "kibo/quest_marker.png"))
        task = Mock(tr=str)
        task._map_text.return_value = [object()]  # The quest really does say 384 m.
        scheduler = ShinyScheduler(task, None)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                scheduler.on_frame(cv2.resize(frame, size))
        task._map_text.assert_not_called()

    def test_companion_wing_against_grass_does_not_trigger_a_shiny_pause(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[444:580, 438:598] = cv2.imread(str(FIXTURES / "kibo/companion_wing.png"))
        scheduler = ShinyScheduler(Mock(tr=str), None)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                scheduler.on_frame(cv2.resize(frame, size))
        scheduler.task._map_text.assert_not_called()

    def test_cancelled_rerecord_never_replaces_a_saved_segment(self):
        route = SimpleNamespace(type_id="shiny", points=((5, 3),), start=lambda _: (0, 0))
        task, store = Mock(), Mock()
        control = RecordingControl()
        task.watching.return_value = nullcontext()
        task._record_motion.side_effect = lambda *args: control.cancel.set()
        with self.assertRaises(TaskDisabledException):
            BaseRouteTask.edit_segment(task, route, 0, control, Mock(), store)
        store.save_segment.assert_not_called()

    def test_cancel_and_shiny_release_held_keys(self):
        for exception in (TaskDisabledException(), RoutePause("found", None)):
            task = Mock()
            task.loop.side_effect = exception
            task.executor.interaction.send_key_down.return_value = True
            with self.assertRaises(type(exception)):
                BaseRouteTask._pulse(task, ("w", "space"), 1)
            self.assertEqual([c.args[0] for c in task.executor.interaction.send_key_up.call_args_list],
                             ["space", "w"])
