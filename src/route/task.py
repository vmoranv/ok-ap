"""Task services shared by route schedulers and the recording editor."""

import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from threading import Event

from ok import TaskDisabledException, og
from ok.core.events import communicate
from ok.device.capture_methods.bitblt import ForegroundBitBltCaptureMethod

from src.core.base_game_task import BaseGameTask
from src.core.base_mixin.map_mixin import MapUnavailableError
from src.core.scheduler_dispatch import dispatch_scheduler
from src.data.game_map import map_catalog
from src.image.route_navigation import MinimapLocator
from src.route.base_scheduler import BaseScheduler, RoutePause
from src.route.default_meta import META
from src.route.navigation import RouteNavigationError, RouteNavigationMixin
from src.route.registry import route_scheduler
from src.route.store import POINT_RADIUS, Route, RouteStore, route_store
from src.workshop.store import execution_path, managed


@dataclass
class RecordingControl:
    save: Event = field(default_factory=Event)
    cancel: Event = field(default_factory=Event)

    def check(self):
        if self.cancel.is_set():
            raise TaskDisabledException()


class BaseRouteTask(RouteNavigationMixin, BaseGameTask):
    # Only new-route capture has no directory yet.
    new_route_types = META

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._control = None
        self.scheduler: BaseScheduler | None = None
        self.running_route_key = None
        self._next_inspection = 0.0

    def active_time(self):
        # An editor job can run while the ordinary task scheduler is paused.
        job = getattr(self.executor, "current_job", None)
        if job is not None and job.ignore_pause and self.executor.is_executor_thread():
            return time.monotonic()
        return super().active_time()

    def _inspect_frame(self, frame):
        if self._control:
            self._control.check()
        if frame is None:
            raise RouteNavigationError(self.tr("未能获取游戏画面，请重试。"))
        if self.scheduler:
            self.scheduler.on_frame(frame)
            interval = self.scheduler.inspection_interval
            if interval is not None:
                self._next_inspection = time.monotonic() + interval

    def has_target_lock(self, frame):
        return self.scheduler is not None and self.scheduler.has_target_lock(frame)

    def click(self, *args, **kwargs):
        if self.scheduler:
            self.scheduler.before_input()
        return super().click(*args, **kwargs)

    def send_key(self, *args, **kwargs):
        if self.scheduler:
            self.scheduler.before_input()
        return super().send_key(*args, **kwargs)

    def sleep(self, seconds):
        if not self.scheduler or self.scheduler.inspection_interval is None:
            return super().sleep(seconds)
        for _ in self.loop(time_out=seconds, yield_frame=False, raise_if_time_out=False):
            if self._control:
                self._control.check()
            if time.monotonic() >= self._next_inspection:
                self.next_frame()
            super().sleep(min(seconds, 0.06))
        return True

    def next_frame(self):
        if self._control:
            self._control.check()
        frame = super().next_frame()
        self._inspect_frame(frame)
        return frame

    def _create_scheduler(self, route, factory):
        scheduler = dispatch_scheduler(factory(self, route), BaseScheduler, "task", self, "Route")
        if scheduler.route is not route:
            raise ValueError("Route scheduler must be bound to the route passed to the factory")
        return scheduler

    @contextmanager
    def watching(self, type_id, route=None, *, control=None, scheduler=None):
        if self.scheduler is not None:
            raise RuntimeError("A route operation is already active")
        with ExitStack() as stack:
            if scheduler is None and route is not None:
                try:
                    scheduler = stack.enter_context(route_scheduler(route))
                    instance = self._create_scheduler(route, scheduler)
                except Exception as exc:
                    raise RouteNavigationError(self.tr("无法加载 {path}。请检查路线配置。{error}").format(
                        path=route.meta_file, error=exc)) from exc
            else:
                if route is not None and managed(route.directory):
                    stack.enter_context(execution_path(route.meta_file))
                if scheduler is None:
                    if type_id not in self.new_route_types:
                        raise RouteNavigationError(self.tr("暂不支持此路线类型（{type}）").format(type=type_id))
                    scheduler = self.new_route_types[type_id]["scheduler"]
                instance = self._create_scheduler(route, scheduler)
            if route is not None and managed(route.directory):
                current = RouteStore(route.directory.parent).load(route.directory.name)
                if current != route:
                    raise ValueError("Route changed before execution")
            with self._watch_frames(instance, control):
                yield instance

    @contextmanager
    def _watch_frames(self, instance, control):
        # Foreground BitBlt captures the desktop, including our own OCR annotations.
        # A stale map-title box can otherwise be read as a second map and send Esc on the HUD.
        overlay = getattr(og.app, "overlay_window", None)
        hide_boxes = (overlay is not None and isinstance(self.executor.method, ForegroundBitBltCaptureMethod)
                      and og.app.ok_config.get("use_overlay", False))
        self._control = control
        self.scheduler = instance
        self._next_inspection = 0.0
        try:
            if hide_boxes:
                overlay.set_boxes_enabled(False)
            yield
        except RoutePause as exc:
            self.executor.pause()
            self.log_info(str(exc), notify=True, images=exc.frame)
            raise
        finally:
            self.scheduler = None
            self._control = None
            if hide_boxes and getattr(og.app, "overlay_window", None) is overlay:
                overlay.set_boxes_enabled(og.app.ok_config.get("use_overlay", False))

    def create_route(self, name, type_id, store=route_store, *, control=None):
        with self.watching(type_id, control=control):
            area, point, origin = self._find_origin()
            if control:
                control.check()
            return store.create(name, area, point, origin, type_id=type_id)

    def _find_origin(self):
        frame = self._manual_frame()
        # The atlas also lists fast-travel destinations at bosses and other landmarks.
        # Use the arrival position of every local teleport, independent of its map icon.
        nodes = [(area, point) for area in map_catalog().values() for point in area.waypoints
                 if point.spawn_xz is not None and point.target_scene_id == area.scene_id]
        # The player is standing at a known teleport. Verify the local terrain on two
        # fresh frames before falling back to the regional map.
        candidates = []
        for area, point in nodes:
            if self._control:
                self._control.check()
            locator = MinimapLocator(area, point.spawn_xz)
            here = locator.locate(frame, radius=32)
            if here and math.dist(here, point.spawn_xz) <= POINT_RADIUS:
                candidates.append((locator, point))
        if candidates:
            confirmation = self._manual_frame()
            matches = [(locator.area, point, here) for locator, point in candidates
                       if (here := locator.locate(confirmation)) and math.dist(here, point.spawn_xz) <= POINT_RADIUS]
            if len(matches) == 1:
                return matches[0]

        try:
            position = self.get_player_position()
        except MapUnavailableError as exc:
            raise RouteNavigationError(self.tr("无法读取当前位置。请返回游戏主界面，站到起始传送点旁后重试。")) from exc
        nearby = [(area, point) for area, point in nodes if area.id == position.area_id
                  and math.dist((position.x, position.z), point.spawn_xz) <= POINT_RADIUS]
        if len(nearby) != 1:
            raise RouteNavigationError(self.tr("请站到一个已解锁的传送点旁，再新建路线。"))
        area, point = nearby[0]
        return area, point, (position.x, position.z)

    def edit_segment(self, route, index, control, report, store=route_store):
        with self.watching(route.type_id, route, control=control):
            path = self._record_motion(route, index, control, report)
            control.check()
            return store.save_segment(route, index, path)

    def preview_segment(self, route, index, *, control=None):
        with self.watching(route.type_id, route, control=control):
            self._manual_frame()
            self.replay_segment(route, index, route.segment(index))

    def run_route(self, route: Route, *, scheduler=None):
        """Use this route's meta.py, or supply a class/factory for this run only."""
        with self.watching(route.type_id, route, scheduler=scheduler) as instance:
            self.running_route_key = route.directory.name
            try:
                communicate.task.emit(self)
                instance.execute()
            finally:
                self.running_route_key = None
