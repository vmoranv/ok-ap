"""Map navigation and verified fast travel, shared by game tasks."""

import math
from contextlib import suppress
from difflib import SequenceMatcher

from ok import Box

from src.data.game_map import map_catalog
from src.data.page import page_main
from src.image.button_detector import ButtonThresholds
from src.image.map_location import MapView, PlayerPosition, locate_map_view, locate_player, player_arrow
from src.image.ocr_text import label_key
from src.image.stability import hamming_distance, perceptual_hash
from src.interaction.mouse import active_and_send_mouse_delta, click_down, click_up, smooth_drag


class MapUnavailableError(RuntimeError):
    """The requested map action could not be verified on screen."""


class MapLockedError(MapUnavailableError):
    """The game explicitly reported that the requested region is locked."""


class WaypointLockedError(MapUnavailableError):
    """The selected waypoint is locked or offers tracking only."""


class MapLocalizationError(MapUnavailableError):
    """Too little terrain or player-marker evidence for a reliable position."""


TITLE = (0.015, 0.009, 0.24, 0.079)
WORLD_BUTTON = (0.86, 0.915, 0.995, 0.985)
PANEL_TITLE = (0.782, 0.028, 0.992, 0.097)
PANEL_ACTIONS = (0.754, 0.835, 0.991, 0.976)
MARKER_LIST = (0.595, 0.475, 0.805, 0.765)
SWITCH_NOTICES = (0.16, 0.18, 0.84, 0.82)
# Keep both ends clear of map controls even at the maximum pan of ±33% width and ±30% height.
PAN_STARTS = ((0.405, 0.42), (0.555, 0.56), (0.565, 0.41))
HOME_SIGNS = {70103: "ranch", 70104: "house", 70105: "garden", 70106: "square"}
# World-map badges in the supported client. Prefer the actual label; always verify the resulting atlas.
WORLD_BADGES = {100000: (0.47, 0.47), 101000: (0.585, 0.67), 200000: (0.418, 0.70)}
TRAVEL_STYLE = ButtonThresholds.for_button(
    name="map_travel",
    text_hsv=((0, 0, 170), (180, 100, 255)),
    backdrop_hsv=((0, 0, 24), (180, 100, 110)),
    min_backdrop_ratio=0.65,
    center_x_range=(0.12, 0.88),
)


def _label(text):
    # OCR can mix traditional and simplified characters in the same map label.
    return label_key(text)


def _named_box(boxes, names, other_names=()):
    targets = {_label(name) for name in names if name}
    alternatives = {_label(name) for name in other_names if name}
    scores = []
    for box in boxes:
        label = _label(box.name)
        if not label or not targets or label in alternatives:
            continue
        score = max(SequenceMatcher(None, label, target).ratio() for target in targets)
        if score >= 0.83 and (
            label in targets
            or all(score - SequenceMatcher(None, label, other).ratio() >= 0.10 for other in alternatives)
        ):
            scores.append((score, box))
    scores.sort(key=lambda item: item[0], reverse=True)
    if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.10):
        return scores[0][1]
    return None


class MapMixin:
    def _map_names(self, kind, entry):
        return [entry.name, *self.lang.map_names.matchers_for_all_locales(f"{kind}_{entry.id}")]

    def _map_text(self, frame, key, region):
        matches = self.lang.map_ui.matchers_for_all_locales(key)
        return self.ocr(*region, frame=frame, match=matches) if matches else []

    def _map_hud(self, frame):
        return bool(self.find_feature(page_main.check_feature, frame=frame, **page_main.check_kwargs))

    def _return_map_hud(self):
        """Unwind only recognized map screens and their overlays, one Esc per observed transition."""
        for frame in self.loop(time_out=9, raise_if_time_out=False):
            if self._map_hud(frame):
                return
            if (
                self._map_text(frame, "region_title", TITLE)
                or self._map_text(frame, "world_title", TITLE)
                or self._map_text(frame, "leave_home", (0.31, 0.44, 0.69, 0.55))
                or self._map_text(frame, "enter_home", (0.31, 0.44, 0.69, 0.55))
                or locate_map_view(frame) is not None
            ):
                self.send_key("esc", down_time=0.08, after_sleep=0.45)
            else:
                self.sleep(0.12)
        raise MapUnavailableError("Could not return from the map to the game HUD")

    def _await_view(self, area, *, switching=False, prior_locks=()):
        for frame in self.loop(time_out=7, raise_if_time_out=False):
            if view := locate_map_view(frame, area):
                return view
            if switching:
                for notice in self._map_text(frame, "locked", SWITCH_NOTICES):
                    if not any(
                        old.name == notice.name and math.dist(old.center(), notice.center()) < notice.height
                        for old in prior_locks
                    ):
                        raise MapLockedError(f"Map {area.id} is locked")
        raise MapLocalizationError(f"Could not register terrain for map {area.id}")

    def _open_player_map(self):
        self._return_map_hud()
        next_press = 0
        for frame in self.loop(time_out=9, raise_if_time_out=False):
            if self._map_text(frame, "region_title", TITLE) or self._map_text(frame, "world_title", WORLD_BUTTON):
                # 按 M 可能直接打开上次的详情，遮住世界地图入口。
                if self._map_text(frame, "track", PANEL_ACTIONS) or self._map_text(frame, "travel", PANEL_ACTIONS):
                    self.send_key("esc", down_time=0.08, after_sleep=0.4)
                    continue
                return
            if self._map_hud(frame) and self.active_time() >= next_press:
                self.send_key("m", down_time=0.09)
                next_press = self.active_time() + 1.7
            self.sleep(0.12)
        raise MapUnavailableError("M did not open the player's map")

    def _read_map_position(self, area=None):
        previous = None
        started = self.active_time()
        pan_count = 0
        before_pan = None
        zoomed = False
        clicked_recenter = False
        for frame in self.loop(time_out=12, raise_if_time_out=False):
            view = locate_map_view(frame, area)
            pose = locate_player(frame, view, recentered=pan_count == 0) if view else None
            if (
                pose
                and previous
                and previous.area_id == pose.area_id
                and math.hypot(previous.x - pose.x, previous.z - pose.z) < 0.60
                and abs((previous.heading_deg - pose.heading_deg + 180) % 360 - 180) < 8
            ):
                return pose
            previous = pose
            if view and not pose and not clicked_recenter and (button := player_arrow(frame, offscreen=True)):
                h, w = frame.shape[:2]
                self.click_relative(button[0]/w, button[1]/h, after_sleep=0.45)
                clicked_recenter = True
                continue
            if (
                not pose
                and not zoomed
                and self.active_time() - started > (7 if pan_count else 3.5)
                and self._map_text(frame, "region_title", TITLE)
            ):
                # Terrain registration can itself be missing here. Compare the map image before retrying.
                current = perceptual_hash(frame)
                unchanged = before_pan is not None and hamming_distance(before_pan, current) <= 5
                if pan_count == 0 or (unchanged and pan_count < len(PAN_STARTS)):
                    h, w = frame.shape[:2]
                    self._pan_map(w, h, 0.16 * w, -0.12 * h, origin=PAN_STARTS[pan_count])
                    before_pan = current
                    pan_count += 1
                else:
                    # Separate nearby markers that continued to obscure the arrow after panning.
                    self.click_relative(0.607, 0.933, after_sleep=0.45)
                    zoomed = True
        raise MapLocalizationError("Player arrow and terrain did not yield two consistent observations")

    def get_player_position(self) -> PlayerPosition:
        """Read the player's actual area, X/Z and world yaw. Finish on the game HUD."""
        try:
            self._open_player_map()
            position = self._read_map_position()
        except MapUnavailableError:
            with suppress(MapUnavailableError):
                self._return_map_hud()
            raise
        else:
            self._return_map_hud()
            return position

    def _wait_arrival_hud(self):
        since = None
        for frame in self.loop(time_out=65, raise_if_time_out=False):
            if self._map_hud(frame) and not self.is_loading_screen(frame):
                if since is None:
                    since = self.active_time()
                if self.active_time() - since >= 1.0:
                    return
            else:
                since = None
            self.sleep(0.12)
        raise MapUnavailableError("The game HUD did not appear after travel")

    def _enter_map_home(self, home):
        self._return_map_hud()
        self.send_key("h", down_time=0.09)
        for frame in self.loop(time_out=6, raise_if_time_out=False):
            if self._map_text(frame, "leave_home", (0.31, 0.44, 0.69, 0.55)):
                self._open_player_map()
                return self._await_view(home)
            if self._map_text(frame, "locked", (0.20, 0.2, 0.80, 0.66)):
                raise MapLockedError(f"Home {home.id} is locked")
            if self._map_text(frame, "enter_home", (0.31, 0.44, 0.69, 0.55)):
                confirm = self.ocr(
                    0.56,
                    0.58,
                    0.73,
                    0.65,
                    frame=frame,
                    match=self.lang.example.matchers_for_all_locales("confirm_button"),
                )
                if confirm:
                    self.click(confirm[0], after_sleep=0.5)
                    break
        else:
            raise MapUnavailableError("The enter-home confirmation was unavailable")
        self._wait_arrival_hud()
        self._open_player_map()
        return self._await_view(home)

    def open_region_map(self, area_id: int) -> MapView:
        """Open the requested area. Entering home changes the actual scene."""
        area = map_catalog()[area_id]
        self._open_player_map()
        # Give the terrain time to fade in. The world button remains usable in full fog.
        for frame in self.loop(time_out=3, raise_if_time_out=False):
            if view := locate_map_view(frame):
                if view.area.id == area.id:
                    return view
                break
        if area.is_home:
            return self._enter_map_home(area)

        for frame in self.loop(time_out=4, raise_if_time_out=False):
            if button := self._map_text(frame, "world_title", WORLD_BUTTON):
                break
        else:
            raise MapUnavailableError("The world-map button is covered or unavailable")
        self.click(button[0], after_sleep=0.35)
        for frame in self.loop(time_out=5, raise_if_time_out=False):
            if self._map_text(frame, "world_title", TITLE):
                labels = self.ocr(0.10, 0.16, 0.90, 0.84, frame=frame)
                h, w = frame.shape[:2]
                if label := _named_box(labels, self._map_names("area", area)):
                    x, y = label.center()
                elif area.id in WORLD_BADGES:
                    bx, by = WORLD_BADGES[area.id]
                    x, y = round(w * bx), round(h * by)
                else:
                    raise MapUnavailableError(f"No world-map entry for {area.name}")
                locks = self._map_text(frame, "locked", SWITCH_NOTICES)
                for lock in locks:
                    lx, ly = lock.center()
                    if abs(lx - x) < 0.065 * w and -0.09 * h < ly - y < 0.055 * h:
                        raise MapLockedError(f"Map {area.id} is locked")
                self.click(x, y)
                return self._await_view(area, switching=True, prior_locks=locks)
        raise MapUnavailableError("The world map did not open")

    def _pan_map(self, w, h, dx, dy, *, origin=PAN_STARTS[0]):
        hwnd = self.hwnd.hwnd
        start = round(origin[0] * w), round(origin[1] * h)
        end = start[0] + round(dx), start[1] + round(dy)
        if not active_and_send_mouse_delta(hwnd, only_activate=True):
            raise MapUnavailableError("Could not focus the game to pan its map")
        self.move(*start)
        self.sleep(0.15)
        click_down(hwnd, *start)
        try:
            self.sleep(0.15)
            smooth_drag(hwnd, start, end, duration=0.45)
            self.sleep(0.15)
        finally:
            click_up(hwnd)
        self.sleep(0.5)

    def _reveal_waypoint(self, area, point):
        previous = None
        pan_index = 0
        for frame in self.loop(time_out=18, raise_if_time_out=False):
            view = locate_map_view(frame, area)
            if not view:
                continue
            h, w = frame.shape[:2]
            x, y = view.map_to_screen(*point.pixel)
            if 0.12 * w < x < 0.84 * w and 0.14 * h < y < 0.85 * h:
                return round(x), round(y)
            # Pressing an icon can swallow the drag. Try other origins before treating the map as clamped.
            if (
                previous
                and math.dist(previous.map_to_screen(*point.pixel), (x, y)) < 8 * h / 1080
                and math.isclose(previous.scale, view.scale, rel_tol=0.002)
            ):
                if pan_index == len(PAN_STARTS):
                    break  # Neither panning nor zooming changed the view.
                pan_index += 1
            else:
                pan_index = 0
            previous = view
            if pan_index == len(PAN_STARTS):
                self.click_relative(0.393, 0.933, after_sleep=0.45)
            else:
                dx = max(-0.33 * w, min(0.33 * w, w / 2 - x))
                dy = max(-0.30 * h, min(0.30 * h, h / 2 - y))
                self._pan_map(w, h, dx, dy, origin=PAN_STARTS[pan_index])
        raise MapUnavailableError(f"Waypoint {point.id} could not be brought into the visible map")

    def _select_waypoint(self, area, point):
        names = self._map_names("waypoint", point)
        other_names = [
            name for other in area.waypoints if other.id != point.id for name in self._map_names("waypoint", other)
        ]
        for attempt in range(2):
            x, y = self._reveal_waypoint(area, point)
            self.click(x, y, after_sleep=0.4)
            track_only = False
            for frame in self.loop(time_out=4, raise_if_time_out=False):
                titles = self.ocr(*PANEL_TITLE, frame=frame)
                if _named_box(titles, names, other_names):
                    if self._map_text(frame, "locked", PANEL_ACTIONS):
                        raise WaypointLockedError(f"Waypoint {point.id} ({point.name}) is locked")
                    travel = self._map_text(frame, "travel", PANEL_ACTIONS)
                    if travel:
                        label = travel[0]
                        cx, cy = label.center()
                        h, w = frame.shape[:2]
                        bw, bh = max(round(0.09 * w), round(1.6 * label.width)), round(0.043 * h)
                        box = Box(cx - bw // 2, cy - bh // 2, bw, bh)
                        if self.find_button(box, frame=frame, thresholds=TRAVEL_STYLE):
                            return label
                    tracking = not travel and bool(self._map_text(frame, "track", PANEL_ACTIONS))
                    if tracking and track_only:
                        raise WaypointLockedError(f"Waypoint {point.id} ({point.name}) does not offer travel")
                    track_only = tracking
                else:
                    track_only = False
                    # The game recenters a group of overlapping icons and opens a list to its right.
                    if item := _named_box(self.ocr(*MARKER_LIST, frame=frame), names, other_names):
                        self.click(item, after_sleep=0.4)
                        continue
                self.sleep(0.10)
            if attempt == 0:
                # Close a wrong detail card or marker menu. Zoom in to separate overlapping icons.
                self._return_map_hud()
                self.open_region_map(area.id)
                self.click_relative(0.607, 0.933, after_sleep=0.45)
        raise MapUnavailableError(f"Could not verify the selected waypoint {point.id} ({point.name})")

    def _use_home_roadsign(self, area, point):
        """Home signs expose local HUD actions when standing beside the physical sign."""
        key = HOME_SIGNS.get(point.id)
        if key is None:
            raise MapUnavailableError(f"No home roadsign action is known for {point.id}")
        position = self._read_map_position(area)
        self._return_map_hud()
        camera_yaw = None
        speed = 4.0
        stalls = 0
        for frame in self.loop(time_out=90, raise_if_time_out=False):
            if math.dist((position.x, position.z), point.spawn_xz) < 1:
                return position
            if not self._map_hud(frame):
                raise MapUnavailableError("Home interaction HUD is not visible")
            if choice := self._map_text(frame, key, MARKER_LIST):
                self.click_with_alt(choice[0], after_sleep=0.55)
                return None
            sign = min(
                (p for p in area.waypoints if p.category == "home_roadsign"),
                key=lambda p: math.dist(p.pixel, position.pixel),
            )
            target = point.spawn_xz if sign.id == point.id else area.projection.pixel_to_world(*sign.pixel)
            if camera_yaw is None:
                direction, duration = "w", 0.55
            else:
                dx, dz = target[0] - position.x, target[1] - position.z
                forward = dx * math.sin(camera_yaw) + dz * math.cos(camera_yaw)
                right = dx * math.cos(camera_yaw) - dz * math.sin(camera_yaw)
                delta, positive, negative = (forward, "w", "s") if abs(forward) > abs(right) else (right, "d", "a")
                direction, duration = (positive if delta > 0 else negative), min(2.8, max(0.12, abs(delta) / speed))
            self.send_key(direction, down_time=duration, after_sleep=0.25)
            self._open_player_map()
            new = self._read_map_position(area)
            self._return_map_hud()
            dx, dz = new.x - position.x, new.z - position.z
            distance = math.hypot(dx, dz)
            if distance > 0.45:
                yaw_offset = {"w": 0, "d": 90, "s": 180, "a": -90}[direction]
                camera_yaw = math.atan2(dx, dz) - math.radians(yaw_offset)
                speed = max(2.0, min(8.0, distance / duration))
                stalls = 0
            else:
                stalls += 1
                if stalls >= 3:
                    break
            position = new
        raise MapUnavailableError(f"Could not reach an available home roadsign for {point.name}")

    def teleport_to(self, area_id: int, waypoint: int | str) -> PlayerPosition:
        """Travel by point ID or exact catalogue name. Return a measured arrival on the game HUD."""
        area = map_catalog()[area_id]
        point = area.waypoint(waypoint)
        if point.spawn_xz is None:
            raise MapUnavailableError(f"No arrival coordinates available for waypoint {point.id}")
        try:
            self.open_region_map(area.id)
            if point.category == "home_roadsign":
                if already_there := self._use_home_roadsign(area, point):
                    return already_there
            else:
                button = self._select_waypoint(area, point)
                self.click(button, after_sleep=0.6)
            self._wait_arrival_hud()
            position = self.get_player_position()
            arrived = map_catalog()[position.area_id]
            if arrived.scene_id != point.target_scene_id or math.dist((position.x, position.z), point.spawn_xz) > 3:
                raise MapUnavailableError(f"Arrival at waypoint {point.id} did not match its spawn")
            return position
        except MapUnavailableError:
            # Keep the original diagnosis even if a transient overlay also prevents cleanup.
            with suppress(MapUnavailableError):
                self._return_map_hud()
            raise
