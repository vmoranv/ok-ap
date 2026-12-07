"""Portable routes. Each numbered segment owns its destination and action options."""

import base64
import json
import math
from dataclasses import dataclass, field, replace
from itertools import chain
from pathlib import Path
from threading import RLock
from uuid import uuid4

from PySide6.QtCore import QFile, QLockFile

from src.core.user_data import ROUTE_DIR, ROUTE_META_NAME, ROUTE_PLANS_FILE, plain_child, valid_child_name
from src.data.game_map import map_catalog
from src.workshop import store as workshop

POINT_RADIUS = 14.0
ROUTE_VERSION = 3
DEFAULT_META = Path(__file__).with_name("default_meta.py")


def _options(value):
    if not isinstance(value, dict):
        raise ValueError("Route options must be a JSON object")
    return value


def _type_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing route type")
    return value


class DisconnectedSegment(ValueError):
    """A replacement would leave the following segment out of reach."""


def _xz(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 2
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
        raise ValueError("Invalid world coordinates")
    return float(values[0]), float(values[1])


def _origin(area, waypoint, values):
    origin = _xz(values)
    if (waypoint.spawn_xz is None or waypoint.target_scene_id != area.scene_id
            or math.dist(origin, waypoint.spawn_xz) > POINT_RADIUS):
        raise ValueError("Invalid route origin")
    return origin


@dataclass(frozen=True)
class RoutePose:
    xz: tuple[float, float]
    flying: bool
    jump: bool = False
    scene: bytes = b""
    lift: int = 0
    lift_seconds: float | None = None

    def _validate_recording(self):
        if type(self.lift) is not int or self.lift not in (-1, 0, 1):
            raise ValueError("Invalid vertical direction")
        if type(self.flying) is not bool or type(self.jump) is not bool:
            raise ValueError("Invalid movement mode")
        if self.flying and not self.scene:
            raise ValueError("Missing flight observation")
        if self.lift_seconds is not None and (
                not self.flying or not self.lift or type(self.lift_seconds) not in (int, float)
                or not 0 <= self.lift_seconds <= 4):
            raise ValueError("Invalid flight input duration")

    def dump(self):
        self._validate_recording()
        row = [_xz(self.xz), self.flying, self.jump, base64.b64encode(self.scene).decode("ascii"), self.lift]
        if self.lift_seconds is not None:
            row.append(self.lift_seconds)
        return row

    @classmethod
    def load(cls, row):
        if (not isinstance(row, list) or len(row) not in (5, 6)
                or (len(row) == 6 and type(row[5]) not in (int, float))):
            raise ValueError("Expected five fields and an optional lift duration in route observation")
        xz, flying, jump, scene, lift, *duration = row
        if not isinstance(scene, str):
            raise ValueError("Invalid flight observation")
        pose = cls(_xz(xz), flying, jump, base64.b64decode(scene, validate=True), lift, *duration)
        pose._validate_recording()
        return pose


@dataclass(frozen=True)
class RoutePoint:
    xz: tuple[float, float]
    options: dict = field(default_factory=dict)


def _read_header(stream):
    header = json.loads(stream.readline())
    if not isinstance(header, dict) or header.keys() != {"start", "end", "options"}:
        raise ValueError(f"Invalid route segment header in {stream.name}")
    return _xz(header["start"]), RoutePoint(_xz(header["end"]), _options(header["options"]))


@dataclass(frozen=True)
class Route:
    directory: Path
    name: str
    area_id: int
    waypoint_id: int
    origin: tuple[float, float]
    type_id: str
    points: tuple[RoutePoint, ...] = ()
    options: dict = field(default_factory=dict)

    @property
    def meta_file(self) -> Path:
        return self.directory / ROUTE_META_NAME

    def start(self, index):
        return self.points[index - 1].xz if index else self.origin

    def can_start(self, index, position):
        if math.dist(position, self.start(index)) > POINT_RADIUS:
            return False
        if index == 0:
            # Each lap teleports here, even after the first leg has been re-recorded.
            spawn = map_catalog()[self.area_id].waypoint(self.waypoint_id).spawn_xz
            return math.dist(position, spawn) <= POINT_RADIUS
        return True

    def segment(self, index) -> tuple[RoutePose, ...]:
        if not 0 <= index < len(self.points):
            raise IndexError(index)
        with (self.directory / f"{index + 1:04}.jsonl").open(encoding="utf-8") as stream:
            start, end = _read_header(stream)
            path = tuple(RoutePose.load(json.loads(line)) for line in stream)
        if (len(path) < 2 or path[0].xz != start or path[-1].xz != end.xz
                or end != self.points[index] or not self.can_start(index, start)):
            raise ValueError(f"Invalid route segment {index + 1}")
        return path


def _write_lines(file, records):
    lines = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        for record in records
    )
    workshop.atomic_write(file, lines.encode("utf-8"))


def _read_plans():
    try:
        plans = json.loads(ROUTE_PLANS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(plans, dict) or any(not name.strip() or name != name.strip() for name in plans):
        raise ValueError("Invalid route plan names")
    return plans


def route_plan_names():
    return sorted(_read_plans(), key=str.casefold)


def _valid_route_key(key):
    return valid_child_name(key)


def _validate_plan(plan):
    if not isinstance(plan, dict) or not isinstance(plan.get("repeat"), bool):
        raise ValueError("Invalid route plan")
    queue = plan.get("queue")
    if not isinstance(queue, list) or not queue or not all(_valid_route_key(key) for key in queue):
        raise ValueError("Invalid route queue")


def load_route_plan(name):
    plan = _read_plans()[name]
    _validate_plan(plan)
    return plan["queue"], plan["repeat"]


def save_route_plan(name, queue, repeat, *, overwrite=False):
    """Return False when replacing an existing plan needs confirmation."""
    name = name.strip()
    if not name:
        raise ValueError("Missing route plan name")
    plan = {"queue": queue, "repeat": repeat}
    _validate_plan(plan)
    ROUTE_PLANS_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(ROUTE_PLANS_FILE) + ".lock")
    if not lock.tryLock(0):
        raise OSError(str(lock.error()))
    try:
        plans = _read_plans()
        if name in plans and not overwrite:
            return False
        plans[name] = plan
        _write_lines(ROUTE_PLANS_FILE, [plans])
        return True
    finally:
        lock.unlock()


def _ensure_meta(folder):
    target = folder / ROUTE_META_NAME
    if target.exists():
        return
    if workshop.managed(folder):
        raise FileNotFoundError(target)
    contents = DEFAULT_META.read_bytes()
    try:
        with target.open("xb") as stream:
            stream.write(contents)
    except FileExistsError:
        pass


class RouteStore:
    _lock = RLock()

    def __init__(self, directory=ROUTE_DIR):
        self.directory = Path(directory)

    def create(self, name, area, waypoint, origin, *, type_id, options=None):
        type_id = _type_id(type_id)
        options = _options({} if options is None else options)
        if not name.strip():
            raise ValueError("Missing route name")
        origin = _origin(area, waypoint, origin)
        key = str(uuid4())
        # Windows creates TemporaryDirectory with an owner-only ACL. A normal directory
        # inherits user_data permissions, so Explorer can copy a route recorded under UAC.
        folder = self.directory / key
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            folder.mkdir()
            try:
                _ensure_meta(folder)
                _write_lines(folder / "route.json", [{"version": ROUTE_VERSION, "type": type_id, "name": name.strip(),
                                                      "area": area.id, "waypoint": waypoint.id,
                                                      "origin": origin, "options": options}])
            except BaseException:
                (folder / ROUTE_META_NAME).unlink(missing_ok=True)
                folder.rmdir()
                raise
        return self.load(key)

    def _folder(self, key):
        return plain_child(self.directory, key)

    def load(self, key):
        # Accept renamed directories when a user copies a route between installations.
        folder = self._folder(key)
        with self._lock:
            data = json.loads((folder / "route.json").read_text(encoding="utf-8"))
            version = data.get("version") if isinstance(data, dict) else None
            if type(version) is not int or version != ROUTE_VERSION:
                raise ValueError(f"Unsupported route version {version!r} in {key}, expected {ROUTE_VERSION}")
            if (data.keys() != {"version", "type", "name", "area", "waypoint", "origin", "options"}
                    or not isinstance(data["name"], str) or not data["name"].strip()
                    or type(data["area"]) is not int or type(data["waypoint"]) is not int):
                raise ValueError(f"Invalid route manifest in {key}")
            type_id = _type_id(data["type"])
            options = _options(data["options"])
            area = map_catalog()[data["area"]]
            waypoint = area.waypoint(data["waypoint"])
            origin = _origin(area, waypoint, data["origin"])
            # Read only headers in the editor. Playback validates observations and continuity.
            points = []
            files = sorted(folder.glob("*.jsonl"), key=lambda p: int(p.stem))
            for i, file in enumerate(files, 1):
                if file.name != f"{i:04}.jsonl":
                    raise ValueError(f"Missing route segment {i}")
                with file.open(encoding="utf-8") as stream:
                    start, end = _read_header(stream)
                if i == 1:
                    origin = _origin(area, waypoint, start)
                points.append(end)
            _ensure_meta(folder)
            return Route(folder, data["name"], area.id, waypoint.id, origin, type_id, tuple(points), options)

    def folders(self):
        with self._lock:
            return sorted(file.parent.name for file in self.directory.glob("*/route.json"))

    def set_type(self, route: Route, type_id: str) -> Route:
        """Switch behavior without rewriting recordings or discarding custom options."""
        type_id = _type_id(type_id)
        with workshop.editing(route.directory), self._lock:
            current = self.load(route.directory.name)
            if current != route:
                raise ValueError("Route changed while editing")
            if current.type_id == type_id:
                return current
            manifest = current.directory / "route.json"
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["type"] = type_id
            _write_lines(manifest, [data])
            return replace(current, type_id=type_id)

    def delete(self, key):
        with self._lock:
            root = self.directory.resolve(strict=True)
            folder = self._folder(key).resolve(strict=True)
            if folder.parent != root or folder != root / key or not (folder / "route.json").is_file():
                raise ValueError("Invalid route directory")
            if workshop.managed(folder):
                raise workshop.error(workshop.UNINSTALL)
            # Move the whole folder in one operation, including recordings copied from another installation.
            directory = QFile(str(folder))
            if not directory.moveToTrash():
                raise OSError(directory.errorString())

    def save_segment(self, route, index, path, *, options=None):
        with workshop.editing(route.directory), self._lock:
            current = self.load(route.directory.name)
            if current != route or not 0 <= index <= len(current.points):
                raise ValueError("Route changed during recording")
            if len(path) < 2:
                raise ValueError("Missing route observations")
            start, end = _xz(path[0].xz), _xz(path[-1].xz)
            if not current.can_start(index, start):
                raise ValueError("Recording does not connect to the route origin")
            if index + 1 < len(current.points):
                with (current.directory / f"{index + 2:04}.jsonl").open(encoding="utf-8") as stream:
                    following, _ = _read_header(stream)
                if math.dist(end, following) > POINT_RADIUS:
                    raise DisconnectedSegment("Recording does not connect to the next segment")
            if options is None:
                options = current.points[index].options if index < len(current.points) else {}
            point = RoutePoint(end, _options(options))
            _write_lines(current.directory / f"{index + 1:04}.jsonl",
                         chain([{"start": start, "end": end, "options": options}], (p.dump() for p in path)))
            points = (*current.points[:index], point, *current.points[index + 1:])
            return replace(current, origin=start if index == 0 else current.origin, points=points)


route_store = RouteStore()
