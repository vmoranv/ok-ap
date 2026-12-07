"""Local combat plans. Only the selected plan is imported."""

import json
from contextlib import nullcontext
from inspect import isabstract, signature
from pathlib import Path
from types import MappingProxyType

from src.char import BASE_CHAR_NAME, normalize_binding_name
from src.char.base_char import BaseChar
from src.combat.base_scheduler import BaseScheduler
from src.combat.char_factory import CharFactory
from src.combat.meta import META
from src.core.local_meta import local_meta, meta_fields, meta_label
from src.core.user_data import COMBAT_DIR, plain_child
from src.image.team_portraits import SLOT_COUNT
from src.workshop.store import atomic_write


def validate_meta(meta: dict, factory: CharFactory):
    """Resolve exactly the same character identities for the settings page and the fight."""
    if not isinstance(meta, dict):
        raise TypeError("Combat metadata must be a dictionary")
    if missing := {"scheduler", "chars"} - meta.keys():
        raise ValueError(f"Missing combat metadata keys: {', '.join(sorted(missing))}")
    if "name" in meta and (not isinstance(meta["name"], str) or not meta["name"].strip()):
        raise ValueError("Combat plan name must be a non-empty string")
    meta = meta.copy()
    try:
        meta["chars"] = tuple(meta["chars"])
    except TypeError as exc:
        raise TypeError("Combat metadata 'chars' must be an iterable of character entries") from exc
    if len(meta["chars"]) != SLOT_COUNT:
        raise ValueError(f"Combat metadata requires exactly {SLOT_COUNT} character entries")
    overrides = {}
    for char in meta["chars"]:
        if char is None:
            continue
        if not isinstance(char, type) or not issubclass(char, BaseChar) or isabstract(char):
            raise TypeError("A combat character must be a concrete BaseChar subclass or None")
        if normalize_binding_name(char.__name__) == BASE_CHAR_NAME:
            raise ValueError("Use None for an unrestricted character")
        name = factory.name_for_behavior(char)
        if name in overrides:
            raise ValueError(f"Duplicate character in combat metadata: {name}")
        overrides[name] = char
    _validate_scheduler(meta["scheduler"])
    return meta, MappingProxyType(overrides)


def _validate_scheduler(factory):
    if not callable(factory):
        raise TypeError("scheduler must be a BaseScheduler class or factory")
    if isinstance(factory, type) and (not issubclass(factory, BaseScheduler) or isabstract(factory)):
        raise TypeError("scheduler must be a concrete BaseScheduler class")
    try:
        factory_signature = signature(factory)
    except (TypeError, ValueError):
        # Some extension types have no inspectable signature.
        return
    try:
        factory_signature.bind(object())
    except TypeError as exc:
        raise TypeError("scheduler factory must accept a Combat argument") from exc


def _plan_path(key: str) -> Path:
    path = plain_child(COMBAT_DIR, key) / "meta.py"
    if path.is_symlink():
        raise ValueError(f"Invalid combat plan path: {path}")
    return path


def plan_labels() -> dict[str, str]:
    result = {"": META["name"]}
    for path in sorted(COMBAT_DIR.glob("*/meta.py")):
        key = path.parent.name
        try:
            result[key] = meta_label(meta_fields(_plan_path(key)), key)
        except (OSError, SyntaxError, ValueError):
            # Keep a broken plan selectable so the page can show its error.
            result[key] = key
    return result


def selected_plan() -> str:
    selection = COMBAT_DIR / "selected.json"
    try:
        data = json.loads(selection.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    if not isinstance(data, dict) or not isinstance(data.get("plan"), str):
        raise ValueError(f"Invalid combat selection: {selection}")
    key = data["plan"]
    # Older selections stored the generated default folder by name. A real user folder still wins.
    if key == "default" and not (COMBAT_DIR / key).exists():
        return ""
    return key


def select_plan(key: str):
    if key:
        path = _plan_path(key)
        if not path.is_file():
            raise FileNotFoundError(path)
    COMBAT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(COMBAT_DIR / "selected.json", json.dumps({"plan": key}, ensure_ascii=False).encode("utf-8"))


def load_plan(key: str):
    return local_meta(_plan_path(key)) if key else nullcontext(META)
