"""由本项目功能自行持久化的数据路径，均相对于安装目录。"""

from pathlib import Path

USER_DATA = Path("user_data")
CHAR_DIR = USER_DATA / "char"
COMBAT_DIR = USER_DATA / "combat"
ROUTE_DIR = USER_DATA / "route"
WORKSHOP_DIR = USER_DATA / "workshop"
ROUTE_META_NAME = "meta.py"
LEGACY_CHAR_DIR = USER_DATA / "chara"
ACCOUNT_OVERRIDES_FILE = USER_DATA / "configs" / "account_scoped_overrides.json"
ROUTE_PLANS_FILE = USER_DATA / "configs" / "route_plans.json"
REPORTS_DIR = USER_DATA / "reports"


def valid_child_name(key) -> bool:
    """A user-supplied directory name that cannot escape its parent."""
    return isinstance(key, str) and bool(key.strip()) and key not in (".", "..") and Path(key).name == key


def plain_child(parent: Path, key) -> Path:
    """Resolve one child directory of ``parent``, refusing links that redirect elsewhere."""
    if not valid_child_name(key):
        raise ValueError(f"Invalid directory name: {key!r}")
    folder = parent / key
    if folder.is_symlink() or folder.is_junction():
        raise ValueError(f"Invalid directory: {folder}")
    return folder
