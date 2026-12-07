"""Validate i18n catalogs: check all locales compile and have no empty msgstr.

Usage:
    python scripts/validate_all.py
"""
import sys
from pathlib import Path

try:
    import polib
except ImportError:
    print("polib not installed; run `uv sync --group dev` first")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from task_i18n_helper import compile_i18n  # noqa: E402

LOCALES = ["zh_CN", "zh_TW", "en_US", "es_ES", "ja_JP", "ko_KR"]

failed = False
for lang in LOCALES:
    path = f"i18n/{lang}/LC_MESSAGES/ok.po"
    try:
        po = polib.pofile(path)
    except Exception as e:
        print(f"  ❌ {lang}: cannot load {path}: {e}")
        failed = True
        continue
    empty = [e for e in po if not e.msgstr and e.msgid]
    if empty:
        failed = True
    print(f"  {'✅' if not empty else '❌'} {lang}: {len(po)} entries, {len(empty)} empty")

# 编译由 task_i18n_helper 统一负责，避免两处各写一份 .mo 生成逻辑。
try:
    compile_i18n(str(ROOT / "i18n"))
except Exception as e:
    print(f"  ❌ .mo compile failed: {e}")
    failed = True

if failed:
    sys.exit(1)
print("All locales OK")
