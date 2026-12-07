"""Малките градивни неща на графика — БЕЗ тежки зависимости.

ЗАЩО СЪЩЕСТВУВА ТОЗИ МОДУЛ.  `export_xml` внасяше `parse_dependency_token` и
`_load_resource_capacity` от `schedule_builder`, а той внася `pandas` и
`gantt_chart` на ниво модул.  Тоест износът на един XML файл дърпаше цялата
аналитична и чертожна верига: в чиста среда пакетът за одитора гърмеше с
`ImportError: pandas`, без изобщо да смята или чертае нещо (одит 11.09.2026).

Тук стоят само функции, които четат текст и JSON.  Внасят се от `json`, `re`,
`logging` и `pathlib` — нищо повече.  Добавянето на `pandas` в изискванията
щеше да ПРИКРИЕ закачането, вместо да го премахне.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CAPACITY_PATH = (Path(__file__).resolve().parent.parent
                  / "config" / "resource_capacity.json")
_capacity_cache: dict[str, Any] | None = None

#: „V03 (SS+30)" / „К-1 [FS-2]" — идентификатор плюс незадължителни тип и лаг.
_DEP_ANNOT_RE = re.compile(
    r"^\s*(?P<id>.+?)\s*[\(\[]\s*"
    r"(?P<type>FS|SS|FF|SF)?\s*(?P<lag>[+-]\s*\d+)?\s*[\)\]]\s*$",
    re.IGNORECASE,
)


def load_resource_capacity() -> dict[str, Any]:
    """Наличният ресурс по вид — колко едновременни задачи може да поеме."""
    global _capacity_cache
    if _capacity_cache is None:
        try:
            _capacity_cache = json.loads(
                _CAPACITY_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("resource_capacity.json не се чете (%s): %s",
                           _CAPACITY_PATH, exc)
            _capacity_cache = {"default": 1, "capacity": {}}
    return _capacity_cache


def parse_dependency_token(raw: Any) -> tuple[str, str, int]:
    """Разбий низ-зависимост на (base_id, type, lag).

    „V03" → ("V03", "", 0);  „V03 (SS+30)" → ("V03", "SS", 30);
    „К-1 [FS-2]" → ("К-1", "FS", -2).  Без анотация типът/лагът са празни/0 и
    извикващият ползва своите подразбирания.
    """
    s = str(raw).strip()
    m = _DEP_ANNOT_RE.match(s)
    if not m:
        return s, "", 0
    base = m.group("id").strip()
    typ = (m.group("type") or "").upper()
    lag_raw = (m.group("lag") or "").replace(" ", "")
    lag = int(lag_raw) if lag_raw else 0
    return base, typ, lag
