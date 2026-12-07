"""Unit tests: XML-ът не противоречи сам на себе си и не лъже календара.

Одит 2026-07-23, точка 8 — три дефекта в изхода към MS Project:

1. Milestone получаваше `PT8H0M0S` И `<Milestone>1</Milestone>` едновременно.
   Milestone е точка във времето — не може да трае 8 часа.

2. ВСЯКА задача получаваше `ConstraintType=2` (Must Start On).  Това пази
   датите, но прави зависимостите декоративни: MS Project не може да
   пренареди графика, а рапортува конфликти.

3. Датите се смятаха с `timedelta(days=...)` (КАЛЕНДАРНИ дни), докато
   продължителността е в РАБОТНИ часове.  При 5-дневен календар двете се
   разминават около уикендите и Project премества задачите при отваряне.

FAILURE означава: файлът, който получава възложителят, се преправя сам при
отваряне или съдържа вътрешно противоречиви данни.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.export_xml import _working_day_to_date, export_to_mspdi_xml  # noqa: E402

NS = "{http://schemas.microsoft.com/project}"


def _tasks(xml: str) -> list[ET.Element]:
    root = ET.fromstring(xml)
    return [t for t in root.iter(f"{NS}Task")
            if (t.findtext(f"{NS}UID") or "") != "0"]


def _xml(schedule, **kw) -> str:
    out = export_to_mspdi_xml(schedule, "Тест", kw.pop("start", "2026-08-03"), **kw)
    return out.decode() if isinstance(out, bytes) else str(out)


MILESTONE = {"id": "M", "name": "ФИНАЛ", "duration": 0, "start_day": 5,
             "end_day": 5, "dependencies": []}
NORMAL = {"id": "A", "name": "Изкоп", "duration": 10, "start_day": 1,
          "end_day": 10, "dependencies": []}


# ===================================================================
# 1. Milestone
# ===================================================================

def test_milestone_has_zero_duration():
    task = _tasks(_xml([MILESTONE]))[0]
    assert task.findtext(f"{NS}Duration") == "PT0H0M0S"


def test_milestone_is_flagged():
    task = _tasks(_xml([MILESTONE]))[0]
    assert task.findtext(f"{NS}Milestone") == "1"


def test_milestone_is_not_self_contradictory():
    """Ядрото: 8 часа + Milestone=1 едновременно е невъзможно състояние."""
    task = _tasks(_xml([MILESTONE]))[0]
    duration = task.findtext(f"{NS}Duration")
    flagged = task.findtext(f"{NS}Milestone") == "1"
    assert not (flagged and duration != "PT0H0M0S")


def test_normal_task_keeps_eight_hours_per_day():
    task = _tasks(_xml([NORMAL]))[0]
    assert task.findtext(f"{NS}Duration") == "PT80H0M0S"
    assert task.findtext(f"{NS}Milestone") == "0"


def test_one_day_task_is_not_a_milestone():
    one = dict(NORMAL, duration=1, end_day=1)
    task = _tasks(_xml([one]))[0]
    assert task.findtext(f"{NS}Duration") == "PT8H0M0S"
    assert task.findtext(f"{NS}Milestone") == "0"


# ===================================================================
# 2. Constraint mode
# ===================================================================

def test_milestones_mode_is_the_default():
    """СМЯНА НА ДОГОВОРА (съпоставка с еталон, 2026-08-06).

    Дотук всяка задача излизаше с ConstraintType=2 (Must Start On) — всичките
    204 в реалния прогон.  В човешкия еталон НИТО ЕДНА от 610 няма constraint.
    Закованото начало прави зависимостите декоративни: MS Project получава
    готови дати и не може да пренареди графика при промяна.

    Причината закова да е по подразбиране (урок #19) беше синхрон с PDF-а,
    който получава същият възложител.  PDF график вече не се доставя —
    deliverable-ът е XML→MS Project, тоест планирането трябва да е живо.
    """
    task = _tasks(_xml([NORMAL]))[0]
    assert task.findtext(f"{NS}ConstraintType") == "0"      # As Soon As Possible
    assert task.findtext(f"{NS}ConstraintDate") is None


def test_pinned_mode_still_available():
    """Старото поведение остава достъпно явно — не е изтрито, а вече не е default."""
    task = _tasks(_xml([NORMAL], constraint_mode="pinned"))[0]
    assert task.findtext(f"{NS}ConstraintType") == "2"
    assert task.findtext(f"{NS}ConstraintDate")


def test_contractual_milestone_gets_deadline_not_pin():
    """Constraints САМО по договорни дати — и то като Deadline, не като закова.

    Deadline дава на MS Project отрицателен резерв при закъснение, без да
    зазижда мрежата.
    """
    milestone = {"id": "MS", "name": "Приемане", "duration": 0, "start_day": 30,
                 "end_day": 30, "milestone": True, "contractual": True,
                 "contract_date": "2026-09-01", "dependencies": []}
    task = _tasks(_xml([NORMAL, milestone]))[1]

    assert task.findtext(f"{NS}Deadline") == "2026-09-01T17:00:00"
    assert task.findtext(f"{NS}ConstraintType") == "7"      # Finish No Later Than


def test_non_contractual_milestone_stays_unconstrained():
    milestone = {"id": "MS", "name": "Край участък", "duration": 0,
                 "start_day": 30, "end_day": 30, "milestone": True,
                 "dependencies": []}
    task = _tasks(_xml([NORMAL, milestone]))[1]

    assert task.findtext(f"{NS}ConstraintType") == "0"
    assert task.findtext(f"{NS}Deadline") is None


def test_flexible_mode_lets_msproject_schedule():
    task = _tasks(_xml([NORMAL], constraint_mode="flexible"))[0]
    assert task.findtext(f"{NS}ConstraintType") == "0"   # As Soon As Possible


def test_flexible_mode_sets_no_constraint_date():
    """Закована дата при ASAP е противоречие."""
    task = _tasks(_xml([NORMAL], constraint_mode="flexible"))[0]
    assert task.findtext(f"{NS}ConstraintDate") is None


def test_all_modes_stay_auto_scheduled():
    """Урок #19: Manual=0 — без пин икони в Task Mode колоната."""
    for mode in ("milestones", "pinned", "flexible"):
        task = _tasks(_xml([NORMAL], constraint_mode=mode))[0]
        assert task.findtext(f"{NS}Manual") == "0"


def test_flexible_mode_keeps_dependencies():
    schedule = [NORMAL, {"id": "B", "name": "Полагане", "duration": 5,
                         "start_day": 11, "end_day": 15, "dependencies": ["A"]}]
    xml = _xml(schedule, constraint_mode="flexible")
    assert len(re.findall(r"<PredecessorUID>", xml)) == 1


# ===================================================================
# 3. Календарна аритметика
# ===================================================================

from datetime import datetime  # noqa: E402


def test_seven_day_calendar_counts_every_day():
    start = datetime(2026, 8, 3)                 # понеделник
    assert _working_day_to_date(start, 1, "7-day") == start
    assert _working_day_to_date(start, 7, "7-day") == datetime(2026, 8, 9)


def test_five_day_calendar_skips_the_weekend():
    start = datetime(2026, 8, 3)                 # понеделник
    # работен ден 5 = петък 7-ми; ден 6 = понеделник 10-ти, не събота 8-ми
    assert _working_day_to_date(start, 5, "5-day") == datetime(2026, 8, 7)
    assert _working_day_to_date(start, 6, "5-day") == datetime(2026, 8, 10)


def test_five_day_calendar_over_two_weeks():
    start = datetime(2026, 8, 3)
    assert _working_day_to_date(start, 11, "5-day") == datetime(2026, 8, 17)


def test_five_day_calendar_handles_weekend_project_start():
    """Проект, започващ в събота, стартира от следващия работен ден."""
    saturday = datetime(2026, 8, 8)
    assert _working_day_to_date(saturday, 1, "5-day") == datetime(2026, 8, 10)


def test_day_zero_is_the_day_before_the_term_starts():
    """Ден 0 е ЗАКОНЕН индекс, не боклук на входа.

    При инженеринг срокът за проектиране тече „от датата, СЛЕДВАЩА“ датата на
    получаване на възлагателното писмо.  Тоест писмото е нулева точка и стои
    един ден ПРЕДИ ден 1.  Докато ден 0 се клампаше до ден 1, писмото лягаше
    върху първия работен ден и графикът губеше един ден в самото начало
    (Лом, 10.09.2026).
    """
    start = datetime(2026, 8, 3)
    assert _working_day_to_date(start, 0, "7-day") == datetime(2026, 8, 2)


def test_negative_day_index_is_still_clamped():
    """Отрицателен индекс си остава невалиден вход и се клампа до ден 0."""
    start = datetime(2026, 8, 3)
    assert _working_day_to_date(start, -5, "7-day") == datetime(2026, 8, 2)


def test_five_day_export_does_not_place_tasks_on_weekends():
    """Регресия: с календарни дни задачите падаха в събота и неделя."""
    schedule = [{"id": f"T{i}", "name": f"Задача {i}", "duration": 1,
                 "start_day": i, "end_day": i, "dependencies": []}
                for i in range(1, 11)]
    xml = _xml(schedule, calendar_type="5-day", start="2026-08-03")

    for task in _tasks(xml):
        start_text = task.findtext(f"{NS}Start") or ""
        day = datetime.strptime(start_text[:10], "%Y-%m-%d")
        assert day.weekday() < 5, f"{task.findtext(f'{NS}Name')} е в почивен ден"


def test_seven_day_export_is_unchanged():
    """7-дневният режим е по подразбиране и не бива да се променя."""
    xml = _xml([NORMAL], calendar_type="7-day", start="2026-08-03")
    task = _tasks(xml)[0]
    assert (task.findtext(f"{NS}Start") or "").startswith("2026-08-03")


def test_duration_format_still_days():
    """Урок #19 — не бива да се губи при тези промени."""
    assert "<DurationFormat>5</DurationFormat>" in _xml([NORMAL])


# ===================================================================
# Зависимости при ЦЕЛОЧИСЛЕНИ ID-та (реален DeepSeek изход, 2026-08)
# ===================================================================

def test_dependencies_survive_integer_task_ids():
    """Регресия: при int ID-та (DeepSeek ги генерира числови) зависимостите
    тихо се ИЗПУСКАХА от MS Project XML — uid_map се пълнеше с int ключ, а
    търсенето беше str(dep). Сега и двете са нормализирани към str."""
    schedule = [
        {"id": 1, "name": "Полагане DN300 PP", "duration": 9, "start_day": 1,
         "dependencies": []},
        {"id": 2, "name": "Засипване", "duration": 4, "start_day": 10,
         "dependencies": [1]},
        {"id": 3, "name": "Финал", "duration": 0, "start_day": 20,
         "milestone": True, "dependencies": [2]},
    ]
    xml = _xml(schedule)
    links = [e for e in ET.fromstring(xml).iter(f"{NS}PredecessorLink")]
    assert len(links) == 2, "зависимостите трябва да оцелеят при int ID-та"
    puids = {l.findtext(f"{NS}PredecessorUID") for l in links}
    assert puids == {"1", "2"}


# ===================================================================
# Одит 2026-08: дробна продължителност, milestone Start=Finish, int parent
# ===================================================================

def _g(el, tag):
    x = el.find(f"{NS}{tag}")
    return x.text if x is not None else None


def test_fractional_duration_ceils_to_whole_days_consistently():
    """Договор (одит v28 т.1): дробна дурация → цели работни дни.  1.5д → 2д:
    Duration=PT16H и Finish обхваща 2 дни → Start/Finish/Duration съвпадат
    (старият PT12.0H даваше 8ч span vs 12ч Duration, round-trip 1.5→2)."""
    xml = _xml([{"id": 1, "name": "半", "duration": 1.5, "start_day": 1,
                 "dependencies": []}])
    t = _tasks(xml)[-1]
    assert _g(t, "Duration") == "PT16H0M0S"
    assert ".0" not in _g(t, "Duration")
    # Start ден 1, Finish ден 2 → 2 работни дни, консистентно с PT16H.
    assert _g(t, "Start")[:10] != _g(t, "Finish")[:10]


def test_outline_hierarchy_is_order_independent():
    """Дете ПРЕДИ родител в списъка → йерархията пак е коректна (одит v28 т.2):
    дете Level=2 Num=1.1, родител Level=1 Num=1, без дублирани номера."""
    xml = _xml([
        {"id": 2, "name": "Дете", "duration": 5, "start_day": 1, "parent_id": 1,
         "dependencies": []},
        {"id": 1, "name": "Родител", "duration": 10, "start_day": 1, "dependencies": []},
    ])
    ch = next(t for t in _tasks(xml) if _g(t, "Name") == "Дете")
    par = next(t for t in _tasks(xml) if _g(t, "Name") == "Родител")
    assert _g(ch, "OutlineLevel") == "2" and _g(ch, "OutlineNumber") == "1.1"
    assert _g(par, "OutlineLevel") == "1" and _g(par, "OutlineNumber") == "1"


def test_milestone_start_equals_finish():
    """Milestone е точка → Start == Finish (одит т.6)."""
    xml = _xml([{"id": 1, "name": "M", "duration": 0, "start_day": 5,
                 "milestone": True, "dependencies": []}])
    t = _tasks(xml)[-1]
    assert _g(t, "Start") == _g(t, "Finish")


def test_outline_hierarchy_survives_integer_parent_id():
    """Числов parent_id → OutlineNumber '1.1' (не '1'), йерархията се пази (т.3)."""
    xml = _xml([
        {"id": 1, "name": "Родител", "duration": 10, "start_day": 1, "dependencies": []},
        {"id": 2, "name": "Дете", "duration": 5, "start_day": 1, "parent_id": 1,
         "dependencies": []},
    ])
    child = next(t for t in _tasks(xml) if _g(t, "Name") == "Дете")
    assert _g(child, "OutlineNumber") == "1.1"


def test_project_finishdate_matches_last_task_finish_5day():
    """Одит 2026-08: Project FinishDate ползваше календарен timedelta, а
    задачите — работния календар → header свършваше преди последната задача.
    Сега съвпадат (петък старт, 2 работни дни, 5-дневен календар)."""
    xml = _xml([{"id": 1, "name": "T", "duration": 2, "start_day": 1,
                 "dependencies": []}], start="2026-08-07", calendar_type="5-day")
    root = ET.fromstring(xml)
    pf = root.findtext(f"{NS}FinishDate")
    task = _tasks(xml)[-1]
    assert pf[:10] == _g(task, "Finish")[:10]


def test_project_finishdate_covers_nested_sub_activities():
    """Одит 2026-08: FinishDate игнорираше вложените sub_activities.  Дете,
    което свършва по-късно от родителя, трябва да е в обхвата на header-а."""
    sched = [{"id": 1, "name": "Родител", "duration": 2, "start_day": 1,
              "sub_activities": [{"id": 2, "name": "Дете", "duration": 2,
                                  "start_day": 10, "end_day": 11}]}]
    root = ET.fromstring(_xml(sched, calendar_type="7-day"))
    pf = root.findtext(f"{NS}FinishDate")[:10]
    finishes = [_g(t, "Finish")[:10] for t in _tasks(_xml(sched, calendar_type="7-day"))
                if _g(t, "Finish")]
    assert pf >= max(finishes)


# ===================================================================
# WBS: обобщаващи задачи през `parent_id` (2026-08-06)
# ===================================================================

def test_parent_id_marks_summary_not_milestone():
    """WBS родителят е обобщаваща ЛЕНТА, не ромбче.

    Регресия, хваната чак в експортирания XML: `_flatten_schedule` слага
    `_has_children` само за вложени `sub_activities`, а новият WBS слой строи
    ПЛОСКА йерархия през `parent_id` (както е и в еталонния график).  Затова
    всичките 7 обобщаващи излизаха със Summary=0 и — понеже са с нулева
    продължителност — MS Project ги показваше като milestone-и.
    """
    schedule = [
        {"id": "WBS", "name": "СТРОИТЕЛСТВО", "duration": 0, "start_day": 1,
         "dependencies": []},
        {"id": "A", "name": "Изкоп", "duration": 5, "start_day": 1,
         "parent_id": "WBS", "dependencies": []},
    ]
    tasks = _tasks(_xml(schedule))
    by_name = {t.findtext(f"{NS}Name"): t for t in tasks}

    parent = by_name["СТРОИТЕЛСТВО"]
    assert parent.findtext(f"{NS}Summary") == "1"
    assert parent.findtext(f"{NS}Milestone") == "0"
    assert by_name["Изкоп"].findtext(f"{NS}Summary") == "0"


def test_summary_task_gets_no_resource_assignment():
    """Ресурс на обобщаващата би броил часовете двойно — веднъж и на детето."""
    schedule = [
        {"id": "WBS", "name": "СТРОИТЕЛСТВО", "duration": 0, "start_day": 1,
         "team": "Екип 1", "dependencies": []},
        {"id": "A", "name": "Изкоп", "duration": 5, "start_day": 1,
         "parent_id": "WBS", "team": "Екип 1", "dependencies": []},
    ]
    root = ET.fromstring(_xml(schedule))
    assignments = root.findall(f".//{NS}Assignment")

    assert len(assignments) == 1, "само работната задача получава ресурс"


def test_real_milestone_still_exports_as_milestone():
    """Поправката не бива да отнеме milestone-а на реалните точки."""
    schedule = [
        {"id": "MS", "name": "ФИНАЛ: Приемане", "duration": 0, "start_day": 20,
         "milestone": True, "dependencies": []},
    ]
    task = _tasks(_xml(schedule))[0]

    assert task.findtext(f"{NS}Milestone") == "1"
    assert task.findtext(f"{NS}Summary") == "0"


# ===================================================================
# Roll-up дати на обобщаващите (одит 2026-08-07)
# ===================================================================

def test_summary_dates_span_their_children():
    """ОДИТ: всичките 26 обобщаващи бяха с грешни дати.

    „СТРОИТЕЛСТВО" приключваше на 01.06, докато негово дете течеше до 17.10.
    Обобщаващата има нулева продължителност, затова излизаше със
    Start = Finish = ден 1.  Тя не е работа, а СБОР.
    """
    schedule = [
        {"id": "WBS", "name": "СТРОИТЕЛСТВО", "duration": 0, "start_day": 1,
         "dependencies": [], "is_summary": True},
        {"id": "A", "name": "Изкоп", "duration": 5, "start_day": 1,
         "parent_id": "WBS", "dependencies": []},
        {"id": "B", "name": "Полагане", "duration": 10, "start_day": 20,
         "parent_id": "WBS", "dependencies": []},
    ]
    by_name = {t.findtext(f"{NS}Name"): t for t in _tasks(_xml(schedule, start="2026-06-01"))}

    parent = by_name["СТРОИТЕЛСТВО"]
    assert parent.findtext(f"{NS}Start")[:10] == "2026-06-01"     # с първото дете
    assert parent.findtext(f"{NS}Finish")[:10] == "2026-06-29"    # с последното


def test_rollup_is_recursive_through_three_levels():
    """Участък, отложен от изравняването, разтяга и фазата над него."""
    schedule = [
        {"id": "PHASE", "name": "СТРОИТЕЛСТВО", "duration": 0, "start_day": 1,
         "dependencies": [], "is_summary": True},
        {"id": "PKG", "name": "Участък", "duration": 0, "start_day": 1,
         "parent_id": "PHASE", "dependencies": [], "is_summary": True},
        {"id": "T", "name": "Полагане", "duration": 4, "start_day": 30,
         "parent_id": "PKG", "dependencies": []},
    ]
    by_name = {t.findtext(f"{NS}Name"): t for t in _tasks(_xml(schedule, start="2026-06-01"))}

    for name in ("Участък", "СТРОИТЕЛСТВО"):
        assert by_name[name].findtext(f"{NS}Start")[:10] == "2026-06-30"
        assert by_name[name].findtext(f"{NS}Finish")[:10] == "2026-07-03"


def test_leaf_task_dates_are_untouched_by_rollup():
    schedule = [{"id": "A", "name": "Изкоп", "duration": 5, "start_day": 3,
                 "dependencies": []}]
    task = _tasks(_xml(schedule, start="2026-06-01"))[0]

    assert task.findtext(f"{NS}Start")[:10] == "2026-06-03"
    assert task.findtext(f"{NS}Finish")[:10] == "2026-06-07"


def test_custom_field_ids_match_msproject():
    """Номерата на потребителските полета НЕ вървят през 3 след Number1.

    Сверени с `FieldNameToFieldConstant` на самия MS Project (11.09.2026).
    Кодът допускаше стъпка 3 навсякъде; вярно е САМО за Text1–Text6 и
    Number1.  Заради грешните номера пространствените полета (улица, възли,
    пикетаж, запис) се пишеха в НЕСЪЩЕСТВУВАЩИ полета и MS Project ги
    пренебрегваше мълчаливо — дефект, видим само при отваряне на файла.
    """
    from src import export_xml as ex

    очаквани = {
        "FIELD_ID_TEXT1": "188743731", "FIELD_ID_TEXT2": "188743734",
        "FIELD_ID_TEXT3": "188743737", "FIELD_ID_TEXT4": "188743740",
        "FIELD_ID_TEXT5": "188743743", "FIELD_ID_TEXT6": "188743746",
        # оттук стъпката е 1, не 3
        "FIELD_ID_TEXT7": "188743747", "FIELD_ID_TEXT8": "188743748",
        "FIELD_ID_TEXT9": "188743749", "FIELD_ID_TEXT10": "188743750",
        "FIELD_ID_TEXT11": "188743997",
        "FIELD_ID_NUMBER1": "188743767", "FIELD_ID_NUMBER2": "188743768",
        "FIELD_ID_NUMBER3": "188743769", "FIELD_ID_NUMBER4": "188743770",
        "FIELD_ID_NUMBER5": "188743771", "FIELD_ID_NUMBER6": "188743982",
    }
    for име, стойност in очаквани.items():
        assert getattr(ex, име) == стойност, (
            f"{име} се е разминало с MS Project — полето ще се пише в нищото")


# ===================================================================
# Износът не бива да дърпа тежки библиотеки
# ===================================================================

#: Скриптът, който се пуска в ОТДЕЛЕН процес с блокирани тежки библиотеки.
#: Първо ДОКАЗВА блокера (нарочен `import pandas` трябва да бъде отхвърлен),
#: после строи XML с две свързани задачи, работен и материален ресурс, и
#: проверява ПОЛУЧЕНИЯ XML — не само липсата на изключение.
_ПРОБА_БЕЗ_ТЕЖКИ = r'''
import importlib.abc, sys, xml.etree.ElementTree as ET

ТЕЖКИ = {"pandas", "plotly", "streamlit", "anthropic", "openai",
         "numpy", "matplotlib"}


class Блокер(importlib.abc.MetaPathFinder):
    """`find_spec`, НЕ `find_module`: от Python 3.12 `find_module` на
    meta_path finder изобщо не се вика и блокерът е безполезен."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ТЕЖКИ:
            raise ImportError("BLOCKED_FOR_AUDIT:" + name)
        return None


sys.meta_path.insert(0, Блокер())

# 1. ДОКАЗАТЕЛСТВО ЗА БЛОКЕРА — без него тестът не значи нищо.
try:
    import pandas                                      # noqa: F401
    raise SystemExit("ПРОВАЛ: блокерът пусна pandas")
except ImportError as exc:
    if "BLOCKED_FOR_AUDIT:pandas" not in str(exc):
        raise SystemExit(f"ПРОВАЛ: pandas падна по друга причина: {exc}")

# 2. Истинска работа: две СВЪРЗАНИ задачи (упражнява парсването на
#    анотирана зависимост), работен ресурс с бройка и материал.
from src.export_xml import _DEPENDENCY_TYPE_MAP, export_to_mspdi_xml

график = [
    {"id": "A", "name": "Изкоп", "duration": 3, "start_day": 1, "end_day": 3,
     "resources": ["Общ работник"], "resource_units": {"Общ работник": 2.0}},
    {"id": "B", "name": "Основа", "duration": 2, "start_day": 6, "end_day": 7,
     "dependencies": ["A (SS+5)"], "resources": ["Общ работник"],
     "materials": ["Трошен камък за пътна основа"]},
]
данни = export_to_mspdi_xml(график, "проба", start_date="2026-10-01")
if not данни:
    raise SystemExit("ПРОВАЛ: износът върна нищо")

# 3. Проверява се СЪДЪРЖАНИЕТО на XML-а.
NS = "{http://schemas.microsoft.com/project}"
root = ET.fromstring(данни.decode("utf-8"))

връзки = root.iter(f"{NS}PredecessorLink")
първа = next(връзки, None)
if първа is None:
    raise SystemExit("ПРОВАЛ: зависимостта не е изнесена")
# Сверява се срещу СОБСТВЕНАТА карта на износителя: тук се доказва, че
# анотацията „(SS+5)" е РАЗПОЗНАТА, а не кой числов код е верният —
# семантиката на кодовете е отделен въпрос и не е предмет на този тест.
if първа.findtext(f"{NS}Type") != _DEPENDENCY_TYPE_MAP["SS"]:
    raise SystemExit("ПРОВАЛ: „SS“ не е разпознато — парсването на "
                     "зависимости е счупено")
if първа.findtext(f"{NS}LinkLag") != str(5 * 4800):
    raise SystemExit("ПРОВАЛ: лагът +5 не е изнесен")

ресурси = {r.findtext(f"{NS}Name"): r for r in root.iter(f"{NS}Resource")
           if r.findtext(f"{NS}Name")}
работен = ресурси.get("Общ работник")
материал = ресурси.get("Трошен камък за пътна основа")
if работен is None or материал is None:
    raise SystemExit(f"ПРОВАЛ: липсва ресурс: {sorted(ресурси)}")
if работен.findtext(f"{NS}Type") != "1":
    raise SystemExit("ПРОВАЛ: работният ресурс не е Type=1")
if материал.findtext(f"{NS}Type") != "0":
    raise SystemExit("ПРОВАЛ: материалът не е Type=0")
# MaxUnits идва от config/resource_capacity.json — упражнява четенето му.
if not работен.findtext(f"{NS}MaxUnits"):
    raise SystemExit("ПРОВАЛ: наличността не е прочетена от config")
if материал.findtext(f"{NS}MaxUnits") is not None:
    raise SystemExit("ПРОВАЛ: материалът не бива да носи MaxUnits")

print("OK")
'''


def _пусни_пробата(cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _ПРОБА_БЕЗ_ТЕЖКИ], cwd=str(cwd),
        capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_export_does_not_need_heavy_libraries():
    """Износът на XML работи при блокирани pandas, plotly, numpy и AI.

    `export_xml` взимаше `parse_dependency_token` и четенето на наличността от
    `schedule_builder`, който внася `pandas` на ниво модул — тоест износът на
    един файл дърпаше цялата аналитична верига и в чиста среда гърмеше.

    FAILURE означава: пакетът пак се е закачил за тежка зависимост и няма да
    тръгне при външен проверяващ.
    """
    изход = _пусни_пробата(Path(__file__).parent.parent)
    assert изход.returncode == 0 and "OK" in изход.stdout, (
        f"износът се закачи за тежка библиотека или изнесе грешен XML:\n"
        f"STDOUT: {изход.stdout[-600:]}\nSTDERR: {изход.stderr[-900:]}")


def test_the_blocker_itself_catches_a_re_coupled_export(tmp_path):
    """ОТРИЦАТЕЛНА КОНТРОЛА: върнатата зависимост ТРЯБВА да провали пробата.

    Без нея „минава при блокирани библиотеки" не значи нищо: старият вариант
    ползваше `find_module`, който от Python 3.12 изобщо не се вика, и същият
    тест минаваше и върху ДЕФЕКТНИЯ износител.

    FAILURE означава: проверката не може да открие закачане и следователно не
    доказва нищо.
    """
    корен = Path(__file__).parent.parent
    копие = tmp_path / "репо"
    shutil.copytree(корен / "src", копие / "src")
    shutil.copytree(корен / "config", копие / "config")

    # Връщаме тежката зависимост на ниво модул — точно дефектът, който беше.
    примитиви = копие / "src" / "schedule_primitives.py"
    редове = примитиви.read_text(encoding="utf-8").splitlines(keepends=True)
    # Вмъква се СЛЕД `from __future__ import annotations`: преди него е
    # SyntaxError, а тогава провалът идва от друго и не доказва нищо.
    място = next(i for i, ред in enumerate(редове)
                 if ред.startswith("from __future__")) + 1
    редове.insert(място, "import pandas as pd  # нарочно върнато\n")
    примитиви.write_text("".join(редове), encoding="utf-8")

    изход = _пусни_пробата(копие)
    assert изход.returncode != 0, (
        "пробата МИНА върху нарочно закачен износител — значи не проверява "
        f"нищо:\nSTDOUT: {изход.stdout[-400:]}")
    assert "BLOCKED_FOR_AUDIT:pandas" in (изход.stderr + изход.stdout), (
        f"провалът дойде от друго, не от блокера:\n{изход.stderr[-600:]}")
