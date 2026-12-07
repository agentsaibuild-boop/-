"""Регистър на тръжните изисквания — гейт срещу пропуски по документацията.

ЗАЩО: тръжният график е друг жанр от договорния — по него ОТСТРАНЯВАТ.
Досега кодът проверяваше графика срещу количествата (Σ = КСС) и срещу
нормите, но нищо не проверяваше графика срещу ИЗИСКВАНИЯТА на конкретния
търг.  Всичките наблюдавани провали са от този вид:

  * Тръстеник — Част IV искаше дейностите „по етапи"; етапи нямаше.
    Инженерът върна графика с двайсет забележки, първата беше тази.
  * Тръстеник — спецификацията цитира Наредба № РД-02-20-8: изпитване
    СЛЕД обратната засипка.  Графикът изпитваше преди нея.
  * Кнежа — дните за неблагоприятни атмосферни условия са изрично
    основание за отстраняване, ако липсват като редове.
  * Попица — клаузата за удължаване на срока стоеше в проекта на
    договор, тоест в документ, който едва не остана непрочетен.

Три отделни неща, които трябва да съвпаднат:

  1. ОБХВАТ — прочетена ли е цялата документация (`tender_intake`).
  2. ИЗИСКВАНЕ — поставя ли ТОЗИ търг тази точка (търси се в текста).
  3. ИЗПЪЛНЕНИЕ — покрива ли я произведеният график.

Правилото, което държи трите заедно: **изискване, ненамерено в
документацията, не е доказано отсъстващо, ако документацията не е
прочетена цялата.**  При непълен обхват всяко „не се изисква" става
„НЕПРОВЕРИМО" и блокира.  Иначе гейтът щеше да е най-спокоен точно
когато чете най-малко.

Всичко тук е детерминистично: нула токени, повторяемо, може да върви във
`tools/offline_dry_run.py`.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.tender_intake import IntakeReport

logger = logging.getLogger(__name__)

_CHECKLIST_PATH = Path(__file__).resolve().parent.parent / "config" / "tender_checklist.json"

# Присъди
ПОКРИТО = "ПОКРИТО"
НАРУШЕНО = "НАРУШЕНО"
НЕ_СЕ_ИЗИСКВА = "НЕ СЕ ИЗИСКВА"
НЕПРОВЕРИМО = "НЕПРОВЕРИМО"
ЗА_ОТГОВОР = "ЗА ОТГОВОР"

БЛОКИРА = "БЛОКИРА"
ПРЕДУПРЕЖДАВА = "ПРЕДУПРЕЖДАВА"

# Латински двойници на кирилски букви.  ОБРАТНАТА посока на
# `duration_calculator.normalize_homoglyphs`: там се тръгва към латиница, за
# да се хване „PE100RC"; тук се тръгва към кирилица, за да се хване
# българска фраза, в която OCR е сложил латинско „К" или „с".
# Виж `homoglyphs-in-tender-text`: една трета от водните клонове се губеха
# мълчаливо заради точно това.
_LAT_TO_CYR = str.maketrans({
    "a": "а", "b": "в", "c": "с", "e": "е", "h": "н", "k": "к", "m": "м",
    "o": "о", "p": "р", "t": "т", "x": "х", "y": "у", "i": "и",
})

_WS_RE = re.compile(r"\s+")


def fold(text: str) -> str:
    """Приведи текст за сравнение: малки букви, слети интервали, без двойници.

    Търсенето на фраза в тръжен документ се проваля по три банални начина —
    главни букви, пренесен ред насред фразата и латинска буква от OCR.
    Всичките се махат тук, на едно място.
    """
    if not text:
        return ""
    return _WS_RE.sub(" ", text.lower().translate(_LAT_TO_CYR)).strip()


def load_checklist(path: str | Path | None = None) -> dict:
    """Зареди регистъра.  При липса/повреда — празен регистър и ясна причина."""
    p = Path(path) if path else _CHECKLIST_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Регистърът на изискванията не се чете (%s): %s", p, exc)
        return {"items": [], "error": str(exc)}
    if not isinstance(data.get("items"), list):
        return {"items": [], "error": "регистърът няма списък 'items'"}
    return data


# ---------------------------------------------------------------------------
# 2. ИЗИСКВАНЕ — поставя ли търгът тази точка
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Citation:
    """Къде точно в документацията стои изискването."""

    document: str
    line: str
    pattern: str

    def short(self, width: int = 160) -> str:
        text = self.line if len(self.line) <= width else self.line[: width - 1] + "…"
        return f"{self.document}: „{text}“"


def find_in_documents(all_text: str, patterns: Iterable[str]) -> Citation | None:
    """Търси фраза в целия документен текст и върни ДОСЛОВНИЯ ред.

    `all_text` идва от `FileManager.get_all_text()` и носи заглавия от вида
    `=== име_на_файл ===`.  Връщаме и файла, за да може човек да отвори
    първоизточника — цитат без адрес не е проверим.
    """
    if not all_text:
        return None

    folded_patterns = [(p, fold(p)) for p in patterns if p]
    document = "(без име)"

    for raw_line in all_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("===") and stripped.endswith("==="):
            document = stripped.strip("= ").strip() or document
            continue
        if not stripped:
            continue
        folded_line = fold(stripped)
        for original, needle in folded_patterns:
            if needle and needle in folded_line:
                return Citation(document, stripped, original)

    return None


# ---------------------------------------------------------------------------
# 3. ИЗПЪЛНЕНИЕ — покрива ли я графикът
# ---------------------------------------------------------------------------

def _leaves(tasks: Iterable[dict]) -> list[dict]:
    """Задачите-листа: тези, които не са родител на друга."""
    tasks = [t for t in tasks if isinstance(t, dict)]
    parents = {str(t.get("parent_id")) for t in tasks if t.get("parent_id")}
    return [t for t in tasks if str(t.get("id")) not in parents]


def _task_text(task: dict) -> str:
    parts = (
        task.get("name"), task.get("chain_step_name"), task.get("description"),
        task.get("notes"), task.get("comment"),
    )
    return fold(" ".join(str(p) for p in parts if p))


def _matches_schedule(tasks: list[dict], patterns: Iterable[str]) -> list[str]:
    """Имената на задачите, които съвпадат с някой от образците."""
    needles = [fold(p) for p in patterns if p]
    hits: list[str] = []
    for task in tasks:
        text = _task_text(task)
        if any(n and n in text for n in needles):
            hits.append(str(task.get("name", task.get("id", "?"))))
    return hits


def _day(task: dict, *keys: str) -> int | None:
    for key in keys:
        value = task.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return None


def _structural(check: str, tasks: list[dict]) -> tuple[bool, str]:
    """Структурните проверки — тези, които не са търсене на дума.

    Връща (изпълнено, обяснение).  Обяснението излиза пред потребителя и
    затова носи ЧИСЛА, не оценка.
    """
    leaves = _leaves(tasks)
    if not leaves:
        return False, "графикът няма задачи-листа"

    # Непрекъснатите задължения (надзор, ЗБУТ, доставка) нямат бригада и
    # не бива да се броят за „дейност без ресурс" — виж
    # `resources-belong-to-the-operation`.
    работни = [
        t for t in leaves
        if not t.get("milestone") and not t.get("is_milestone")
        and not t.get("spans_construction")
    ]

    if check == "resources_on_every_task":
        без = [t for t in работни if not (t.get("resources") or t.get("crew"))]
        if без:
            примери = ", ".join(str(t.get("name", t.get("id"))) for t in без[:3])
            return False, f"{len(без)} от {len(работни)} дейности са без ресурс (напр. {примери})"
        return True, f"всичките {len(работни)} дейности носят ресурс"

    if check == "every_leaf_has_dates":
        без = [
            t for t in leaves
            if _day(t, "start_day", "start") is None or _day(t, "end_day", "end") is None
        ]
        if без:
            примери = ", ".join(str(t.get("name", t.get("id"))) for t in без[:3])
            return False, f"{len(без)} дейности без начало/край (напр. {примери})"
        return True, f"всичките {len(leaves)} дейности имат начало и край"

    if check == "dependencies_present":
        свързани = [t for t in работни if t.get("dependencies")]
        # Първата задача във всяка верига законно няма предшественик; праг
        # от половината лови „подредени във времето редове без мрежа“.
        if len(свързани) * 2 < len(работни):
            return False, (
                f"само {len(свързани)} от {len(работни)} дейности имат "
                "предшественик — това е подреждане във времето, не мрежа"
            )
        return True, f"{len(свързани)} от {len(работни)} дейности са обвързани"

    if check == "stages_present":
        етапи = [
            t for t in tasks
            if isinstance(t, dict) and re.search(r"\bетап\b", fold(str(t.get("name", ""))))
        ]
        if not етапи:
            return False, "в графика няма нито един ред „ЕТАП“"
        return True, f"{len(етапи)} етапа"

    return False, f"непозната структурна проверка '{check}'"


def _order(check: dict, tasks: list[dict]) -> tuple[bool, str]:
    """Технологичен ред: групата `first` завършва преди `then` да започне.

    Сравнението е ВЪТРЕ в участъка (`parent_id` / `spatial_segment_id`), не
    глобално: изпитването на една улица няма нищо общо със засипката на
    друга, а глобалната проверка щеше да гърми на всеки нормален график.
    """
    first_pat = [fold(p) for p in check.get("first", [])]
    then_pat = [fold(p) for p in check.get("then", [])]
    if not first_pat or not then_pat:
        return True, "непълна дефиниция на реда — пропусната"

    групи: dict[str, list[dict]] = {}
    for task in _leaves(tasks):
        key = str(task.get("parent_id") or task.get("spatial_segment_id") or "")
        групи.setdefault(key, []).append(task)

    нарушения: list[str] = []
    проверени = 0

    for key, група in групи.items():
        първи = [t for t in група if any(p and p in _task_text(t) for p in first_pat)]
        втори = [t for t in група if any(p and p in _task_text(t) for p in then_pat)]
        if not първи or not втори:
            continue
        проверени += 1

        краища = [d for d in (_day(t, "end_day", "end") for t in първи) if d is not None]
        начала = [d for d in (_day(t, "start_day", "start") for t in втори) if d is not None]
        if not краища or not начала:
            continue

        if max(краища) > min(начала):
            нарушения.append(
                f"{key or '(без участък)'}: „{first_pat[0]}“ свършва на ден "
                f"{max(краища)}, а „{then_pat[0]}“ започва на ден {min(начала)}"
            )

    if нарушения:
        return False, "; ".join(нарушения[:3]) + (
            f" (и още {len(нарушения) - 3})" if len(нарушения) > 3 else ""
        )
    if проверени:
        return True, f"редът е спазен в {проверени} участъка"

    # Нито един участък не носи ДВЕТЕ стъпки.  Две много различни причини:
    #
    #  а) стъпката липсва в графика изобщо → нарушение;
    #  б) стъпката е ЕДНОКРАТНА за цялото трасе — изпитване, дезинфекция и
    #     присъединяване се правят веднъж, когато трасето е обявено за едно
    #     (виж `single-route-one-off-work`).  Тогава тя законно стои извън
    #     всеки участък и сравнението е глобално: еднократната стъпка идва
    #     след ПОСЛЕДНАТА своя предпоставка.
    #
    # Без това разграничение гейтът вдига фалшива тревога на нормален
    # едно-трасов график — а фалшивата тревога учи човека да ползва
    # отмяната, тоест изяжда сама себе си.
    листа = _leaves(tasks)
    всички_първи = [t for t in листа if any(p and p in _task_text(t) for p in first_pat)]
    всички_втори = [t for t in листа if any(p and p in _task_text(t) for p in then_pat)]

    if not всички_първи or not всички_втори:
        липсва = then_pat[0] if not всички_втори else first_pat[0]
        return False, f"в графика липсва стъпка „{липсва}“"

    краища = [d for d in (_day(t, "end_day", "end") for t in всички_първи) if d is not None]
    начала = [d for d in (_day(t, "start_day", "start") for t in всички_втори) if d is not None]
    if not краища or not начала:
        return False, "стъпките са без дати — редът не може да се провери"

    if max(краища) > min(начала):
        return False, (
            f"еднократна стъпка „{then_pat[0]}“ започва на ден {min(начала)}, "
            f"а „{first_pat[0]}“ свършва на ден {max(краища)}"
        )
    return True, "еднократна стъпка за цялото трасе — редът е спазен"


# ---------------------------------------------------------------------------
# Оценка
# ---------------------------------------------------------------------------

@dataclass
class ItemVerdict:
    """Присъдата по една точка от регистъра."""

    key: str
    title: str
    категория: str
    severity: str
    verdict: str
    citation: Citation | None = None
    detail: str = ""
    нужен_отговор: str = ""

    @property
    def blocking(self) -> bool:
        if self.verdict == НЕПРОВЕРИМО:
            return True   # непълен обхват блокира независимо от тежестта
        if self.verdict in (НАРУШЕНО, ЗА_ОТГОВОР):
            return self.severity == БЛОКИРА
        return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "категория": self.категория,
            "severity": self.severity,
            "verdict": self.verdict,
            "citation": self.citation.short() if self.citation else "",
            "detail": self.detail,
            "нужен_отговор": self.нужен_отговор,
        }


@dataclass
class TenderReport:
    """Отчетът на гейта."""

    verdicts: list[ItemVerdict] = field(default_factory=list)
    checked: bool = True
    error: str = ""
    intake: dict = field(default_factory=dict)

    @property
    def blocking(self) -> list[ItemVerdict]:
        return [v for v in self.verdicts if v.blocking]

    @property
    def warnings(self) -> list[ItemVerdict]:
        return [
            v for v in self.verdicts
            if not v.blocking and v.verdict in (НАРУШЕНО, ЗА_ОТГОВОР)
        ]

    @property
    def can_proceed(self) -> bool:
        """Fail-closed: непроверен регистър НЕ е чист регистър."""
        return self.checked and not self.blocking and not self.error

    def as_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "error": self.error,
            "can_proceed": self.can_proceed,
            "intake": self.intake,
            "blocking": [v.as_dict() for v in self.blocking],
            "warnings": [v.as_dict() for v in self.warnings],
            "verdicts": [v.as_dict() for v in self.verdicts],
        }


def evaluate(
    all_text: str,
    tasks: list[dict] | None = None,
    intake: IntakeReport | None = None,
    checklist: dict | None = None,
) -> TenderReport:
    """Оцени графика срещу изискванията на търга.

    Args:
        all_text: Целият конвертиран текст (`FileManager.get_all_text()`).
        tasks: Задачите на произведения график.  None/празно значи, че още
            няма график — тогава се проверява само дали търгът поставя
            изискването, а изпълнението остава за после.
        intake: Отчетът за обхвата на четенето.  Липсва → обхватът е
            непроверен и всяко „не се изисква" става НЕПРОВЕРИМО.
        checklist: Регистърът; None зарежда от `config/tender_checklist.json`.

    Returns:
        TenderReport.
    """
    data = checklist if checklist is not None else load_checklist()
    items = data.get("items") or []
    if not items:
        return TenderReport(
            checked=False,
            error=data.get("error", "регистърът е празен"),
            intake=intake.as_dict() if intake else {},
        )

    обхватът_е_пълен = bool(intake and intake.complete)
    tasks = [t for t in (tasks or []) if isinstance(t, dict)]
    има_график = bool(tasks)

    verdicts: list[ItemVerdict] = []

    for item in items:
        key = str(item.get("key", "?"))
        title = str(item.get("title", key))
        severity = str(item.get("severity", ПРЕДУПРЕЖДАВА))
        категория = str(item.get("категория", ""))
        нужен_отговор = str(item.get("нужен_отговор", ""))

        citation = find_in_documents(all_text, item.get("document_patterns") or [])

        # --- Търгът не поставя тази точка (доколкото сме прочели) ---
        if citation is None:
            verdicts.append(ItemVerdict(
                key, title, категория, severity,
                НЕ_СЕ_ИЗИСКВА if обхватът_е_пълен else НЕПРОВЕРИМО,
                detail=(
                    "не е намерено в документацията"
                    if обхватът_е_пълен else
                    "не е намерено — но документацията НЕ е прочетена цялата, "
                    "затова липсата не е доказана"
                ),
                нужен_отговор=нужен_отговор,
            ))
            continue

        # --- Търгът я поставя.  Изпълнена ли е? ---
        if not има_график:
            verdicts.append(ItemVerdict(
                key, title, категория, severity, ЗА_ОТГОВОР, citation,
                detail="изисква се от търга; още няма график, който да го покрива",
                нужен_отговор=нужен_отговор,
            ))
            continue

        изпълнено, detail = _satisfied(item, tasks)
        verdicts.append(ItemVerdict(
            key, title, категория, severity,
            ПОКРИТО if изпълнено else НАРУШЕНО,
            citation, detail, нужен_отговор,
        ))

    return TenderReport(
        verdicts=verdicts,
        checked=True,
        intake=intake.as_dict() if intake else {"checked": False},
    )


def _satisfied(item: dict, tasks: list[dict]) -> tuple[bool, str]:
    """Покрива ли графикът тази точка — и с какво доказателство."""
    if item.get("structural_check"):
        return _structural(str(item["structural_check"]), tasks)

    if item.get("order_check"):
        ок, detail = _order(dict(item["order_check"]), tasks)
        правило = str(item["order_check"].get("правило", ""))
        return ок, (detail if ок else f"{detail} — правилото е: {правило}")

    patterns = item.get("schedule_patterns") or []
    if patterns:
        hits = _matches_schedule(_leaves(tasks), patterns)
        if hits:
            return True, f"{len(hits)} задачи (напр. {hits[0]})"
        return False, (
            "нито една задача в графика не отговаря на изискването "
            f"(търсено: {', '.join(patterns[:3])})"
        )

    # Точка без машинна проверка — иска човешки отговор, не присъда.
    return False, "изисква се от търга; проверява се от човек"


# ---------------------------------------------------------------------------
# Изход
# ---------------------------------------------------------------------------

_ИКОНИ = {
    ПОКРИТО: "✅",
    НАРУШЕНО: "❌",
    НЕПРОВЕРИМО: "🚫",
    ЗА_ОТГОВОР: "❓",
    НЕ_СЕ_ИЗИСКВА: "·",
}


def format_report(report: TenderReport, *, full: bool = False) -> list[str]:
    """Отчетът като редове за чата."""
    if not report.checked:
        return [
            "🚫 **Регистърът на тръжните изисквания не е проверен** — "
            f"{report.error or 'неизвестна причина'}.",
            "Fail-closed: без него не твърдя, че графикът покрива търга.",
        ]

    lines: list[str] = []

    if report.blocking:
        lines.append(
            f"🚫 **{len(report.blocking)} тръжни изисквания не са изпълнени** — "
            "всяко от тях е основание за отстраняване:"
        )
        lines.append("")
        for v in report.blocking:
            lines.append(f"- **{v.title}** — {v.verdict}")
            if v.citation:
                lines.append(f"  Търгът иска: {v.citation.short()}")
            if v.detail:
                lines.append(f"  Графикът: {v.detail}")
            if v.нужен_отговор:
                lines.append(f"  Нужен отговор: {v.нужен_отговор}")
        lines.append("")

    if report.warnings:
        lines.append(f"⚠️ **{len(report.warnings)} за проверка от човек:**")
        for v in report.warnings:
            lines.append(f"- {v.title} — {v.detail}")
            if v.нужен_отговор:
                lines.append(f"  → {v.нужен_отговор}")
        lines.append("")

    if full:
        lines.append("**Целият регистър:**")
        for v in report.verdicts:
            lines.append(f"- {_ИКОНИ.get(v.verdict, '·')} {v.title} — {v.verdict}")

    if not lines:
        покрити = sum(1 for v in report.verdicts if v.verdict == ПОКРИТО)
        lines.append(
            f"✅ **Тръжните изисквания са покрити** — {покрити} проверени точки, "
            "нито едно нарушение."
        )

    return lines
