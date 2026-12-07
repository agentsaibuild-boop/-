"""Обхват на четенето на тръжната документация — какво Е и какво НЕ Е прочетено.

ЗАЩО: `FileManager._list_supported_files` мълчаливо изхвърля всичко извън
`SUPPORTED_EXTENSIONS`.  Стар `.doc`, `.zip`, `.dwg`, сканиран `.jpg` — те
не влизат в `list_files`, не влизат в `classify_files`, не влизат никъде.
Потребителят никога не научава, че са съществували.  Точно там стоят
клаузите, които менят срока: на Попица проектът на договор (чл. 2, ал. 2 и
чл. 27, ал. 1) удължава срока при спиране и за малко да бъде пропуснат.

Освен това конверсията може да „успее" и пак да не е прочела нищо:
`extraction_method == "no_text"` значи сканиран PDF без OCR, а
`fitz_partial` — рядък текстов слой.  И двете влизат в manifest-а със
`status: ok`.

Тук всеки файл в папката получава ЕДИН от пет статуса и нито един не
изчезва.  Модулът е изцяло детерминистичен — не вика модел, не харчи
токени, и може да се пуска колкото пъти трябва.

Свързан модул: `tender_requirements` — регистърът на изискванията.  Той
стъпва на този: изискване, ненамерено в документацията, не е доказано
отсъстващо, ако документацията не е прочетена цялата.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Статуси — на български, защото излизат пред потребителя както са.
ПРОЧЕТЕН = "ПРОЧЕТЕН"
ЧАСТИЧНО = "ЧАСТИЧНО"
НЕПРОЧЕТЕН = "НЕПРОЧЕТЕН"
ГРЕШКА = "ГРЕШКА"
ИЗКЛЮЧЕН = "ИЗКЛЮЧЕН"

#: Статуси, при които съдържанието на файла НЕ е стигнало до анализа.
СЛЕПИ_СТАТУСИ = frozenset({ЧАСТИЧНО, НЕПРОЧЕТЕН, ГРЕШКА})

# Формати, които приложението умее да чете (огледало на
# FileManager.SUPPORTED_EXTENSIONS — държи се тук отделно, за да може
# обхватът да се провери и без FileManager, напр. в тест или в dry run).
ЧЕТИМИ = frozenset({".pdf", ".xlsx", ".xls", ".csv", ".json", ".txt", ".docx"})

# Формати, за които знаем ЗАЩО не се четат и какво да се направи.
# Ключът е разширението, стойността — (причина, какво да направи човекът).
НЕЧЕТИМИ: dict[str, tuple[str, str]] = {
    ".doc": (
        "стар формат на Word — не се чете от библиотеката за .docx",
        "отвори го в Word и запази като .docx (или го прочети през Word по COM)",
    ),
    ".ppt": ("стара презентация", "запази като .pptx или изнеси като PDF"),
    ".pptx": ("презентация — не се конвертира", "изнеси като PDF"),
    ".rtf": ("RTF не се конвертира", "запази като .docx"),
    ".odt": ("OpenDocument текст", "запази като .docx"),
    ".ods": ("OpenDocument таблица", "запази като .xlsx"),
    ".zip": (
        "АРХИВ — съдържанието му НЕ е прочетено",
        "разархивирай в папката на проекта и конвертирай наново",
    ),
    ".rar": (
        "АРХИВ — съдържанието му НЕ е прочетено",
        "разархивирай в папката на проекта и конвертирай наново",
    ),
    ".7z": (
        "АРХИВ — съдържанието му НЕ е прочетено",
        "разархивирай в папката на проекта и конвертирай наново",
    ),
    ".dwg": (
        "CAD чертеж — не се чете директно",
        "изнеси като PDF (векторен, не растерен) и го сложи в папката",
    ),
    ".dxf": (
        "CAD обмен — не се чете директно",
        "изнеси като PDF (векторен, не растерен) и го сложи в папката",
    ),
    ".jpg": ("сканирано изображение", "нужен е OCR — вкарай го в PDF или включи OCR_MODEL"),
    ".jpeg": ("сканирано изображение", "нужен е OCR — вкарай го в PDF или включи OCR_MODEL"),
    ".png": ("изображение", "нужен е OCR — вкарай го в PDF или включи OCR_MODEL"),
    ".tif": ("сканирано изображение", "нужен е OCR — вкарай го в PDF или включи OCR_MODEL"),
    ".tiff": ("сканирано изображение", "нужен е OCR — вкарай го в PDF или включи OCR_MODEL"),
    ".msg": ("писмо от Outlook", "запази съдържанието като .txt или .pdf"),
    ".eml": ("писмо", "запази съдържанието като .txt или .pdf"),
}

# Служебни файлове — не са документация и не се броят за пропуск.
СЛУЖЕБНИ_РАЗШИРЕНИЯ = frozenset({".tmp", ".bak", ".log", ".ini", ".db", ".lnk"})
СЛУЖЕБНИ_ПРЕФИКСИ = ("~$", "~_", ".")
СЛУЖЕБНИ_ИМЕНА = frozenset({"_manifest.json", "thumbs.db", "desktop.ini"})

# Метод на конверсия → (статус, причина).  Липсващ ключ значи „наред".
ПРОБЛЕМНИ_МЕТОДИ: dict[str, tuple[str, str]] = {
    "no_text": (
        НЕПРОЧЕТЕН,
        "сканиран PDF без текстов слой — OCR не е минал, съдържанието е невидимо",
    ),
    "fitz_partial": (
        ЧАСТИЧНО,
        "рядък текстов слой — извлечена е само част от текста",
    ),
}


@dataclass(frozen=True)
class DocumentEntry:
    """Един файл от папката на проекта и какво е станало с него."""

    name: str
    relative_path: str
    ext: str
    size_kb: float
    status: str
    reason: str = ""
    action: str = ""

    @property
    def blind(self) -> bool:
        """True, ако съдържанието НЕ е стигнало до анализа."""
        return self.status in СЛЕПИ_СТАТУСИ


@dataclass
class IntakeReport:
    """Отчет за обхвата на четенето."""

    entries: list[DocumentEntry] = field(default_factory=list)
    checked: bool = True
    error: str = ""

    @property
    def blind_entries(self) -> list[DocumentEntry]:
        return [e for e in self.entries if e.blind]

    @property
    def read_count(self) -> int:
        return sum(1 for e in self.entries if e.status == ПРОЧЕТЕН)

    @property
    def complete(self) -> bool:
        """Цялата документация ли е прочетена.

        Fail-closed на три места:
          * непроверен обхват НЕ е пълен обхват;
          * останало сляпо място НЕ е пълен обхват;
          * НУЛА прочетени документа също не е — празна папка нямаше как да
            е „прочетена цялата".  Хванато от `tools/offline_dry_run.py` на
            08.09.2026: папка само с `converted/` минаваше за пълна и
            гейтът обявяваше всяко изискване за „не се изисква".
        """
        return self.checked and not self.blind_entries and self.read_count > 0

    def as_dict(self) -> dict[str, Any]:
        """Сериализуема форма — за отчета в пакета и за `_export_decision`."""
        return {
            "checked": self.checked,
            "error": self.error,
            "complete": self.complete,
            "total": len(self.entries),
            "read": self.read_count,
            "blind": [
                {
                    "name": e.name,
                    "path": e.relative_path,
                    "status": e.status,
                    "reason": e.reason,
                    "action": e.action,
                }
                for e in self.blind_entries
            ],
        }


def _служебен(path: Path, base: Path) -> bool:
    """Файлът служебен ли е — не се брои за документация."""
    if path.name.lower() in СЛУЖЕБНИ_ИМЕНА:
        return True
    if path.name.startswith(СЛУЖЕБНИ_ПРЕФИКСИ):
        return True
    if path.suffix.lower() in СЛУЖЕБНИ_РАЗШИРЕНИЯ:
        return True
    # Всичко в converted/ е наш изход, не вход.
    try:
        rel = path.relative_to(base)
    except ValueError:
        return False
    return "converted" in rel.parts


def _променен(path: Path, entry: dict) -> bool:
    """Файлът променен ли е след конвертирането.

    Сравняваме и размера, и времето: смяна на съдържанието при същата
    дължина е реална (виж `pycache-poisons-ab-sweeps` — същата грешка,
    друг слой).
    """
    try:
        stat = path.stat()
    except OSError:
        return False

    if entry.get("original_size") not in (None, stat.st_size):
        return True

    recorded = entry.get("original_modified")
    if not recorded:
        return False
    actual = (
        datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .replace(tzinfo=None)
        .isoformat(timespec="seconds")
    )
    return actual != recorded


def scan_documents(
    base_path: str | Path | None,
    manifest: dict | None = None,
) -> IntakeReport:
    """Провери КАЖДИЯ файл в папката на проекта.

    Args:
        base_path: Папката с тръжната документация.
        manifest: Съдържанието на `converted/_manifest.json`.  Ако е None,
            се чете от диска.

    Returns:
        IntakeReport.  При невъзможност да се провери — `checked=False`,
        което се брои за НЕПЪЛЕН обхват (fail-closed).
    """
    if not base_path:
        return IntakeReport(checked=False, error="няма зададена папка на проекта")

    base = Path(base_path)
    if not base.is_dir():
        return IntakeReport(checked=False, error=f"папката не съществува: {base}")

    if manifest is None:
        manifest = _load_manifest(base)

    files_info: dict = (manifest or {}).get("files", {}) or {}

    entries: list[DocumentEntry] = []
    try:
        all_files = sorted(p for p in base.rglob("*") if p.is_file())
    except OSError as exc:
        return IntakeReport(checked=False, error=f"папката не може да се обходи: {exc}")

    for path in all_files:
        try:
            rel = str(path.relative_to(base))
        except ValueError:
            rel = path.name
        try:
            size_kb = round(path.stat().st_size / 1024, 1)
        except OSError:
            size_kb = 0.0
        ext = path.suffix.lower()

        if _служебен(path, base):
            entries.append(
                DocumentEntry(path.name, rel, ext, size_kb, ИЗКЛЮЧЕН, "служебен файл")
            )
            continue

        entries.append(_classify(path, rel, ext, size_kb, base, files_info))

    return IntakeReport(entries=entries)


def _classify(
    path: Path,
    rel: str,
    ext: str,
    size_kb: float,
    base: Path,
    files_info: dict,
) -> DocumentEntry:
    """Реши статуса на един файл."""
    # 1. Формат, който изобщо не се чете.
    if ext not in ЧЕТИМИ:
        reason, action = НЕЧЕТИМИ.get(
            ext, (f"непознат формат '{ext}' — не се чете", "преобразувай в PDF/DOCX/XLSX")
        )
        return DocumentEntry(path.name, rel, ext, size_kb, НЕПРОЧЕТЕН, reason, action)

    # 2. Четим формат — какво казва manifest-ът.
    entry = files_info.get(path.name)
    if not entry:
        return DocumentEntry(
            path.name, rel, ext, size_kb, НЕПРОЧЕТЕН,
            "не е конвертиран", "натисни „Конвертирай файлове“",
        )

    if entry.get("status") != "ok":
        return DocumentEntry(
            path.name, rel, ext, size_kb, ГРЕШКА,
            f"конверсията се провали: {entry.get('error', 'без причина')}",
            "виж грешката и конвертирай наново",
        )

    if _променен(path, entry):
        return DocumentEntry(
            path.name, rel, ext, size_kb, ЧАСТИЧНО,
            "файлът е променен СЛЕД конвертирането — четем стара версия",
            "конвертирай наново",
        )

    method = str(entry.get("conversion_method", ""))
    if method in ПРОБЛЕМНИ_МЕТОДИ:
        status, reason = ПРОБЛЕМНИ_МЕТОДИ[method]
        return DocumentEntry(
            path.name, rel, ext, size_kb, status, reason,
            "включи OCR_MODEL с vision достъп и конвертирай наново",
        )

    # 3. Конвертиран, но празен — „ok“ с нула съдържание е сляпо място.
    if _празен(base, entry):
        return DocumentEntry(
            path.name, rel, ext, size_kb, НЕПРОЧЕТЕН,
            "конверсията мина, но не извади никакъв текст",
            "провери файла ръчно — вероятно е скан или защитен",
        )

    return DocumentEntry(path.name, rel, ext, size_kb, ПРОЧЕТЕН)


def _празен(base: Path, entry: dict) -> bool:
    """Конвертираният JSON съдържа ли изобщо текст."""
    converted = entry.get("converted_file")
    if not converted:
        return True
    path = base / converted
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return True

    if str(data.get("full_text", "")).strip():
        return False
    if data.get("sheets") or data.get("rows"):
        return False
    content = data.get("content")
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, list):
        return not any(
            str(item.get("text", "")).strip()
            for item in content
            if isinstance(item, dict)
        )
    return True


def apply_truncation(report: IntakeReport, truncation: dict | None) -> IntakeReport:
    """Отбележи документите, които са отпаднали ПРЕДИ модела заради размер.

    `AIProcessor._fit_to_context` реже по граница на документ и връща кои
    не са влезли.  Дотук те са „ПРОЧЕТЕН" — конверсията им е минала.  Но
    моделът не ги е видял, което за целите на тръжния гейт е същото
    сляпо място.
    """
    if not truncation or not truncation.get("truncated"):
        return report

    dropped = {str(d).strip() for d in truncation.get("dropped_documents", [])}
    if not dropped:
        return report

    updated: list[DocumentEntry] = []
    for e in report.entries:
        if e.status == ПРОЧЕТЕН and (e.name in dropped or Path(e.name).stem in
                                     {Path(d).stem for d in dropped}):
            updated.append(
                DocumentEntry(
                    e.name, e.relative_path, e.ext, e.size_kb, ЧАСТИЧНО,
                    "отрязан заради размера на контекста — моделът не го е видял",
                    "раздели документа или вдигни DOC_CONTEXT_CHAR_BUDGET",
                )
            )
        else:
            updated.append(e)

    return IntakeReport(entries=updated, checked=report.checked, error=report.error)


def _load_manifest(base: Path) -> dict:
    path = base / "converted" / "_manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Manifest-ът не се чете (%s) — обхватът се брои за непроверен.", exc)
        return {}


def format_intake_report(report: IntakeReport) -> list[str]:
    """Отчетът като редове за чата.  Празен списък = няма какво да се каже."""
    if not report.checked:
        return [
            "🚫 **Обхватът на четенето не е проверен** — "
            f"{report.error or 'неизвестна причина'}.",
            "Докато не се провери, не мога да твърдя, че документацията е прочетена.",
        ]

    # Празна папка — казва се отделно, но само когато няма и какво да се
    # изреди: папка с един нечетим .doc трябва да назове .doc-а, не да
    # обяви „празно".
    if not report.blind_entries and report.read_count == 0:
        return [
            "🚫 **В папката няма прочетен документ.**",
            "Или е празна, или нищо не е конвертирано — и в двата случая "
            "не мога да твърдя, че съм видял изискванията на търга.",
        ]

    if not report.blind_entries:
        return [
            f"✅ **Прочетена е цялата документация** — {report.read_count} файла."
        ]

    lines = [
        f"🚫 **{len(report.blind_entries)} файла НЕ са прочетени** "
        f"(от общо {report.read_count + len(report.blind_entries)} документа).",
        "",
        "Всяко изискване, което не намеря, може да е точно в тях — "
        "затова графикът не тръгва, преди да се изчистят:",
        "",
    ]
    for e in report.blind_entries:
        lines.append(f"- **{e.relative_path}** — {e.status}: {e.reason}")
        if e.action:
            lines.append(f"  → {e.action}")

    return lines
