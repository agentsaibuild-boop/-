"""Unit тестове: обхватът на четенето на тръжната документация.

`FileManager._list_supported_files` мълчаливо изхвърля всичко извън
`SUPPORTED_EXTENSIONS`.  Стар `.doc` с проекта на договор, `.zip` с
образците, `.dwg` с трасето — те не влизаха никъде и потребителят не
научаваше, че съществуват.  Отделно конверсия със `status: ok` може да е
прочела нула текст (`no_text` = сканиран PDF без OCR).

FAILURE означава: приложението пак може да твърди „прочетох
документацията", докато част от нея не е стигнала до анализа — тоест
липсващо изискване ще изглежда като липсващо изискване В ТЪРГА.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tender_intake import (  # noqa: E402
    ГРЕШКА,
    ИЗКЛЮЧЕН,
    НЕПРОЧЕТЕН,
    ПРОЧЕТЕН,
    ЧАСТИЧНО,
    apply_truncation,
    format_intake_report,
    scan_documents,
)


def _по_име(report, име: str):
    """Записът за конкретен файл — не по позиция: `converted/` подрежда пръв."""
    return next(e for e in report.entries if e.name == име)


def _проект(tmp_path: Path, файлове: dict[str, str]) -> Path:
    """Папка на проект с зададените файлове."""
    for име, съдържание in файлове.items():
        p = tmp_path / име
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(съдържание, encoding="utf-8")
    return tmp_path


def _конвертиран(
    base: Path, име: str, *, method: str = "fitz_text", text: str = "текст",
    status: str = "ok",
) -> dict:
    """Впиши файл в manifest-а като конвертиран и запиши изхода."""
    converted = base / "converted"
    converted.mkdir(exist_ok=True)
    out = converted / (Path(име).stem + ".json")
    out.write_text(
        json.dumps({"source_file": име, "full_text": text}, ensure_ascii=False),
        encoding="utf-8",
    )
    stat = (base / име).stat()
    from datetime import datetime, timezone
    mtime = (
        datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .replace(tzinfo=None)
        .isoformat(timespec="seconds")
    )
    return {
        "original_size": stat.st_size,
        "original_modified": mtime,
        "converted_file": f"converted/{out.name}",
        "conversion_method": method,
        "status": status,
    }


def _манифест(base: Path, files: dict) -> dict:
    return {"files": files}


# ===================================================================
# Файлове, които приложението изобщо не поглежда
# ===================================================================

def test_стар_doc_се_вижда_като_непрочетен(tmp_path):
    """Проектът на договор в .doc — точно той носеше клаузата за срока."""
    base = _проект(tmp_path, {"Проект на договор.doc": "x"})
    report = scan_documents(base, _манифест(base, {}))

    записи = {e.name: e for e in report.entries}
    assert записи["Проект на договор.doc"].status == НЕПРОЧЕТЕН
    assert "Word" in записи["Проект на договор.doc"].action
    assert report.complete is False


def test_архивът_не_минава_за_прочетен(tmp_path):
    base = _проект(tmp_path, {"Документация.zip": "x"})
    report = scan_documents(base, _манифест(base, {}))

    запис = _по_име(report, "Документация.zip")
    assert запис.status == НЕПРОЧЕТЕН
    assert "АРХИВ" in запис.reason
    assert "разархивирай" in запис.action


def test_чертежът_dwg_се_отчита(tmp_path):
    base = _проект(tmp_path, {"Ситуация.dwg": "x"})
    report = scan_documents(base, _манифест(base, {}))
    assert _по_име(report, "Ситуация.dwg").status == НЕПРОЧЕТЕН


def test_непознато_разширение_пак_се_брои(tmp_path):
    """Не се мълчи и за формат, за който нямаме готов съвет."""
    base = _проект(tmp_path, {"нещо.qqq": "x"})
    report = scan_documents(base, _манифест(base, {}))
    assert _по_име(report, "нещо.qqq").status == НЕПРОЧЕТЕН
    assert "qqq" in _по_име(report, "нещо.qqq").reason


# ===================================================================
# Конвертиран, но празен — „ok" не значи „прочетен"
# ===================================================================

def test_сканиран_pdf_без_ocr_е_непрочетен(tmp_path):
    """`no_text` влиза в манифеста със status ok — и пак е сляпо място."""
    base = _проект(tmp_path, {"Спецификация.pdf": "x"})
    files = {"Спецификация.pdf": _конвертиран(base, "Спецификация.pdf", method="no_text")}
    report = scan_documents(base, _манифест(base, files))

    assert _по_име(report, "Спецификация.pdf").status == НЕПРОЧЕТЕН
    assert "OCR" in _по_име(report, "Спецификация.pdf").reason
    assert report.complete is False


def test_частичен_текст_е_частично(tmp_path):
    base = _проект(tmp_path, {"Указания.pdf": "x"})
    files = {"Указания.pdf": _конвертиран(base, "Указания.pdf", method="fitz_partial")}
    report = scan_documents(base, _манифест(base, files))
    assert _по_име(report, "Указания.pdf").status == ЧАСТИЧНО


def test_конверсия_с_нула_текст_е_непрочетен(tmp_path):
    base = _проект(tmp_path, {"Празен.pdf": "x"})
    files = {"Празен.pdf": _конвертиран(base, "Празен.pdf", text="   ")}
    report = scan_documents(base, _манифест(base, files))
    assert _по_име(report, "Празен.pdf").status == НЕПРОЧЕТЕН


def test_неуспяла_конверсия_е_грешка(tmp_path):
    base = _проект(tmp_path, {"Счупен.xlsx": "x"})
    files = {"Счупен.xlsx": {**_конвертиран(base, "Счупен.xlsx"), "status": "error",
                             "error": "zip file corrupted"}}
    report = scan_documents(base, _манифест(base, files))
    assert _по_име(report, "Счупен.xlsx").status == ГРЕШКА
    assert "corrupted" in _по_име(report, "Счупен.xlsx").reason


def test_неконвертиран_файл_се_вижда(tmp_path):
    base = _проект(tmp_path, {"КСС.xlsx": "x"})
    report = scan_documents(base, _манифест(base, {}))
    assert _по_име(report, "КСС.xlsx").status == НЕПРОЧЕТЕН
    assert "не е конвертиран" in _по_име(report, "КСС.xlsx").reason


def test_променен_след_конвертиране(tmp_path):
    """Четем стара версия — това е тихо разминаване, не дребна подробност."""
    base = _проект(tmp_path, {"КСС.xlsx": "старо"})
    files = {"КСС.xlsx": _конвертиран(base, "КСС.xlsx")}
    (base / "КСС.xlsx").write_text("ново съдържание, друга дължина", encoding="utf-8")

    report = scan_documents(base, _манифест(base, files))
    assert _по_име(report, "КСС.xlsx").status == ЧАСТИЧНО
    assert "СЛЕД конвертирането" in _по_име(report, "КСС.xlsx").reason


# ===================================================================
# Чист случай и служебни файлове
# ===================================================================

def test_прочетена_документация_е_пълна(tmp_path):
    base = _проект(tmp_path, {"КСС.xlsx": "x", "Спецификация.pdf": "y"})
    files = {
        "КСС.xlsx": _конвертиран(base, "КСС.xlsx"),
        "Спецификация.pdf": _конвертиран(base, "Спецификация.pdf"),
    }
    report = scan_documents(base, _манифест(base, files))

    assert all(e.status == ПРОЧЕТЕН for e in report.entries if e.status != ИЗКЛЮЧЕН)
    assert report.complete is True
    assert report.read_count == 2


def test_служебните_файлове_не_блокират(tmp_path):
    base = _проект(tmp_path, {"КСС.xlsx": "x", "~$КСС.xlsx": "lock", "Thumbs.db": "z"})
    files = {"КСС.xlsx": _конвертиран(base, "КСС.xlsx")}
    report = scan_documents(base, _манифест(base, files))

    статуси = {e.name: e.status for e in report.entries}
    assert статуси["~$КСС.xlsx"] == ИЗКЛЮЧЕН
    assert статуси["Thumbs.db"] == ИЗКЛЮЧЕН
    assert report.complete is True


def test_изходът_converted_не_се_брои_за_вход(tmp_path):
    base = _проект(tmp_path, {"КСС.xlsx": "x"})
    files = {"КСС.xlsx": _конвертиран(base, "КСС.xlsx")}
    report = scan_documents(base, _манифест(base, files))
    assert report.complete is True


# ===================================================================
# Fail-closed
# ===================================================================

def test_липсваща_папка_е_непроверен_обхват(tmp_path):
    report = scan_documents(tmp_path / "няма-я")
    assert report.checked is False
    assert report.complete is False


def test_без_папка_е_непроверен_обхват():
    report = scan_documents(None)
    assert report.checked is False
    assert report.complete is False


# ===================================================================
# Отрязване преди модела
# ===================================================================

def test_отрязаният_документ_става_частично(tmp_path):
    """Конверсията е минала, но моделът не го е видял — същото сляпо място."""
    base = _проект(tmp_path, {"КСС.xlsx": "x", "Договор.pdf": "y"})
    files = {
        "КСС.xlsx": _конвертиран(base, "КСС.xlsx"),
        "Договор.pdf": _конвертиран(base, "Договор.pdf"),
    }
    report = scan_documents(base, _манифест(base, files))
    assert report.complete is True

    отрязан = apply_truncation(
        report, {"truncated": True, "dropped_documents": ["Договор.pdf"]}
    )
    статуси = {e.name: e.status for e in отрязан.entries}
    assert статуси["Договор.pdf"] == ЧАСТИЧНО
    assert статуси["КСС.xlsx"] == ПРОЧЕТЕН
    assert отрязан.complete is False


def test_без_отрязване_нищо_не_се_мени(tmp_path):
    base = _проект(tmp_path, {"КСС.xlsx": "x"})
    files = {"КСС.xlsx": _конвертиран(base, "КСС.xlsx")}
    report = scan_documents(base, _манифест(base, files))
    assert apply_truncation(report, {"truncated": False}).complete is True


# ===================================================================
# Отчетът пред потребителя
# ===================================================================

def test_отчетът_казва_кой_файл_и_какво_да_се_направи(tmp_path):
    base = _проект(tmp_path, {"Договор.doc": "x"})
    report = scan_documents(base, _манифест(base, {}))
    текст = "\n".join(format_intake_report(report))

    assert "Договор.doc" in текст
    assert "НЕ са прочетени" in текст
    assert ".docx" in текст          # съветът стига до човека


def test_чистият_отчет_го_казва(tmp_path):
    base = _проект(tmp_path, {"КСС.xlsx": "x"})
    files = {"КСС.xlsx": _конвертиран(base, "КСС.xlsx")}
    report = scan_documents(base, _манифест(base, files))
    assert "цялата документация" in "\n".join(format_intake_report(report))


def test_празната_папка_не_е_прочетена_документация(tmp_path):
    """Хванато от dry run-а на 08.09.2026: папка само с `converted/` минаваше
    за пълен обхват и гейтът обявяваше всяко изискване за „не се изисква"."""
    (tmp_path / "converted").mkdir()
    report = scan_documents(tmp_path, {"files": {}})

    assert report.read_count == 0
    assert report.complete is False
    assert "няма прочетен документ" in "\n".join(format_intake_report(report))


def test_as_dict_носи_слепите(tmp_path):
    base = _проект(tmp_path, {"Договор.doc": "x", "КСС.xlsx": "y"})
    files = {"КСС.xlsx": _конвертиран(base, "КСС.xlsx")}
    d = scan_documents(base, _манифест(base, files)).as_dict()

    assert d["complete"] is False
    assert d["read"] == 1
    assert [b["name"] for b in d["blind"]] == ["Договор.doc"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
