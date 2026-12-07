"""Unit тестове: тръжният гейт спира генерирането в самия чат.

Модулите `tender_intake` и `tender_requirements` могат да са безупречни и
пак да не пазят нищо, ако пътят през `ChatHandler` не минава през тях.
Тук се проверява точно свързването: непрочетен документ спира генерацията
ПРЕДИ да се харчат токени, отмяната е изрична и се записва, а изискванията
излизат в отчета.

FAILURE означава: гейтът съществува, но генерирането го заобикаля.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.chat_handler import ChatHandler  # noqa: E402
from src.tender_intake import (  # noqa: E402
    DocumentEntry,
    IntakeReport,
    НЕПРОЧЕТЕН,
    ПРОЧЕТЕН,
)


def _пълен() -> IntakeReport:
    return IntakeReport(entries=[
        DocumentEntry("КСС.xlsx", "КСС.xlsx", ".xlsx", 1.0, ПРОЧЕТЕН)
    ])


def _непълен() -> IntakeReport:
    return IntakeReport(entries=[
        DocumentEntry("КСС.xlsx", "КСС.xlsx", ".xlsx", 1.0, ПРОЧЕТЕН),
        DocumentEntry("Проект на договор.doc", "Проект на договор.doc", ".doc",
                      12.0, НЕПРОЧЕТЕН, "стар формат на Word",
                      "запази като .docx"),
    ])


def _handler(intake: IntakeReport) -> ChatHandler:
    handler = ChatHandler()
    handler._progress = lambda pct, txt: None

    files = MagicMock()
    files.base_path = "/fake"
    files.get_converted_files.return_value = [
        {"name": "КСС.xlsx.json", "converted": "{}", "type": "json"}
    ]
    files.get_all_text.return_value = "КСС"
    files.classify_files.return_value = {
        "required": ["КСС.xlsx.json"], "useful": [], "situation": [],
        "situation_paths": [], "unknown": [], "can_proceed": True, "ai_used": False,
    }
    handler.files = files

    ai = MagicMock()
    ai.router = MagicMock()
    ai._validate_json_inputs.return_value = None
    handler.ai = ai

    handler._intake = lambda: intake
    return handler


def _генерирай(handler: ChatHandler, message: str = "Генерирай график") -> dict:
    return handler._handle_generate_schedule(
        message=message, project_loaded=True, conversion_done=True,
        project_context=None,
    )


# ===================================================================
# Гейтът спира ПРЕДИ да се харчат токени
# ===================================================================

def test_непрочетен_документ_спира_генерирането():
    handler = _handler(_непълен())
    result = _генерирай(handler)

    handler.ai.analyze_documents.assert_not_called()   # нула токени
    handler.ai.generate_schedule.assert_not_called()
    assert result["schedule_updated"] is False


def test_отговорът_назовава_файла_и_какво_да_се_направи():
    result = _генерирай(_handler(_непълен()))

    assert "Проект на договор.doc" in result["response"]
    assert ".docx" in result["response"]


def test_отговорът_обяснява_защо_спира():
    """Не „липсва файл", а какво следва от липсата му."""
    result = _генерирай(_handler(_непълен()))
    assert "изискване" in result["response"]


def test_отчетът_за_обхвата_влиза_в_резултата():
    result = _генерирай(_handler(_непълен()))

    отчет = result["intake_report"]
    assert отчет["complete"] is False
    assert отчет["blind"][0]["name"] == "Проект на договор.doc"


def test_прочетената_документация_не_спира_нищо():
    handler = _handler(_пълен())
    handler.ai.analyze_documents.return_value = {"status": "error", "message": "стоп"}

    _генерирай(handler)
    handler.ai.analyze_documents.assert_called_once()   # гейтът е пуснал


# ===================================================================
# Отмяна — изрична, не по невнимание
# ===================================================================

def test_отмяната_пуска_генерирането():
    handler = _handler(_непълен())
    handler.ai.analyze_documents.return_value = {"status": "error", "message": "стоп"}

    _генерирай(handler, f"Генерирай график, {ChatHandler.ОТМЯНА_НА_ОБХВАТА}")
    handler.ai.analyze_documents.assert_called_once()


def test_обикновено_настояване_не_е_отмяна():
    """„Давай въпреки всичко" НЕ отменя — фразата е точна нарочно."""
    handler = _handler(_непълен())
    _генерирай(handler, "Генерирай график въпреки всичко, бързам")
    handler.ai.analyze_documents.assert_not_called()


def test_отмяната_се_предлага_в_отговора():
    result = _генерирай(_handler(_непълен()))
    assert ChatHandler.ОТМЯНА_НА_ОБХВАТА in result["response"]


def test_отмяната_се_записва_в_дневника(caplog):
    """Решението е на човека — но остава следа."""
    import logging
    handler = _handler(_непълен())
    handler.ai.analyze_documents.return_value = {"status": "error", "message": "стоп"}

    with caplog.at_level(logging.WARNING, logger="src.chat_handler"):
        _генерирай(handler, f"Генерирай, {ChatHandler.ОТМЯНА_НА_ОБХВАТА}")

    записи = [r.getMessage() for r in caplog.records]
    assert any("Обхватът е отменен" in z for z in записи)
    assert any("Проект на договор.doc" in z for z in записи)


# ===================================================================
# Отчетът за изискванията стига до потребителя
# ===================================================================

def test_нарушено_изискване_излиза_в_отчета():
    редове = ChatHandler._format_tender_report({"tender_report": {
        "checked": True, "error": "", "intake": {},
        "verdicts": [{
            "key": "етапи", "title": "Дейностите са разделени по ЕТАПИ",
            "категория": "допускане", "severity": "БЛОКИРА",
            "verdict": "НАРУШЕНО", "citation": "Част IV.pdf: „по етапи“",
            "detail": "в графика няма нито един ред „ЕТАП“", "нужен_отговор": "",
        }],
    }})
    текст = "\n".join(редове)

    assert "ЕТАПИ" in текст
    assert "Част IV.pdf" in текст
    assert "отстраняване" in текст


def test_липсващият_отчет_не_гърми():
    assert ChatHandler._format_tender_report({}) == []


def test_повреденият_отчет_не_гърми():
    assert ChatHandler._format_tender_report({"tender_report": {"verdicts": "не е списък"}}) == []


# ===================================================================
# Промяната на графика ПРЕСМЯТА регистъра наново
#
# „Махни престоите за лошо време" е също толкова възможна промяна,
# колкото и добавянето им.  Стар отчет върху нов график е по-лош от
# никакъв — затова след всяка промяна регистърът тръгва отначало.
# ===================================================================

def _handler_за_промяна(tender: dict):
    from src.schedule_builder import ScheduleBuilder

    handler = ChatHandler()
    handler.builder = ScheduleBuilder()
    handler.current_schedule = [
        {"id": "A", "name": "Изкоп", "start_day": 1, "end_day": 10,
         "duration": 10, "dependencies": []},
    ]
    handler._progress = lambda pct, txt: None
    handler._intake = lambda: _пълен()

    files = MagicMock()
    files.base_path = "/fake"
    files.get_all_text.return_value = "=== Част IV.pdf ===\nпо етапи\n"
    handler.files = files

    ai = MagicMock()
    ai.build_system_prompt.return_value = "system"
    ai.build_verification_prompt.return_value = "rules"
    ai.router.chat.return_value = {"content": "{}", "model": "test", "cost": 0.0}
    ai.router.run_correction_cycle.return_value = {
        "status": "approved",
        "schedule": {"tasks": [
            {"id": "A", "name": "Изкоп", "start_day": 1, "end_day": 8,
             "duration": 8, "dependencies": []},
        ]},
        "cycles": 1, "total_cost": 0.0,
    }
    ai.tender_report.return_value = tender
    handler.ai = ai

    project_mgr = MagicMock()
    project_mgr.current_project = {"id": "p1"}
    handler.project_mgr = project_mgr
    return handler


_ЧИСТ = {"checked": True, "error": "", "can_proceed": True, "blocking": [],
         "warnings": [], "verdicts": [], "intake": {"checked": True, "blind": []}}

_МРЪСЕН = {**_ЧИСТ, "can_proceed": False, "blocking": [{
    "key": "етапи", "title": "Дейностите са разделени по ЕТАПИ",
    "verdict": "НАРУШЕНО", "detail": "в графика няма нито един ред „ЕТАП“",
}], "verdicts": [{
    "key": "етапи", "title": "Дейностите са разделени по ЕТАПИ",
    "категория": "допускане", "severity": "БЛОКИРА", "verdict": "НАРУШЕНО",
    "citation": "Част IV.pdf: „по етапи“",
    "detail": "в графика няма нито един ред „ЕТАП“", "нужен_отговор": "",
}]}


def test_промяната_пресмята_регистъра_наново():
    handler = _handler_за_промяна(_ЧИСТ)
    handler._handle_modify_schedule("скъси изкопа с 2 дни")

    handler.ai.tender_report.assert_called_once()
    # Мери се НОВИЯТ график, не запомненият отчет.
    задачи = handler.ai.tender_report.call_args[0][1]
    assert [t["end_day"] for t in задачи] == [8]


def test_промяна_която_къса_изискване_блокира_експорта(monkeypatch):
    monkeypatch.setenv("EXPORT_POLICY", "strict")
    handler = _handler_за_промяна(_МРЪСЕН)

    result = handler._handle_modify_schedule("махни етапите")

    assert result["export"]["exportable"] is False
    assert any("ЕТАПИ" in b for b in result["export"]["export_blockers"])


def test_нарушението_се_вижда_в_отговора_след_промяна():
    handler = _handler_за_промяна(_МРЪСЕН)
    result = handler._handle_modify_schedule("махни етапите")

    assert "ЕТАПИ" in result["response"]
    assert result["tender_report"]["can_proceed"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
