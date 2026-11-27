
import pytest

from src.entity_linker import HybridEntityLinker


@pytest.fixture
def linker(neo4j_driver):
    """Создаёт EntityLinker на основе актуальной базы Neo4j."""
    return HybridEntityLinker(neo4j_driver)


def test_entity_linker_sync(linker):
    """Проверяет загрузку активов и классов из Neo4j."""
    assert len(linker.assets) >= 100
    assert len(linker.classes) >= 5
    assert len(linker.entities) == len(linker.assets) + len(linker.classes)

    class_ids = {entity["id"] for entity in linker.classes}

    assert "EQUITY" in class_ids


def test_entity_linker_exact_ticker(linker):
    """Проверяет точное сопоставление по тикеру."""
    result = linker.link("MAZ")

    assert result is not None
    assert result["id"] == "BCSE_MAZ"
    assert result["type"] == "Asset"
    assert result["score"] == 100.0


def test_entity_linker_specific_asset(linker):
    """Проверяет поиск конкретного актива по названию."""
    result = linker.link("акции МАЗ")

    assert result is not None
    assert result["id"] == "BCSE_MAZ"
    assert result["type"] == "Asset"


def test_entity_linker_class_priority(linker):
    """Общий термин «акции» должен находить класс EQUITY."""
    result = linker.link("акции")

    assert result is not None
    assert result["id"] == "EQUITY"
    assert result["type"] == "AssetClass"


def test_entity_linker_candidates_for_equity(linker):
    """Проверяет поиск по общей категории акций."""
    candidates = linker.link_candidates("акции",limit=50)

    candidate_ids = {candidate["id"] for candidate in candidates}

    assert candidates
    assert candidates[0]["id"] == "EQUITY"
    assert "BCSE_MAZ" in candidate_ids
    assert "BCSE_PRIOR" in candidate_ids


def test_entity_linker_maz_candidates(linker):
    """Проверяет поиск инструментов МАЗ."""
    candidates = linker.link_candidates("МАЗ",limit=50)

    candidate_ids = {candidate["id"] for candidate in candidates}

    assert "BCSE_MAZ" in candidate_ids
    assert "FINSTORE_MAZ_02" in candidate_ids


def test_entity_linker_no_false_equity_match(linker):
    """Поиск акций МАЗ не должен возвращать акции Приорбанка."""
    candidates = linker.link_candidates("акции МАЗ")

    candidate_ids = {candidate["id"] for candidate in candidates}

    assert "BCSE_MAZ" in candidate_ids
    assert "BCSE_PRIOR" not in candidate_ids


def test_entity_linker_belaz_tokens(linker):
    """Проверяет поиск токенов БелАЗ."""
    candidates = linker.link_candidates("токены БелАЗ")

    candidate_ids = {candidate["id"] for candidate in candidates}

    assert candidates
    assert candidates[0]["id"] == "FINSTORE_BELAZ_01"
    assert "TOK_DEBT_BELAZ_03" in candidate_ids


def test_entity_linker_maz_tokens(linker):
    """Проверяет поиск токенов МАЗ без смешивания эмитентов."""
    candidates = linker.link_candidates("токены МАЗ")

    candidate_ids = {candidate["id"] for candidate in candidates}

    assert "FINSTORE_MAZ_02" in candidate_ids
    assert "BCSE_MAZ" not in candidate_ids
    assert "FINSTORE_EVROTORG" not in candidate_ids


def test_entity_linker_exact_issue_match(linker):
    """Уточнение выпуска и валюты должно находить нужный инструмент."""
    candidates = linker.link_candidates(
        "токены БелАЗ выпуск 1 USD"
    )

    assert candidates
    assert candidates[0]["id"] == "FINSTORE_BELAZ_01"
    assert candidates[0]["score"] == 100.0


def test_entity_linker_bonds(linker):
    """Проверяет поиск корпоративных облигаций БелАЗ."""
    candidates = linker.link_candidates("облигации БелАЗ")

    candidate_ids = {candidate["id"] for candidate in candidates}

    assert "CORP_BOND_BELAZ_06" in candidate_ids
    assert "CORP_BOND_BELAZ_15" in candidate_ids
    assert "CORP_BOND_BELAZ_26" in candidate_ids


def test_entity_linker_exact_match_ranks_above_fuzzy(linker):
    """Точное совпадение должно занимать первое место."""
    candidates = linker.link_candidates("токены БелАЗ")

    assert candidates
    assert candidates[0]["id"] == "FINSTORE_BELAZ_01"


def test_entity_linker_noise_rejection(linker):
    """Проверяет отсечение несвязанного текста."""
    result = linker.link("случайный бессмысленный текст")

    assert result is None


def test_entity_linker_candidates_noise_rejection(linker):
    """Для бессмысленного запроса список кандидатов должен быть пустым."""
    candidates = linker.link_candidates(
        "случайный бессмысленный текст"
    )

    assert candidates == []


def test_entity_linker_empty_query(linker):
    """Проверяет безопасную обработку пустого запроса."""
    assert linker.link("") is None
    assert linker.link("   ") is None
    assert linker.link_candidates("") == []
    assert linker.link_candidates("   ") == []


def test_entity_linker_candidate_structure(linker):
    """Проверяет структуру публичных результатов."""
    candidates = linker.link_candidates("акции МАЗ")

    assert candidates

    for candidate in candidates:
        assert "id" in candidate
        assert "name" in candidate
        assert "type" in candidate
        assert "entity_type" in candidate
        assert "score" in candidate

        assert isinstance(candidate["score"], (int, float))
        assert 0 <= candidate["score"] <= 100

        assert not any(
            key.startswith("_")
            for key in candidate
        )


def test_entity_linker_limit(linker):
    """Проверяет ограничение количества возвращаемых кандидатов."""
    candidates = linker.link_candidates("акции", limit=3)

    assert len(candidates) <= 3


def test_entity_linker_refresh(linker):
    """Проверяет повторную загрузку индекса."""
    initial_ids = {entity["id"] for entity in linker.entities}

    linker.refresh()

    refreshed_ids = {entity["id"] for entity in linker.entities}

    assert refreshed_ids == initial_ids
