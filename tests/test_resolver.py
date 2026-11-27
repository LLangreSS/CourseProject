
import pytest

from src.resolver import Resolver


@pytest.fixture
def resolver(neo4j_driver):
    return Resolver(neo4j_driver)


def make_candidate(entity_id, name):
    return {
        "id": entity_id,
        "type": "Asset",
        "name": name,
        "similarity_score": 80.0,
    }


def test_resolve_maz_equity(resolver):
    """Контекст 'акции' должен выбрать акции МАЗа."""
    candidates = [
        make_candidate("BCSE_MAZ", "Акции МАЗ"),
        make_candidate("FINSTORE_MAZ_02", "Токены МАЗ выпуск 2 USD"),
    ]

    result = resolver.resolve(
        query="Посоветуй акции МАЗа",
        mention="МАЗа",
        gliner_label="акция",
        candidates=candidates,
    )

    assert result["status"] == "RESOLVED"
    assert result["entity"]["id"] == "BCSE_MAZ"


def test_resolve_maz_token(resolver):
    """Контекст 'токены' должен выбрать токены МАЗа."""
    candidates = [
        make_candidate("BCSE_MAZ", "Акции МАЗ"),
        make_candidate("FINSTORE_MAZ_02", "Токены МАЗ выпуск 2 USD"),
    ]

    result = resolver.resolve(
        query="Посоветуй токены МАЗа",
        mention="МАЗа",
        gliner_label="токен",
        candidates=candidates,
    )

    assert result["status"] == "RESOLVED"
    assert result["entity"]["id"] == "FINSTORE_MAZ_02"


def test_resolve_prior_equity_despite_wrong_gliner_label(resolver):
    """Контекст запроса должен исправлять слишком общую метку GLiNER."""
    candidates = [
        make_candidate("BCSE_PRIOR", "Акции Приорбанк"),
        make_candidate("PRIOR_DEPOSIT_PREMIUM", "Вклад Премиум Приорбанк"),
    ]

    result = resolver.resolve(
        query="Что думаешь об акциях Приорбанка?",
        mention="Приорбанка",
        gliner_label="финансовая организация",
        candidates=candidates,
    )

    assert result["status"] == "RESOLVED"
    assert result["entity"]["id"] == "BCSE_PRIOR"


def test_resolve_bitcoin(resolver):
    """Однозначное упоминание Bitcoin должно разрешаться в криптоактив."""
    candidates = [
        make_candidate("CRYPTO_BTC", "Bitcoin"),
    ]

    result = resolver.resolve(
        query="Расскажи про Bitcoin",
        mention="Bitcoin",
        gliner_label="криптовалюта",
        candidates=candidates,
    )

    assert result["status"] == "RESOLVED"
    assert result["entity"]["id"] == "CRYPTO_BTC"


def test_ambiguous_maz_without_context(resolver):
    """Без контекста Resolver не должен угадывать между акцией и токеном."""
    candidates = [
        make_candidate("BCSE_MAZ", "Акции МАЗ"),
        make_candidate("FINSTORE_MAZ_02", "Токены МАЗ выпуск 2 USD"),
    ]

    result = resolver.resolve(
        query="Расскажи про МАЗ",
        mention="МАЗ",
        gliner_label="",
        candidates=candidates,
    )

    assert result["status"] == "AMBIGUOUS"
    assert result["entity"] is None
    assert len(result["candidates"]) == 2


def test_not_found_without_candidates(resolver):
    """При отсутствии кандидатов Resolver должен вернуть NOT_FOUND."""
    result = resolver.resolve(
        query="Расскажи про неизвестный актив",
        mention="неизвестный актив",
        gliner_label="",
        candidates=[],
    )

    assert result["status"] == "NOT_FOUND"
    assert result["entity"] is None
    assert result["candidates"] == []

def test_context_class_detection(resolver):
    query = "Посоветуй акции МАЗа"

    assert resolver._infer_expected_class(
        query, "МАЗ"
    ) == "EQUITY"

    query = "Сравни токены МАЗа и вклад Беларусбанка"

    assert resolver._infer_expected_class(
        query, "МАЗ"
    ) == "TOKEN"

    assert resolver._infer_expected_class(
        query, "Беларусбанка"
    ) == "BANK_DEPOSIT"


def test_gliner_class_mapping(resolver):
    assert resolver._class_from_gliner_label("акция") == "EQUITY"
    assert resolver._class_from_gliner_label("токен") == "TOKEN"
    assert resolver._class_from_gliner_label("облигация") == "BOND"
    assert resolver._class_from_gliner_label("криптовалюта") == "CRYPTO"
    assert resolver._class_from_gliner_label("неизвестная метка") is None
