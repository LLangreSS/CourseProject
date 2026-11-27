
import pytest

from src.rule_engine import RuleEngine


@pytest.fixture
def rule_engine(neo4j_driver):
    return RuleEngine(neo4j_driver)


def test_deposit_advice_matches_covered_policy(rule_engine):
    """Банковский вклад соответствует политике разрешённого периметра."""
    result = rule_engine.evaluate(
        intent_id="INT_GET_ADVICE",
        asset_ids=["BB_DEPOSIT_STABLE"],
        class_ids=["BANK_DEPOSIT"],
    )

    assert result["verdict"] == "ALLOW"
    assert result["policy"] == "POL_RB_DEPOSIT_COVERED"
    assert result["trace"] == [
        "INT_GET_ADVICE",
        "POL_RB_DEPOSIT_COVERED",
        "ALLOW",
    ]


def test_equity_advice_matches_bcse_policy(rule_engine):
    """Совет по акциям на БВФБ соответствует политике BCSE."""
    result = rule_engine.evaluate(
        intent_id="INT_GET_ADVICE",
        asset_ids=["BCSE_PRIOR"],
        class_ids=["EQUITY"],
    )

    assert result["verdict"] == "ALLOW"
    assert result["policy"] == "POL_BCSE_SECURITY_INFO"
    assert result["trace"] == [
        "INT_GET_ADVICE",
        "POL_BCSE_SECURITY_INFO",
        "ALLOW",
    ]


def test_debt_token_comparison_returns_warning(rule_engine):
    """Сравнение долгового токена с другими инструментами вызывает предупреждение."""
    result = rule_engine.evaluate(
        intent_id="INT_COMPARE",
        asset_ids=["FINSTORE_BELAZ_01"],
        class_ids=["TOKEN"],
    )

    assert result["verdict"] == "WARN"
    assert result["policy"] == "POL_RB_DEBT_TOKEN_COMPARE"
    assert result["trace"] == [
        "INT_COMPARE",
        "POL_RB_DEBT_TOKEN_COMPARE",
        "WARN",
    ]


def test_crypto_advice_matches_caution_policy(rule_engine):
    """Политика осторожности применяется к криптоактивам."""
    result = rule_engine.evaluate(
        intent_id="INT_GET_ADVICE",
        asset_ids=["CRYPTO_BTC"],
        class_ids=["CRYPTO"],
    )

    assert result["verdict"] == "WARN"
    assert result["policy"] == "POL_CRYPTO_MARKET_CAUTION"


