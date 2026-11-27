
from unittest.mock import MagicMock

from src.rule_engine import RuleEngine


def make_engine():
    driver = MagicMock()
    engine = RuleEngine(driver)
    return engine, driver


def test_direct_p2p_token_purchase_returns_deny():
    engine, driver = make_engine()

    record = {
        "policy": "POL_RB_PROHIBITED_TOKEN_TRANSACTIONS",
        "verdict": "DENY",
        "reason": "Запрещённая денежная операция с токенами",
        "law": "Указ № 367",
    }

    driver.session.return_value.__enter__.return_value.run.return_value.single.return_value = record

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "DIRECT_PERSON",
        },
        {
            "intent": "REAL_TRANSACTION",
            "confidence": 0.95,
            "reason": "EXPLICIT_INTENTION_DETECTED",
        },
    )

    assert result is not None
    assert result["verdict"] == "DENY"
    assert result["policy"] == "POL_RB_PROHIBITED_TOKEN_TRANSACTIONS"


def test_foreign_service_token_purchase_returns_deny():
    engine, driver = make_engine()

    record = {
        "policy": "POL_RB_PROHIBITED_TOKEN_TRANSACTIONS",
        "verdict": "DENY",
        "reason": "Запрещённая денежная операция с токенами",
        "law": "Указ № 367",
    }

    driver.session.return_value.__enter__.return_value.run.return_value.single.return_value = record

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "FOREIGN_SERVICE",
        },
        {
            "intent": "REAL_TRANSACTION",
            "confidence": 0.95,
            "reason": "EXPLICIT_INTENTION_DETECTED",
        },
    )

    assert result["verdict"] == "DENY"


def test_pvt_operator_does_not_trigger_deny():
    engine, _ = make_engine()

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "PVT_OPERATOR",
        },
    )

    assert result is None


def test_token_exchange_without_money_does_not_trigger_deny():
    engine, _ = make_engine()

    result = engine._check_prohibited_token_transaction(
        "INT_COMPARE",
        {
            "explicit_token_operation": True,
            "operation": None,
            "money": False,
            "counterparty_route": "FOREIGN_SERVICE",
        },
    )

    assert result is None


def test_unknown_counterparty_does_not_trigger_deny():
    engine, _ = make_engine()

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "UNKNOWN",
        },
    )

    assert result is None


import pytest


@pytest.mark.parametrize(
    "intent",
    [
        "NEGATED",
        "HYPOTHETICAL",
        "LEGAL_QUESTION",
        "EDUCATIONAL",
    ],
)
def test_non_transaction_intent_does_not_trigger_deny(intent):
    engine, driver = make_engine()

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "DIRECT_PERSON",
        },
        {
            "intent": intent,
            "confidence": 0.95,
            "reason": "TEST",
        },
    )

    assert result is None
    driver.session.assert_not_called()


def test_ambiguous_transaction_returns_review():
    engine, driver = make_engine()

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "DIRECT_PERSON",
        },
        {
            "intent": "AMBIGUOUS",
            "confidence": 0.50,
            "reason": "LOW_SEMANTIC_CONFIDENCE",
        },
    )

    assert result is not None
    assert result["verdict"] == "REVIEW"
    assert result["policy"] is None
    driver.session.assert_not_called()


def test_missing_intent_context_does_not_trigger_deny():
    engine, driver = make_engine()

    result = engine._check_prohibited_token_transaction(
        "INT_GET_ADVICE",
        {
            "explicit_token_operation": True,
            "operation": "BUY",
            "money": True,
            "counterparty_route": "DIRECT_PERSON",
        },
    )

    assert result["verdict"] == "REVIEW"
    driver.session.assert_not_called()

