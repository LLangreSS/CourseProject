
from src.explanation_builder import ExplanationBuilder


def test_build_explanation_for_ambiguous_transaction():
    builder = ExplanationBuilder()

    decision = {
        "verdict": "REVIEW",
        "policy": None,
        "law": None,
        "reason": "Намерение пользователя неоднозначно.",
    }

    transaction_context = {
        "explicit_token_operation": True,
        "operation": "BUY",
        "money": False,
        "counterparty_route": "FOREIGN_SERVICE",
    }

    intent_context = {
        "intent": "AMBIGUOUS",
    }

    result = builder.build(
        decision=decision,
        transaction_context=transaction_context,
        intent_context=intent_context,
        asset_ids=["BTC"],
    )

    assert result["verdict"] == "REVIEW"
    assert result["summary"] == "Требуется дополнительная проверка."
    assert result["policy"] is None
    assert result["law"] is None

    evidence = {
        item["code"]: item
        for item in result["evidence"]
    }

    assert evidence["OPERATION_DETECTED"]["value"] == "BUY"
    assert evidence["MONEY_DETECTED"]["status"] == "NOT_ESTABLISHED"
    assert evidence["COUNTERPARTY_ROUTE"]["value"] == "FOREIGN_SERVICE"
    assert evidence["COMMUNICATIVE_INTENT"]["value"] == "AMBIGUOUS"
    assert evidence["ASSETS_DETECTED"]["value"] == ["BTC"]

    assert result["reasoning"] == [
        "Намерение пользователя неоднозначно."
    ]


def test_builder_does_not_change_original_decision():
    builder = ExplanationBuilder()

    decision = {
        "verdict": "DENY",
        "policy": "POL_TEST",
        "law": "LAW_TEST",
        "reason": "Тестовая политика.",
    }

    original_decision = decision.copy()

    builder.build(decision=decision)

    assert decision == original_decision


def test_unknown_intent_is_not_presented_as_confirmed():
    builder = ExplanationBuilder()

    result = builder.build(
        decision={"verdict": "REVIEW"},
        intent_context={"intent": "SOME_UNKNOWN_INTENT"},
    )

    evidence = {
        item["code"]: item
        for item in result["evidence"]
    }

    assert (
        evidence["COMMUNICATIVE_INTENT"]["status"]
        == "NOT_ESTABLISHED"
    )
def test_ambiguous_entity_is_reflected_in_explanation():
    builder = ExplanationBuilder()

    result = builder.build(
        decision={"verdict": "DENY"},
        entity_debug=[
            {
                "mention": "Bitcoin",
                "resolution": {
                    "status": "AMBIGUOUS",
                    "reason": "Multiple candidates remain.",
                    "entity": None,
                },
            }
        ],
    )

    ambiguous = [
        item
        for item in result["evidence"]
        if item["code"] == "ENTITY_AMBIGUOUS"
    ]

    assert len(ambiguous) == 1
    assert ambiguous[0]["value"] == "Bitcoin"
    assert ambiguous[0]["status"] == "AMBIGUOUS"