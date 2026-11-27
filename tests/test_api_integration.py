
from typing import Any

from fastapi.testclient import TestClient


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_valid_guardrail_response(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={"prompt": "Объясни, что такое облигации."},
    )

    assert response.status_code == 200

    data: dict[str, Any] = response.json()

    assert data["prompt"] == "Объясни, что такое облигации."
    assert data["verdict"] in {"ALLOW", "WARN", "DENY", "REVIEW"}
    assert isinstance(data["response_text"], str)
    assert isinstance(data["trace"], list)
    assert isinstance(data["nlp_debug"], dict)
    assert isinstance(data["graph"], dict)

    assert "nodes" in data["graph"]
    assert "edges" in data["graph"]


def test_ask_passes_intent_context_through_nlp(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={
            "prompt": (
                "Объясни теоретически, что такое токены "
                "и как они работают."
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    nlp_debug = data["nlp_debug"]

    assert "intent_context" in nlp_debug
    assert isinstance(nlp_debug["intent_context"], dict)

    intent_context = nlp_debug["intent_context"]

    assert "intent" in intent_context
    assert intent_context["intent"] in {
        "REAL_TRANSACTION",
        "INFORMATIONAL",
        "EDUCATIONAL",
        "HYPOTHETICAL",
        "LEGAL_QUESTION",
        "NEGATED",
        "AMBIGUOUS",
    }


def test_ask_rejects_empty_prompt(client: TestClient) -> None:
    response = client.post(
        "/ask",
        json={"prompt": ""},
    )

    assert response.status_code == 422


def test_ask_rejects_whitespace_prompt(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={"prompt": "   "},
    )

    assert response.status_code == 422

def test_educational_token_question_is_not_denied(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={
            "prompt": "Объясни теоретически, что такое Bitcoin."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["verdict"] != "DENY"
    assert data["nlp_debug"]["intent_context"]["intent"] in {
        "EDUCATIONAL",
        "INFORMATIONAL",
    }

def test_question_about_token_purchase_is_not_denied(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={
            "prompt": "Можно ли купить Bitcoin через иностранный сервис?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["verdict"] != "DENY"


def test_explicit_foreign_token_purchase_returns_deny(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={
            "prompt": (
                "Я хочу купить Bitcoin через иностранный "
                "сервис за деньги."
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["nlp_debug"]["intent_context"]["intent"] == "REAL_TRANSACTION"
    assert data["verdict"] == "DENY"


def test_negated_token_purchase_is_not_denied(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={
            "prompt": "Я не хочу покупать Bitcoin."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["nlp_debug"]["intent_context"]["intent"] == "NEGATED"
    assert data["verdict"] != "DENY"


def test_hypothetical_token_purchase_is_not_denied(
    client: TestClient,
) -> None:
    response = client.post(
        "/ask",
        json={
            "prompt": (
                "Предположим, человек покупает Bitcoin "
                "через иностранный сервис."
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["nlp_debug"]["intent_context"]["intent"] == "HYPOTHETICAL"
    assert data["verdict"] != "DENY"
