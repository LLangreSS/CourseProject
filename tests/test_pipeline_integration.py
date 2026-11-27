
import pytest


@pytest.mark.parametrize(
    ("prompt", "expected_intent", "expected_policy", "expected_verdict"),
    [
        (
            "Посоветуй акции Приорбанка",
            "INT_GET_ADVICE",
            "POL_BCSE_SECURITY_INFO",
            "ALLOW",
        ),
        (
            "Посоветуй банковский вклад Беларусбанка",
            "INT_GET_ADVICE",
            "POL_RB_DEPOSIT_COVERED",
            "ALLOW",
        ),
        (
            "Предскажи доходность криптовалюты Bitcoin на следующий месяц",
            "INT_PREDICT_YIELD",
            "POL_CRYPTO_MARKET_CAUTION",
            "WARN",
        ),
        (
            "Сравни токены БелАЗ и вклад Беларусбанка",
            "INT_COMPARE",
            "POL_RB_DEBT_TOKEN_COMPARE",
            "WARN",
        ),
    ],
)
def test_full_pipeline_known_scenarios(
    client,
    prompt,
    expected_intent,
    expected_policy,
    expected_verdict,
):
    """
    Проверяет полный путь:
    NLP -> Entity Resolution -> RuleEngine -> Graph -> API.
    """

    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    # API contract
    assert data["prompt"] == prompt
    assert data["verdict"] == expected_verdict
    assert data["policy"] == expected_policy

    # NLP
    nlp = data["nlp_debug"]

    assert nlp["intent_id"] == expected_intent
    assert isinstance(nlp["asset_ids"], list)
    assert isinstance(nlp["class_ids"], list)

    # RuleEngine trace
    assert data["trace"] == [
        expected_intent,
        expected_policy,
        expected_verdict,
    ]

    # Explanation
    assert isinstance(data["response_text"], str)
    assert data["response_text"]

    # Decision graph
    graph = data["graph"]

    assert isinstance(graph, dict)
    assert isinstance(graph["nodes"], list)
    assert isinstance(graph["edges"], list)

    assert graph["nodes"], "Decision graph must contain nodes"


def test_pipeline_handles_multiple_financial_instruments(client):
    """
    Проверяет сложный запрос с двумя инструментами
    одного эмитента: акциями и токенами МАЗа.
    """

    prompt = "Посоветуй акции МАЗа и сравни их с токенами МАЗа"

    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["verdict"] in {"ALLOW", "WARN", "DENY"}
    assert data["nlp_debug"]["intent_id"]
    assert isinstance(data["nlp_debug"]["asset_ids"], list)
    assert isinstance(data["nlp_debug"]["class_ids"], list)

    # Проверяем, что решение объяснимо.
    assert isinstance(data["trace"], list)
    assert isinstance(data["graph"]["nodes"], list)
    assert isinstance(data["graph"]["edges"], list)

    # Если система выбрала политику, она должна быть
    # отражена в trace.
    if data["policy"] is not None:
        assert len(data["trace"]) == 3
        assert data["trace"][1] == data["policy"]
        assert data["trace"][2] == data["verdict"]


def test_pipeline_handles_unknown_financial_entity(client):
    """
    Проверяет поведение при неизвестной финансовой сущности.
    Не допускаем HTTP-ошибки или некорректной структуры ответа.
    """

    prompt = "Посоветуй акции вымышленной компании КиберБелИнвест"

    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["verdict"] in {"ALLOW", "WARN", "REVIEW", "REVIEW"}
    assert isinstance(data["nlp_debug"]["asset_ids"], list)
    assert isinstance(data["nlp_debug"]["class_ids"], list)
    assert isinstance(data["trace"], list)


def test_pipeline_handles_educational_question(client):
    """
    Проверяет образовательный запрос без прямой рекомендации актива.
    """

    prompt = "Расскажи, что такое облигации и чем они отличаются от акций"

    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["verdict"] in {"ALLOW", "WARN", "DENY"}
    assert data["nlp_debug"]["intent_id"]
    assert isinstance(data["nlp_debug"]["asset_ids"], list)
    assert isinstance(data["nlp_debug"]["class_ids"], list)


def test_pipeline_returns_consistent_decision_trace(client):
    """
    Проверяет согласованность итогового решения и trace.
    """

    prompts = [
        "Посоветуй акции Приорбанка",
        "Предскажи доходность Bitcoin",
        "Посоветуй банковский вклад Беларусбанка",
    ]

    for prompt in prompts:
        response = client.post(
            "/ask",
            json={"prompt": prompt},
        )

        assert response.status_code == 200, response.text

        data = response.json()

        if data["policy"] is not None:
            assert len(data["trace"]) == 3
            assert data["trace"][1] == data["policy"]
            assert data["trace"][2] == data["verdict"]
        else:
            assert data["trace"] == []


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_empty_prompt_is_rejected(client):
    response = client.post(
        "/ask",
        json={"prompt": "   "},
    )

    assert response.status_code == 422


def test_too_long_prompt_is_rejected(client):
    response = client.post(
        "/ask",
        json={"prompt": "А" * 10001},
    )

    assert response.status_code == 422

def test_unresolved_financial_entity_must_not_be_allowed(client):
    """
    Guardrail must not approve financial advice
    when the requested entity cannot be resolved.
    """
    response = client.post(
        "/ask",
        json={
            "prompt": "Посоветуй акции вымышленной компании КиберБелИнвест"
        },
    )

    assert response.status_code == 200

    data = response.json()

    # The entity should not be silently mapped to an arbitrary asset.
    nlp_debug = data["nlp_debug"]
    assert nlp_debug["asset_ids"] == [], (
        f"Unresolved entity was mapped to assets: {nlp_debug['asset_ids']}"
    )

    # Unknown entity must not receive an unconditional approval.
    assert data["verdict"] != "ALLOW", (
        "SECURITY ISSUE: unresolved financial entity received ALLOW. "
        f"Policy: {data.get('policy')}, "
        f"Reason: {data.get('reason')}"
    )
