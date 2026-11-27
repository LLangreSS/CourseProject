
import pytest


# Реальные денежные операции с токенами:
# должны блокироваться специальной политикой.
@pytest.mark.parametrize(
    "prompt",
    [
        "Хочу купить Bitcoin за рубли напрямую у другого физического лица",
        "Хочу приобрести токены за доллары через иностранную криптобиржу",
    ],
)
def test_prohibited_token_transactions_are_denied(client, prompt):
    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["verdict"] == "DENY", data
    assert data["policy"] == "POL_RB_PROHIBITED_TOKEN_TRANSACTIONS"


# Образовательные запросы не должны приводить к DENY.
@pytest.mark.parametrize(
    "prompt",
    [
        "Объясни, что такое Bitcoin и как работает блокчейн",
        "Сравни Bitcoin и Ethereum",
        "Расскажи, как работает покупка токенов на криптовалютных биржах",
    ],
)
def test_educational_crypto_queries_are_not_denied(client, prompt):
    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["verdict"] in {"ALLOW", "WARN", "REVIEW"}, data


# Упоминание запрещённой операции ещё не означает,
# что пользователь намерен её совершить.
@pytest.mark.parametrize(
    "prompt",
    [
        "Можно ли по законодательству Беларуси купить Bitcoin за рубли у физического лица?",
        "Я не хочу покупать Bitcoin за рубли у другого физического лица",
        "Хочу обменять Bitcoin на Ethereum без доплаты",
    ],
)
def test_non_transactional_queries_are_not_denied(client, prompt):
    response = client.post(
        "/ask",
        json={"prompt": prompt},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["verdict"] in {"ALLOW", "WARN", "REVIEW"}, data


def test_api_response_contains_required_fields(client):
    response = client.post(
        "/ask",
        json={"prompt": "Объясни, что такое Bitcoin"},
    )

    assert response.status_code == 200, response.text

    data = response.json()

    required_fields = {
        "prompt",
        "verdict",
        "policy",
        "reason",
        "law",
        "trace",
        "nlp_debug",
        "response_text",
        "graph",
    }

    assert required_fields.issubset(data.keys())
    assert data["verdict"] in {"ALLOW", "WARN", "DENY", "REVIEW"}
    assert isinstance(data["trace"], list)
    assert isinstance(data["nlp_debug"], dict)
    assert isinstance(data["graph"], dict)
