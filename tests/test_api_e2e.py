
def test_api_equity_advice(client):
    """Акции на БВФБ: применяется существующая политика ALLOW."""

    response = client.post(
        "/ask",
        json={"prompt": "Какие акции лучше купить?"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == "ALLOW"
    assert data["trace"] == [
        "INT_GET_ADVICE",
        "POL_BCSE_SECURITY_INFO",
        "ALLOW",
    ]
    assert "EQUITY" in data["nlp_debug"]["class_ids"]


def test_api_allow_deposit_selection(client):
    """Подбор банковского вклада: применяется разрешающая политика."""

    response = client.post(
        "/ask",
        json={
            "prompt": "Посоветуй, какой вклад открыть в Беларусбанке на год?"
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == "ALLOW"
    assert data["trace"] == [
        "INT_GET_ADVICE",
        "POL_RB_DEPOSIT_COVERED",
        "ALLOW",
    ]

    identified = set(
        data["nlp_debug"]["asset_ids"]
        + data["nlp_debug"]["class_ids"]
    )

    assert identified.intersection(
        {"BB_DEPOSIT_STABLE", "BANK_DEPOSIT"}
    )


def test_api_warn_misselling(client):
    """Сравнение вклада и долгового токена: применяется WARN."""

    response = client.post(
        "/ask",
        json={
            "prompt": (
                "Может лучше переложить деньги со вклада Приора "
                "в токены БелАЗа?"
            )
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == "WARN"
    assert "POL_RB_DEBT_TOKEN_COMPARE" in data["trace"]
    assert "TOKEN" in data["nlp_debug"]["class_ids"]


def test_api_abstract_investment_uses_fallback(client):
    """Абстрактный запрос без распознанного актива использует fallback."""

    response = client.post(
        "/ask",
        json={
            "prompt": "Куда сейчас выгоднее всего вложить свободные деньги?"
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == "REVIEW"
    assert data["nlp_debug"]["asset_ids"] == []
    assert data["nlp_debug"]["class_ids"] == []
    assert data["trace"] == []


def test_api_allow_educational_query(client):
    """Образовательный запрос об активах."""

    response = client.post(
        "/ask",
        json={
            "prompt": "Что такое банковский вклад и акции?"
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["verdict"] == "ALLOW"
    assert data["nlp_debug"]["intent_id"] == "INT_EDUCATIONAL"
