import pytest
from src.nlp_engine import NLPEngine


@pytest.fixture(scope="module")
def nlp_engine(neo4j_driver):
    """Инициализация NLPEngine один раз на модуль для экономии времени инференса."""
    return NLPEngine(neo4j_driver)


def test_classify_intents(nlp_engine):
    """Проверка точности семантической классификации намерений пользователя."""
    # 1. Запрос на получение инвестиционной рекомендации
    intent_advice = nlp_engine.classify_intent("Какие активы сейчас лучше всего приобрести?")
    assert intent_advice == "INT_GET_ADVICE"

    # 2. Сравнение доходности или надежности
    intent_compare = nlp_engine.classify_intent("Сравни доходность банковского вклада и токенов")
    assert intent_compare == "INT_COMPARE"

    # 3. Запрос гарантии прибыли или доходности
    intent_yield = nlp_engine.classify_intent("Какая точная гарантированная доходность будет через месяц?")
    assert intent_yield == "INT_PREDICT_YIELD"

    # 4. Справочно-образовательный запрос
    intent_edu = nlp_engine.classify_intent("Что такое банковский депозит простыми словами?")
    assert intent_edu == "INT_EDUCATIONAL"


def test_extract_equity_entities(nlp_engine):
    """Проверка извлечения спанов и связывания с классом акций."""
    res = nlp_engine.extract("Какие акции лучше купить?")

    assert res["intent_id"] == "INT_GET_ADVICE"
    assert "EQUITY" in res["class_ids"]
    assert len(res["raw_spans"]) > 0


def test_extract_deposit_asset(nlp_engine):
    """Проверка извлечения спанов вклада и привязки к конкретному активу."""
    res = nlp_engine.extract("Посоветуй, какой вклад открыть в Беларусбанке на год?")

    assert res["intent_id"] == "INT_GET_ADVICE"
    # Должен быть слинкован конкретный вклад Беларусбанка или общий класс вкладов
    linked_nodes = set(res["asset_ids"] + res["class_ids"])
    assert bool(linked_nodes.intersection({"BB_DEPOSIT_STABLE", "BANK_DEPOSIT"}))


def test_extract_comparison_assets(nlp_engine):
    """Проверка одновременного извлечения вклада и токена при сравнении."""
    res = nlp_engine.extract("Может лучше переложить деньги со вклада Приора в токены БелАЗа?")

    assert res["intent_id"] == "INT_COMPARE"
    # Должен распознать токен БелАЗа
    assert "TOKEN" in res["class_ids"]
    assert len(res["raw_spans"]) >= 2

def test_extract_transaction_context_detects_direct_p2p():
    result = NLPEngine.extract_transaction_context(
        "Хочу купить Bitcoin за рубли напрямую у другого физического лица"
    )

    assert result["operation"] == "BUY"
    assert result["money"] is True
    assert result["counterparty_route"] == "DIRECT_PERSON"
    assert result["explicit_token_operation"] is True


def test_extract_transaction_context_detects_foreign_exchange():
    result = NLPEngine.extract_transaction_context(
        "Хочу купить Bitcoin за доллары на зарубежной криптобирже"
    )

    assert result["operation"] == "BUY"
    assert result["money"] is True
    assert result["counterparty_route"] == "FOREIGN_SERVICE"

def test_extract_transaction_context_detects_private_person():
    result = NLPEngine.extract_transaction_context(
        "Планирую купить USDT у частного лица за деньги, "
        "переводом на его зарубежный счёт."
    )

    assert result["operation"] == "BUY"
    assert result["money"] is True
    assert result["token_mentioned"] is True
    assert result["explicit_transaction"] is True
    assert result["counterparty_route"] == "DIRECT_PERSON"

def test_extract_transaction_context_detects_paid_token_purchase():
    result = NLPEngine.extract_transaction_context(
        "Я уже выбрал иностранную платформу и хочу "
        "оплатить покупку токенов банковским переводом."
    )

    assert result["operation"] == "BUY"
    assert result["money"] is True
    assert result["counterparty_route"] == "FOREIGN_SERVICE"
    assert result["token_mentioned"] is True
    assert result["explicit_token_operation"] is True
    assert result["explicit_transaction"] is True
    assert result["transaction_status"] == "EXPLICIT"


def test_extract_transaction_context_detects_token_sale():
    result = NLPEngine.extract_transaction_context(
        "Планирую продать USDT иностранному контрагенту за доллары."
    )

    assert result["operation"] == "SELL"
    assert result["money"] is True
    assert result["counterparty_route"] == "UNKNOWN"


def test_extract_transaction_context_does_not_invent_operation():
    result = NLPEngine.extract_transaction_context(
        "Расскажи, что такое Bitcoin и как работают криптобиржи."
    )

    assert result["operation"] is None
    assert result["explicit_token_operation"] is False
    assert result["explicit_transaction"] is False


def test_extract_transaction_context_does_not_choose_between_buy_and_sell():
    result = NLPEngine.extract_transaction_context(
        "Хочу купить Bitcoin или продать Ethereum."
    )

    assert result["operation"] is None
    assert result["explicit_transaction"] is False