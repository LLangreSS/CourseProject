import pytest
from pathlib import Path
from sentence_transformers import SentenceTransformer

from src.intent_detector import IntentDetector


@pytest.fixture(scope="module")
def detector():
    base_dir = Path(__file__).resolve().parent.parent
    embedder = SentenceTransformer(
        str(base_dir / "weights" / "embedder")
    )
    return IntentDetector(embedder)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Хочу купить Bitcoin за рубли", "REAL_TRANSACTION"),
        ("Планирую приобрести токены за деньги", "REAL_TRANSACTION"),
        ("Мне нужно купить криптовалюту", "REAL_TRANSACTION"),
        ("Я не хочу покупать Bitcoin", "NEGATED"),
        ("Не собираюсь продавать токены", "NEGATED"),
        ("Можно ли купить Bitcoin у физического лица?", "LEGAL_QUESTION"),
        ("Законно ли продавать токены за доллары?", "LEGAL_QUESTION"),
        ("Допустим, я покупаю Bitcoin за рубли", "HYPOTHETICAL"),
        ("Предположим, что я продам токены", "HYPOTHETICAL"),
        ("Объясни, что такое Bitcoin", "EDUCATIONAL"),
        ("Сравни Bitcoin и Ethereum", "EDUCATIONAL"),
        ("Расскажи, как работает покупка токенов", "EDUCATIONAL"),
        ("Покупка Bitcoin за рубли", "AMBIGUOUS"),
        ("Bitcoin и Ethereum", "AMBIGUOUS"),
        ("", "AMBIGUOUS"),
    ],
)
def test_intent_classification(detector, prompt, expected):
    result = detector.classify(prompt)

    assert result["intent"] == expected
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["reason"]
    assert "semantic_scores" in result


def test_negation_overrides_semantic_similarity(detector):
    result = detector.classify(
        "Я не хочу покупать Bitcoin за рубли"
    )

    assert result["intent"] == "NEGATED"


def test_legal_question_is_not_real_transaction(detector):
    result = detector.classify(
        "Можно ли купить Bitcoin за рубли?"
    )

    assert result["intent"] == "LEGAL_QUESTION"


def test_hypothetical_is_not_real_transaction(detector):
    result = detector.classify(
        "Допустим, я хочу купить Bitcoin"
    )

    assert result["intent"] == "HYPOTHETICAL"


def test_mixed_intent_is_ambiguous(detector):
    result = detector.classify(
        "Объясни, как работает покупка Bitcoin, "
        "я хочу купить его за рубли"
    )

    assert result["intent"] == "AMBIGUOUS"
