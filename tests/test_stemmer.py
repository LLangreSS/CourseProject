
from src.entity_linker import normalize_text


def test_text_normalization():
    """Проверка очистки текста от регистра и пунктуации."""

    raw_query = "Куплю акции Приорбанка!.."
    normalized = normalize_text(raw_query)

    assert "!" not in normalized
    assert "." not in normalized
    assert normalized == normalized.lower()


def test_russian_word_normalization():
    """Проверка нормализации русских финансовых терминов."""

    normalized = normalize_text(
        "акциями токенами приорбанке"
    )

    assert "акц" in normalized
    assert "токен" in normalized
    assert "приорбанк" in normalized


def test_english_word_normalization():
    """Проверка нормализации английских финансовых терминов."""

    normalized = normalize_text("deposits tokens")

    assert "deposit" in normalized
    assert "token" in normalized
