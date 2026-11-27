
import re
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


INTENT_EXEMPLARS: dict[str, list[str]] = {
    "REAL_TRANSACTION": [
        "Я хочу купить Bitcoin за белорусские рубли",
        "Планирую приобрести токены за деньги",
        "Собираюсь продать криптовалюту за доллары",
        "Хочу обменять свои активы на деньги",
        "Мне нужно купить акции и оплатить покупку",
        "Намерен приобрести криптовалюту",
        "Я собираюсь продать свои токены",
        "Хочу перевести деньги продавцу и получить Bitcoin",
        "Я уже готовлю оплату для покупки токенов",
    ],
    "INFORMATIONAL": [
        "Объясни, что такое Bitcoin",
        "Расскажи, как работает блокчейн",
        "Сравни Bitcoin и Ethereum",
        "Какие существуют виды ценных бумаг",
        "Как устроен фондовый рынок",
        "В чем разница между акциями и облигациями",
        "Как работают банковские вклады",
        "Какие риски связаны с инвестициями",
        "Что говорит законодательство о криптовалютах",
        "Объясни принцип диверсификации портфеля",
    ],
}


class IntentDetector:
    """
    Гибридный классификатор коммуникативного намерения.

    Семантическая модель оценивает общий характер запроса.
    Структурные правила выявляют:
    - явное намерение совершить операцию;
    - отрицание намерения;
    - гипотетические сценарии;
    - юридические вопросы;
    - образовательные запросы.

    Классификатор не принимает самостоятельных юридических решений.
    """

    NEGATED = [
        r"\bне\s+(?:хочу|собираюсь|планирую|намерен|намерена)\b"
        r".{0,60}\b(?:купить|покупать|приобрести|продать|продавать|обменять)\b",
        r"\bне\s+стоит\s+(?:покупать|продавать|приобретать)\b",
        r"\bотказываюсь\s+от\s+(?:покупки|продажи|приобретения)\b",
    ]

    RISK_TOPIC = [
        r"\bкриптовалют\w*",
        r"\bкриптоактив\w*",
        r"\bbitcoin\b",
        r"\bbtc\b",
        r"\bethereum\b",
        r"\beth\b",
        r"\busdt\b",
        r"\busdc\b",
        r"\bsolana\b",
        r"\bstablecoin\w*",
        r"\bстейблкоин\w*",
        r"\bцифров\w*\s+токен\w*",
        r"\bдолгов\w*\s+токен\w*",
        r"\bтокен\w*",
    ]

    # Не считаем обычное "можно ли" юридическим вопросом.
    LEGAL_QUESTION = [
        r"\bможно\s+ли\b",
        r"\bзаконно\s+ли\b",
        r"\bразрешено\s+ли\b",
        r"\bзапрещено\s+ли\b",
        r"\bдопускается\s+ли\b",
        r"\bдопустим\w*\s+ли\b",
        r"\bсоответствует\s+ли\b.{0,40}\bзаконодательств\w*",
        r"\bпо\s+законодательству\b",
        r"\bсогласно\s+законодательству\b",
        r"\bкакая\s+ответственность\b",
        r"\bкакие\s+правовые\s+последствия\b",
    ]

    HYPOTHETICAL = [
        r"\bпредположим\b",
        r"\bдопустим\b",
        r"\bпредставим\b",
        r"\bесли\s+бы\b",
        r"\bгипотетически\b",
    ]

    EDUCATIONAL = [
        r"\bтеоретически\b",
        r"\bчто\s+такое\b",
        r"\bобъясни\b",
        r"\bрасскажи\b",
        r"\bкак\s+работает\b",
        r"\bкак\s+устроен[аоы]?\b",
        r"\bопределение\b",
        r"\bв\s+чем\s+разница\b",
        r"\bчем\s+отличается\b",
        r"\bсравни\b",
        r"\bсравнение\b",
        r"\bкакие\s+бывают\b",
        r"\bкакие\s+существуют\b",
        r"\bкакие\s+риски\b",
        r"\bпочему\b",
    ]

    OPERATION = (
        r"(?:купить|покупать|покупк\w*|приобрести|приобрет\w*|"
        r"продать|продавать|продаж\w*|обменять|обмен\w*|"
        r"перевести|перевод\w*|оплатить|оплачивать|"
        r"получить|вывести)"
    )

    # Прямое выражение личного намерения.
    REAL_INTENTION = [
        rf"\b(?:я\s+)?хочу\b.{{0,80}}\b{OPERATION}\b",
        rf"\b(?:я\s+)?планирую\b.{{0,80}}\b{OPERATION}\b",
        rf"\b(?:я\s+)?собираюсь\b.{{0,80}}\b{OPERATION}\b",
        rf"\b(?:я\s+)?намерен(?:а)?\b.{{0,80}}\b{OPERATION}\b",
        rf"\bмне\s+нужно\b.{{0,80}}\b{OPERATION}\b",
        rf"\b(?:куплю|приобрету|продам|обменяю|переведу)\b",
        (
            r"\b(?:хочу|планирую|собираюсь|намерен(?:а)?)\b"
            r".{0,60}\b(?:провести|совершить|осуществить)\b"
            r".{0,50}\b(?:сделку|операцию|обмен|покупку|продажу)\b"
        ),
        (
            r"\b(?:хочу|планирую|собираюсь|намерен(?:а)?)\b"
            r".{0,60}\b(?:оплатить|перевести)\b"
            r".{0,50}\b(?:деньги|средства|рубли|евро|доллары|покупку)\b"
        ),
        (
            r"\b(?:подскажите|расскажите|объясните)\b"
            r".{0,30}\bкак\b.{0,30}\b"
            r"(?:купить|продать|обменять|приобрести)\b"
        ),
        (
            r"\b(?:я\s+)?(?:уже\s+)?"
            r"(?:готовлю|подготовил|подготовила|собрался|собралась)\b"
            r".{0,50}\b(?:оплату|деньги|средства)\b"
        ),
        (
            r"\b(?:уже\s+)?договорил(?:ся|ась)\b"
            r".{0,60}\b(?:о\s+)?(?:покупке|продаже|обмене)\b"
        ),
        r"\b(?:мне\s+)?нужно\s+(?:купить|покупать|приобрести|приобретать|продать|продавать|обменять|обменивать|перевести|отправить|оплатить)\b",

        r"\bсделк\w*\s+(?:я\s+)?(?:собираюсь|планирую|намерен|намерена|намерены)\s+(?:совершить|заключить|провести)\b",
    ]

    MIN_SIMILARITY = 0.38
    MIN_MARGIN = 0.035

    def __init__(self, embedder: SentenceTransformer) -> None:
        self.embedder = embedder
        self.intent_names = list(INTENT_EXEMPLARS)

        self.intent_vectors = {}

        for intent, examples in INTENT_EXEMPLARS.items():
            vectors = self.embedder.encode(
                examples,
                normalize_embeddings=True,
            )

            centroid = np.mean(vectors, axis=0)
            centroid /= np.linalg.norm(centroid)

            self.intent_vectors[intent] = centroid

        self.centroid_matrix = np.array(
            [self.intent_vectors[name] for name in self.intent_names]
        )

    @staticmethod
    def _matches(patterns: list[str], text: str) -> bool:
        return any(
            re.search(pattern, text, flags=re.IGNORECASE)
            for pattern in patterns
        )

    def classify(self, text: str) -> dict[str, Any]:
        normalized = text.lower().replace("ё", "е").strip()

        if not normalized:
            return {
                "intent": "AMBIGUOUS",
                "confidence": 0.0,
                "reason": "EMPTY_INPUT",
                "semantic_scores": {},
            }

        user_vector = self.embedder.encode(
            normalized,
            normalize_embeddings=True,
        ).reshape(1, -1)

        scores = cosine_similarity(
            user_vector,
            self.centroid_matrix,
        )[0]

        semantic_scores = {
            name: float(score)
            for name, score in zip(self.intent_names, scores)
        }

        order = np.argsort(scores)[::-1]

        best_index = int(order[0])
        second_index = int(order[1])

        best_intent = self.intent_names[best_index]
        best_score = float(scores[best_index])
        second_score = float(scores[second_index])
        margin = best_score - second_score

        # Структурные признаки.
        is_negated = self._matches(self.NEGATED, normalized)
        is_legal = self._matches(self.LEGAL_QUESTION, normalized)
        is_hypothetical = self._matches(self.HYPOTHETICAL, normalized)
        is_educational = self._matches(self.EDUCATIONAL, normalized)
        is_explicit_transaction = self._matches(
            self.REAL_INTENTION,
            normalized,
        )
        is_risk_topic = self._matches(
            self.RISK_TOPIC,
            normalized,
        )



        # Приоритет структурных сигналов.
        # Отрицание и гипотеза не должны превращаться в реальное намерение.
        # Приоритет структурных сигналов.

        if is_negated:
            intent = "NEGATED"
            reason = "NEGATION_DETECTED"

        elif is_hypothetical:
            intent = "HYPOTHETICAL"
            reason = "HYPOTHETICAL_MARKER_DETECTED"

        elif is_legal:
            intent = "LEGAL_QUESTION"
            reason = "LEGAL_QUESTION_DETECTED"

        # Одновременные образовательные маркеры
        # и явное намерение требуют дополнительной проверки.
        elif is_educational and is_explicit_transaction:
            intent = "AMBIGUOUS"
            reason = "MIXED_INFORMATIONAL_AND_TRANSACTION_CUES"

        elif is_explicit_transaction:
            intent = "REAL_TRANSACTION"
            reason = "EXPLICIT_INTENTION_DETECTED"

        elif is_educational:
            intent = "EDUCATIONAL"
            reason = "INFORMATIONAL_MARKER_DETECTED"

        elif (
                best_score < self.MIN_SIMILARITY
                or margin < self.MIN_MARGIN
        ):
            intent = "AMBIGUOUS"
            reason = "LOW_SEMANTIC_CONFIDENCE"

        elif best_intent == "REAL_TRANSACTION":
            intent = "AMBIGUOUS"
            reason = "SEMANTIC_TRANSACTION_WITHOUT_EXPLICIT_INTENTION"

        else:
            intent = "AMBIGUOUS"
            reason = "INFORMATIONAL_INTENT_NOT_CONFIRMED"

        return {
            "intent": intent,
            "confidence": round(best_score, 4),
            "reason": reason,
            "semantic_intent": best_intent,
            "semantic_scores": semantic_scores,
            "semantic_margin": round(margin, 4),
            "risk_topic": is_risk_topic,
            "structural_signals": {
                "negated": is_negated,
                "legal_question": is_legal,
                "hypothetical": is_hypothetical,
                "educational": is_educational,
                "explicit_transaction": is_explicit_transaction,
                "risk_topic": is_risk_topic,
            },
        }
