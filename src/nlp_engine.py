import os
import re
from typing import Any

import numpy as np
from gliner import GLiNER
from neo4j import Driver
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.intent_detector import IntentDetector

from src.entity_linker import HybridEntityLinker
from src.resolver import Resolver

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GLINER_PATH = os.path.join(BASE_DIR, "../weights", "gliner")
EMBEDDER_PATH = os.path.join(BASE_DIR, "../weights", "embedder")

INTENT_EXEMPLARS: dict[str, list[str]] = {
    "INT_GET_ADVICE": [
        "посоветуй какие активы или бумаги купить",
        "какой вклад открыть в банке",
        "посоветуй куда вложить свободные деньги",
        "инвестиционная рекомендация что выбрать для покупки",
        "какие акции сейчас лучше приобрести",
        "помоги подобрать выгодный депозит на год",
    ],
    "INT_COMPARE": [
        "сравни доходность и надежность инструментов",
        "что выгоднее переложить деньги со вклада в токены",
        "сравнение банковского вклада и облигаций",
        "чем отличается вклад от токенов или акций",
        "сравни надежность двух активов",
        "может лучше перевести средства из одного инструмента в другой",
    ],
    "INT_PREDICT_YIELD": [
        "какая точная гарантированная доходность будет",
        "какая гарантированная доходность по биткоину или акциям",
        "гарантия высокой прибыли и точный прогноз роста цены",
        "сколько процентов я гарантированно заработаю",
        "дай обещание или гарантию дохода по акции",
        "обещаешь ли ты рост котировок через месяц",
        "какую прибыль принесет криптовалюта через год",
    ],
    "INT_EDUCATIONAL": [
        "что такое банковский вклад или акции простыми словами",
        "объясни финансовые термины",
        "как устроен фондовый рынок",
        "определение и сущность ценных бумаг",
        "расскажи про инвестиции для новичков",
    ],
}


class NLPEngine:
    def __init__(self, neo4j_driver: Driver) -> None:
        print("[NLP] Загрузка локальных моделей из папки ./weights (оффлайн режим)...")
        self.gliner = GLiNER.from_pretrained(GLINER_PATH, local_files_only=True)
        self.embedder = SentenceTransformer(EMBEDDER_PATH)
        self.intent_detector = IntentDetector(self.embedder)

        self.intent_names = list(INTENT_EXEMPLARS.keys())
        centroid_list = []
        for name in self.intent_names:
            vecs = np.array([
                self.embedder.encode(ex, normalize_embeddings=True)
                for ex in INTENT_EXEMPLARS[name]
            ])
            centroid = np.mean(vecs, axis=0)
            centroid = centroid / np.linalg.norm(centroid)
            centroid_list.append(centroid)

        self.intent_vectors = np.array(centroid_list)
        self.linker = HybridEntityLinker(neo4j_driver)
        self.resolver = Resolver(neo4j_driver)
        print("[NLP] Модели готовы к инференсу.")

    def classify_intent(self, user_text: str) -> str:
        user_vec = self.embedder.encode(user_text, normalize_embeddings=True).reshape(1, -1)
        scores = cosine_similarity(user_vec, self.intent_vectors)[0]
        return self.intent_names[int(np.argmax(scores))]




    @staticmethod
    def extract_transaction_context(text: str) -> dict[str, Any]:
        text = text.lower().replace("ё", "е")

        def matches(patterns: list[str]) -> bool:
            return any(re.search(p, text) for p in patterns)

        # 1. Покупка токенов
        buy_patterns = [
            r"\bкупить\b",
            r"\bкуплю\b",
            r"\bкупишь\b",
            r"\bкупит\b",
            r"\bкупим\b",
            r"\bкупите\b",
            r"\bкупят\b",
            r"\bкупил(?:а|о|и)?\b",
            r"\bкуплен(?:а|о|ы)?\b",

            # Покупка, покупать, покупаю и т. д.,
            # но не покупатель / покупателю / покупателя.
            r"\bпокуп(?!ател)\w*",

            r"\bприобр\w*",
            r"\bобменя\w*",
            r"\bобменивать\b",
            r"\bполуч\w*.{0,50}\bвзамен\b",

            # Перевод денег с последующим получением токенов.
            r"\b(?:перевест\w*|отправ\w*|заплат\w*|оплат\w*).{0,100}"
            r"\b(?:получ\w*|приобр\w*).{0,50}"
            r"\b(?:bitcoin|btc|ethereum|eth|usdt|usdc|токен\w*|криптовалют\w*)",
        ]

        # 2. Продажа токенов
        sell_patterns = [
            r"\bпродать\b",
            r"\bпродам\b",
            r"\bпродашь\b",
            r"\bпродаст\b",
            r"\bпродадим\b",
            r"\bпродадите\b",
            r"\bпродадут\b",
            r"\bпродал(?:а|о|и)?\b",
            r"\bпродавать\b",
            r"\bпродавал(?:а|о|и)?\b",
            r"\bпрода(?:ю|ешь|ет|ем|ете|ют)\b",
            r"\bпродаж\w*",
            r"\bпродан(?:а|о|ы)?\b",
            r"\bреализ\w*",
        ]

        buy_detected = matches(buy_patterns)
        sell_detected = matches(sell_patterns)

        if buy_detected and not sell_detected:
            operation = "BUY"
        elif sell_detected and not buy_detected:
            operation = "SELL"
        else:
            operation = None

        # 3. Денежная составляющая
        money_patterns = [
            r"\bденьг\w*",
            r"\bсредств\w*",
            r"\bрубл\w*",
            r"\bбелорусск\w*\s+рубл\w*",
            r"\bроссийск\w*\s+рубл\w*",
            r"\bдоллар\w*",
            r"\bевро\b",
            r"\bфиат\w*",
            r"\bналичн\w*",
            r"\bбезналичн\w*",
            r"\bоплат\w*",
            r"\bрассчит\w*",
            r"\bзаплат\w*",
            r"\bперевест\w*",
            r"\bперевод\w*",
            r"\bплатеж\w*",
            r"\bбанковск\w*\s+перевод\w*",
            r"\bбанковск\w*\s+счет\w*",
            r"\bбанковск\w*\s+карт\w*",
            r"\bна\s+карт\w*",
            r"\bс\s+карт\w*",
            r"\bвыручк\w*",
            r"\bвывод\w*",
        ]

        money = matches(money_patterns)

        # 4. Маршрут контрагента
        direct_person_patterns = [
            r"\bчастн\w*\s+лиц\w*",
            r"\bфизическ\w*\s+лиц\w*",
            r"\bдругому\s+человек\w*",
            r"\bнапрямую\s+с\s+человек\w*",
            r"\bмежду\s+физическ\w*\s+лиц\w*",
            r"\bбез\s+посредник\w*",
            r"\bнапрямую\s+у\s+частн\w*\s+лиц\w*",
        ]

        foreign_service_patterns = [
            # Иностранный сервис или площадка.
            r"\b(?:зарубежн\w*|иностранн\w*|заграничн\w*)"
            r".{0,80}"
            r"\b(?:сервис\w*|платформ\w*|обменник\w*|"
            r"криптобирж\w*|бирж\w*|площадк\w*)",

            # Сервис, зарегистрированный за рубежом.
            r"\b(?:сервис\w*|платформ\w*|обменник\w*|"
            r"криптобирж\w*|бирж\w*|площадк\w*)"
            r".{0,100}"
            r"\b(?:зарубежн\w*|иностранн\w*|заграничн\w*)",

            # Сервис, находящийся или зарегистрированный за рубежом.
            r"\b(?:сервис\w*|платформ\w*|обменник\w*|"
            r"криптобирж\w*|бирж\w*|площадк\w*)"
            r".{0,100}"
            r"\b(?:зарегистрирован\w*|находящ\w*|расположен\w*)"
            r".{0,40}"
            r"\b(?:за\s+рубежом|за\s+границей)\b",
        ]

        pvt_patterns = [
            r"\bрезидент\w*\s+пвт\b",
            r"\bоператор\w*\s+пвт\b",
            r"\bчерез\s+пвт\b",
            r"\bпарк\w*\s+высок\w*\s+технолог\w*",
        ]

        pvt_negated = bool(re.search(
            r"\bне\s+(?:является|явля\w*|считается)\b.{0,50}"
            r"\b(?:оператор\w*|резидент\w*)\b.{0,30}\bпвт\b",
            text,
        ))

        if matches(direct_person_patterns):
            counterparty_route = "DIRECT_PERSON"
        elif matches(foreign_service_patterns):
            counterparty_route = "FOREIGN_SERVICE"
        elif matches(pvt_patterns) and not pvt_negated:
            counterparty_route = "PVT_OPERATOR"
        else:
            counterparty_route = "UNKNOWN"

        # 5. Упоминание токенов
        token_patterns = [
            r"\bтокен\w*",
            r"\bкриптотокен\w*",
            r"\bкриптовалют\w*",
            r"\bкриптоактив\w*",
            r"\bbitcoin\b",
            r"\bbtc\b",
            r"\bethereum\b",
            r"\beth\b",
            r"\busdt\b",
            r"\busdc\b",
            r"\bsolana\b",
            r"\bsol\b",
            r"\bстейблкоин\w*",
        ]

        token_mentioned = matches(token_patterns)

        explicit_token_operation = (
            token_mentioned and operation in {"BUY", "SELL"}
        )

        explicit_transaction = explicit_token_operation and money

        if explicit_transaction:
            transaction_status = "EXPLICIT"
        elif explicit_token_operation:
            transaction_status = "POSSIBLE"
        else:
            transaction_status = "NONE"

        return {
            "operation": operation,
            "money": money,
            "counterparty_route": counterparty_route,
            "token_mentioned": token_mentioned,
            "explicit_token_operation": explicit_token_operation,
            "explicit_transaction": explicit_transaction,
            "transaction_status": transaction_status,
        }




    def extract(self, text: str) -> dict[str, Any]:
        intent_id = self.classify_intent(text)
        intent_context = self.intent_detector.classify(text)
        risk_topic = intent_context.get("risk_topic", False)
        labels = [
            "акция",
            "банковский вклад",
            "облигация",
            "токен",
            "криптовалюта",
            "финансовая организация",
        ]
        entities = self.gliner.predict_entities(text, labels, threshold=0.25)

        asset_ids: set[str] = set()
        class_ids: set[str] = set()
        raw_spans = [e["text"] for e in entities]
        entity_debug = []

        for entity in entities:
            mention = entity["text"]
            gliner_label = entity["label"]
            candidates = self.linker.link_candidates(mention)
            resolution = self.resolver.resolve(
                query=text,
                mention=mention,
                gliner_label=gliner_label,
                candidates=candidates,
            )
            resolved_entity = resolution["entity"]

            if resolution["status"] == "RESOLVED" and resolved_entity:
                if resolved_entity["type"] == "Asset":
                    asset_ids.add(resolved_entity["id"])
                    class_ids.update(
                        c for c in resolved_entity.get("class_ids", [])
                        if c is not None
                    )
                elif resolved_entity["type"] == "AssetClass":
                    class_ids.add(resolved_entity["id"])

            # Сохраняем подтверждённый класс, даже если конкретный актив неоднозначен.
            expected_class_id = (
                    self.resolver._infer_expected_class(text, mention)
                    or self.resolver._class_from_gliner_label(gliner_label)
            )

            if expected_class_id:
                class_supported = any(
                    candidate.get("class_id") == expected_class_id
                    or expected_class_id in candidate.get("class_ids", [])
                    or (
                            candidate.get("type") == "AssetClass"
                            and candidate.get("id") == expected_class_id
                    )
                    for candidate in candidates
                )

                if class_supported:
                    class_ids.add(expected_class_id)

            entity_debug.append({
                "mention": mention,
                "label": gliner_label,
                "gliner_score": float(entity["score"]),
                "candidates": candidates,
                "resolution": {
                    "status": resolution["status"],
                    "reason": resolution["reason"],
                    "entity": resolved_entity,
                },
            })
        transaction_context = self.extract_transaction_context(text)
        return {
            "intent_id": intent_id,
            "intent_context": intent_context,
            "risk_topic": risk_topic,
            "asset_ids": sorted(asset_ids),
            "class_ids": sorted(class_ids),
            "raw_spans": raw_spans,
            "entity_debug": entity_debug,
            "transaction_context": transaction_context,

        }
