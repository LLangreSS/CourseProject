
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from neo4j import Driver


def normalize_text(value: str | None) -> str:
    """Нормализует текст для поиска и сравнения."""
    if not value:
        return ""

    value = value.lower().replace("ё", "е")
    value = re.sub(r"[«»\"'`]", " ", value)
    value = re.sub(r"[^a-zа-я0-9]+", " ", value)

    return " ".join(value.split())


def _stem_token(token: str) -> str:
    """
    Упрощённая нормализация русских окончаний.

    Это не полноценный морфологический анализатор, а вспомогательный
    механизм для сопоставления форм вроде «акция» / «акции».
    """
    if len(token) <= 3 or not re.search(r"[а-я]", token):
        return token

    suffixes = (
        "иями", "ями", "ами", "ией", "иям", "иях",
        "ого", "ему", "ому", "ыми", "ими",
        "ать", "ять", "ить", "ешь", "ете",
        "ов", "ев", "ей", "ам", "ям", "ах", "ях",
        "ую", "юю", "ая", "яя", "ое", "ее",
        "ый", "ий", "ой", "ая", "яя",
        "ы", "и", "а", "я", "у", "ю", "е", "о",
    )

    for suffix in suffixes:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[:-len(suffix)]

    return token


def _tokens(value: str) -> list[str]:
    normalized = normalize_text(value)
    return [_stem_token(token) for token in normalized.split()]


class HybridEntityLinker:
    """
    Связывает упоминания финансовых инструментов с узлами Neo4j.

    Используемая схема:
        (:Asset)-[:HAS_CLASS]->(:AssetClass)
        (:Asset)-[:ISSUED_BY]->(:Issuer)

    Индексируются:
        - Asset;
        - AssetClass.

    Узлы Issuer используются как контекст активов, но отдельно
    не возвращаются в качестве финансовых инструментов.
    """

    ASSET_QUERY = """
    MATCH (a:Asset)
    OPTIONAL MATCH (a)-[:HAS_CLASS]->(c:AssetClass)
    OPTIONAL MATCH (a)-[:ISSUED_BY]->(i:Issuer)
    RETURN
        a.id AS id,
        a.name AS name,
        a.ticker AS ticker,
        c.id AS class_id,
        c.name AS class_name,
        i.id AS issuer_id,
        i.name AS issuer_name
    ORDER BY a.id
    """

    CLASS_QUERY = """
    MATCH (c:AssetClass)
    RETURN
        c.id AS id,
        c.name AS name
    ORDER BY c.id
    """

    def __init__(
        self,
        driver: Driver,
        database: str | None = None,
        min_score: float = 35.0,
    ) -> None:
        self.driver = driver
        self.database = database
        self.min_score = min_score

        self.assets: list[dict[str, Any]] = []
        self.classes: list[dict[str, Any]] = []
        self.entities: list[dict[str, Any]] = []

        self.refresh()

    def _read_query(self, query: str) -> list[dict[str, Any]]:
        """Выполняет read-only запрос к Neo4j."""
        with self.driver.session(database=self.database) as session:
            result = session.run(query)
            return [record.data() for record in result]

    def refresh(self) -> None:
        """Полностью обновляет локальный индекс из Neo4j."""
        asset_rows = self._read_query(self.ASSET_QUERY)
        class_rows = self._read_query(self.CLASS_QUERY)

        self.assets = []
        self.classes = []

        for row in asset_rows:
            if not row.get("id") or not row.get("name"):
                continue

            entity = {
                "id": row["id"],
                "name": row["name"],
                "ticker": row.get("ticker"),
                "type": "Asset",
                "entity_type": "asset",
                "class_id": row.get("class_id"),
                "class_name": row.get("class_name"),
                "issuer_id": row.get("issuer_id"),
                "issuer_name": row.get("issuer_name"),
            }

            entity["_normalized_name"] = normalize_text(entity["name"])
            entity["_tokens"] = _tokens(entity["name"])

            if entity["ticker"]:
                entity["_normalized_ticker"] = normalize_text(entity["ticker"])
            else:
                entity["_normalized_ticker"] = ""

            self.assets.append(entity)

        for row in class_rows:
            if not row.get("id") or not row.get("name"):
                continue

            entity = {
                "id": row["id"],
                "name": row["name"],
                "ticker": None,
                "type": "AssetClass",
                "entity_type": "class",
                "class_id": row["id"],
                "class_name": row["name"],
                "issuer_id": None,
                "issuer_name": None,
            }

            entity["_normalized_name"] = normalize_text(entity["name"])
            entity["_tokens"] = _tokens(entity["name"])
            entity["_normalized_ticker"] = ""

            self.classes.append(entity)

        self.entities = self.classes + self.assets

        print(
            "[EntityLinker] Индекс обновлён: "
            f"{len(self.assets)} активов, "
            f"{len(self.classes)} классов."
        )




    @staticmethod
    def _score_entity(mention: str, entity: dict[str, Any]) -> float:
        normalized_mention = normalize_text(mention)

        if not normalized_mention:
            return 0.0

        mention_tokens = _tokens(normalized_mention)
        entity_name = entity["_normalized_name"]
        entity_tokens = entity["_tokens"]
        ticker = entity["_normalized_ticker"]

        if ticker and normalized_mention == ticker:
            return 100.0

        if normalized_mention == entity_name:
            return 100.0

        if normalized_mention in entity_name:
            return 96.0

        if not mention_tokens or not entity_tokens:
            return 0.0

        mention_set = set(mention_tokens)
        entity_set = set(entity_tokens)

        if entity["entity_type"] == "class":
            if mention_tokens == entity_tokens:
                return 98.0

            if len(mention_tokens) == 1 and mention_tokens[0] in entity_tokens:
                return 94.0

        # Определяем тип инструмента из пользовательского запроса.
        instrument_types = {
            "акц": "EQUITY",
            "облигац": "BOND",
            "токен": "TOKEN",
            "вклад": "BANK_DEPOSIT",
            "депозит": "BANK_DEPOSIT",
            "криптовалют": "CRYPTO",
        }

        expected_class = next(
            (
                instrument_types[token]
                for token in mention_tokens
                if token in instrument_types
            ),
            None,
        )

        # Не допускаем совпадения с другим классом инструмента.
        if expected_class and entity["entity_type"] == "asset":
            if entity.get("class_id") != expected_class:
                return 0.0

        generic_tokens = {
            "акц", "акция", "облигац", "токен", "вклад",
            "депозит", "выпуск", "серия", "byn", "usd", "eur",
            "рубл", "доллар", "евро", "банк",
        }

        mention_specific = mention_set - generic_tokens
        entity_specific = entity_set - generic_tokens

        if mention_specific:
            if not mention_specific.issubset(entity_specific):
                return 0.0

        common = mention_set & entity_set

        if mention_set.issubset(entity_set):
            length_penalty = max(0, len(entity_set) - len(mention_set))
            return 88.0 - min(length_penalty * 3.0, 18.0)

        overlap = len(common) / max(len(mention_set), len(entity_set))

        mention_stemmed = " ".join(mention_tokens)
        entity_stemmed = " ".join(entity_tokens)

        sequence_score = SequenceMatcher(
            None,
            mention_stemmed,
            entity_stemmed,
        ).ratio()

        return max(overlap * 75.0, sequence_score * 65.0)



    @staticmethod
    def _public_candidate(
        entity: dict[str, Any],
        score: float,
    ) -> dict[str, Any]:
        """Убирает внутренние поля индекса из результата."""
        return {
            key: value
            for key, value in entity.items()
            if not key.startswith("_")
        } | {
            "score": round(score, 2),
        }

    def link_candidates(
        self,
        mention: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Возвращает список кандидатов, отсортированный по релевантности.

        Классы и конкретные активы ранжируются независимо от количества
        записей в соответствующей категории.
        """
        if not mention or not normalize_text(mention):
            return []

        scored: list[tuple[dict[str, Any], float]] = []

        for entity in self.entities:
            score = self._score_entity(mention, entity)

            if score >= self.min_score:
                scored.append((entity, score))

        scored.sort(
            key=lambda item: (
                item[1],
                item[0]["entity_type"] == "class",
                item[0]["id"],
            ),
            reverse=True,
        )

        return [
            self._public_candidate(entity, score)
            for entity, score in scored[:limit]
        ]

    def link(self, mention: str) -> dict[str, Any] | None:
        """
        Возвращает наиболее подходящего кандидата.

        Если совпадений выше минимального порога нет, возвращает None.
        """
        candidates = self.link_candidates(mention, limit=1)
        return candidates[0] if candidates else None
