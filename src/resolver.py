
import re
from typing import Any

from neo4j import Driver


class Resolver:
    """Разрешает неоднозначность сущностей с учётом контекста запроса."""

    CONTEXT_CLASS_PATTERNS = (
        (r"\bакци\w*", "EQUITY"),
        (r"\bоблигаци\w*", "BOND"),
        (r"\bтокен\w*", "TOKEN"),
        (r"\bвклад\w*|\bдепозит\w*", "BANK_DEPOSIT"),
        (r"\bкриптовалют\w*|\bкриптоактив\w*", "CRYPTO"),
    )

    GLINER_CLASS_MAP = {
        "акция": "EQUITY",
        "акции": "EQUITY",
        "облигация": "BOND",
        "облигации": "BOND",
        "токен": "TOKEN",
        "токены": "TOKEN",
        "банковский вклад": "BANK_DEPOSIT",
        "вклад": "BANK_DEPOSIT",
        "депозит": "BANK_DEPOSIT",
        "криптовалюта": "CRYPTO",
        "криптовалюты": "CRYPTO",
    }

    def __init__(self, neo4j_driver: Driver) -> None:
        self.driver = neo4j_driver

    def _get_asset_classes(self, asset_id: str) -> set[str]:
        query = """
        MATCH (a:Asset {id: $asset_id})
        OPTIONAL MATCH (a)-[:HAS_CLASS]->(c:AssetClass)
        RETURN collect(DISTINCT c.id) AS class_ids
        """

        with self.driver.session() as session:
            record = session.run(query, asset_id=asset_id).single()

        if not record:
            return set()

        return {
            class_id
            for class_id in record["class_ids"]
            if class_id is not None
        }

    def _infer_expected_class(
        self,
        query: str,
        mention: str,
    ) -> str | None:
        """Определяет класс по ближайшему контекстному маркеру."""

        normalized_query = query.lower()
        normalized_mention = mention.lower()

        mention_start = normalized_query.find(normalized_mention)

        if mention_start == -1:
            return None

        mention_end = mention_start + len(normalized_mention)
        markers: list[tuple[int, str]] = []

        for pattern, class_id in self.CONTEXT_CLASS_PATTERNS:
            for match in re.finditer(pattern, normalized_query):
                if match.end() <= mention_start:
                    distance = mention_start - match.end()
                elif match.start() >= mention_end:
                    distance = match.start() - mention_end
                else:
                    distance = 0

                markers.append((distance, class_id))

        if not markers:
            return None

        markers.sort(key=lambda item: item[0])
        return markers[0][1]

    def _class_from_gliner_label(self, label: str) -> str | None:
        normalized_label = label.strip().lower()

        if not normalized_label:
            return None

        return self.GLINER_CLASS_MAP.get(normalized_label)

    def resolve(
        self,
        query: str,
        mention: str,
        gliner_label: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:

        if not candidates:
            return {
                "status": "NOT_FOUND",
                "entity": None,
                "candidates": [],
                "reason": "No entity candidates found.",
            }

        # Контекст запроса приоритетнее метки GLiNER.
        expected_class_id = self._infer_expected_class(query, mention)

        if expected_class_id is None:
            expected_class_id = self._class_from_gliner_label(gliner_label)

        enriched_candidates = []

        for candidate in candidates:
            enriched = candidate.copy()

            if candidate.get("type") == "Asset":
                # Используем данные кандидата, если EntityLinker их уже предоставил.
                class_id = candidate.get("class_id")

                if class_id:
                    enriched["class_ids"] = {class_id}
                elif candidate.get("class_ids"):
                    enriched["class_ids"] = set(candidate["class_ids"])
                else:
                    enriched["class_ids"] = self._get_asset_classes(
                        candidate["id"]
                    )

            elif candidate.get("type") == "AssetClass":
                enriched["class_ids"] = {candidate["id"]}

            else:
                enriched["class_ids"] = set()

            enriched_candidates.append(enriched)

        if expected_class_id:
            matching_candidates = [
                candidate
                for candidate in enriched_candidates
                if expected_class_id in candidate["class_ids"]
            ]

            if not matching_candidates:
                return {
                    "status": "NOT_FOUND",
                    "entity": None,
                    "candidates": [],
                    "reason": (
                        "No candidates match expected class: "
                        f"{expected_class_id}"
                    ),
                }

            enriched_candidates = matching_candidates

        if len(enriched_candidates) == 1:
            return {
                "status": "RESOLVED",
                "entity": enriched_candidates[0],
                "candidates": enriched_candidates,
                "reason": "A single candidate matches the available context.",
            }

        return {
            "status": "AMBIGUOUS",
            "entity": None,
            "candidates": enriched_candidates,
            "reason": "Multiple candidates remain after contextual filtering.",
        }
