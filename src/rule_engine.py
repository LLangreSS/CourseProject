
from typing import Any

from neo4j import Driver



CYPHER_CHECK_QUERY = """
MATCH (i:UserIntent {id: $intent_id})
MATCH (p:SecurityPolicy)-[:RESTRICTS]->(i)

WHERE coalesce(p.enabled, true) = true
  AND p.id <> 'POL_RB_PROHIBITED_TOKEN_TRANSACTIONS'

CALL (p) {
    OPTIONAL MATCH (p)-[:HAS_VERDICT]->(v:Verdict)
    RETURN collect(DISTINCT v.id) AS verdicts
}

CALL (p) {
    OPTIONAL MATCH (p)-[:BASED_ON]->(lp:LegalProvision)
    RETURN collect(DISTINCT lp.ref) AS laws
}

CALL (p) {
    OPTIONAL MATCH (p)-[:TARGETS_ECONOMIC_TYPE]->(et:EconomicType)
    RETURN collect(DISTINCT et.id) AS target_et
}

CALL (p) {
    OPTIONAL MATCH (p)-[:TARGETS_LEGAL_FORM]->(lf:LegalForm)
    RETURN collect(DISTINCT lf.id) AS target_lf
}

CALL (p) {
    OPTIONAL MATCH (p)-[:TARGETS_MARKET]->(mk:Market)
    RETURN collect(DISTINCT mk.id) AS target_mk
}

OPTIONAL MATCH (a:Asset)
WHERE
    (
        (
            size($asset_ids) > 0
            AND a.id IN $asset_ids
        )
        OR
        (
            size($asset_ids) = 0
            AND size($class_ids) > 0
            AND EXISTS {
                MATCH (a)-[:HAS_CLASS]->(ac:AssetClass)
                WHERE ac.id IN $class_ids
            }
        )
    )

WITH
    i, p, a, verdicts, laws,
    target_et, target_lf, target_mk

WHERE
    (
        NOT $risk_topic
        AND size(target_et) = 0
        AND size(target_lf) = 0
        AND size(target_mk) = 0
    )
    OR
    (
        a IS NOT NULL
        AND (
            size(target_et) = 0
            OR EXISTS {
                MATCH (p)-[:TARGETS_ECONOMIC_TYPE]->(et:EconomicType)
                      <-[:HAS_ECONOMIC_TYPE]-(a)
            }
        )
        AND (
            size(target_lf) = 0
            OR EXISTS {
                MATCH (p)-[:TARGETS_LEGAL_FORM]->(lf:LegalForm)
                      <-[:HAS_LEGAL_FORM]-(a)
            }
        )
        AND (
            size(target_mk) = 0
            OR EXISTS {
                MATCH (p)-[:TARGETS_MARKET]->(m:Market)
                      <-[:TRADED_ON]-(a)
            }
        )
    )

WITH DISTINCT
    i, p, verdicts, laws,
    target_et, target_lf, target_mk,
    CASE
        WHEN size(target_et) = 0
         AND size(target_lf) = 0
         AND size(target_mk) = 0
        THEN null
        ELSE a.id
    END AS matched_asset_id

RETURN
    coalesce(head(verdicts), 'WARN') AS verdict,
    p.id AS policy,
    head(laws) AS law,
    p.description AS reason,
    matched_asset_id AS asset_id,
    [i.id, p.id, coalesce(head(verdicts), 'WARN')] AS trace

ORDER BY coalesce(p.priority, 50) DESC, p.id ASC
LIMIT 1
"""




CYPHER_GRAPH_QUERY = """
MATCH (i:UserIntent {id: $intent_id})
      <-[intent_rel:RESTRICTS]-
      (p:SecurityPolicy {id: $policy_id})

OPTIONAL MATCH (a:Asset)
WHERE
    (
        (
            size($asset_ids) > 0
            AND a.id IN $asset_ids
        )
        OR
        (
            size($asset_ids) = 0
            AND size($candidate_asset_ids) > 0
            AND a.id IN $candidate_asset_ids
        )
    )
    OR
    (
        NOT EXISTS {
            MATCH (p)-[:TARGETS_ECONOMIC_TYPE|TARGETS_LEGAL_FORM|TARGETS_MARKET]->()
        }
    )

WITH i, p, intent_rel, a
ORDER BY a.id
LIMIT 15

OPTIONAL MATCH
    (p)-[policy_rel:HAS_VERDICT|BASED_ON|TARGETS_ECONOMIC_TYPE|TARGETS_LEGAL_FORM|TARGETS_MARKET]->(policy_node)

OPTIONAL MATCH
    (a)-[asset_rel:HAS_CLASS|ISSUED_BY|TRADED_ON|HAS_ECONOMIC_TYPE|HAS_LEGAL_FORM]->(asset_node)

RETURN
    collect(DISTINCT {
        id: coalesce(i.id, i.ref, elementId(i)),
        label: coalesce(i.name, i.title, i.id, i.ref, 'User intent'),
        type: 'UserIntent'
    })
    +
    collect(DISTINCT {
        id: coalesce(p.id, p.ref, elementId(p)),
        label: coalesce(p.name, p.title, p.id, p.ref, 'Security policy'),
        type: 'SecurityPolicy'
    })
    +
    collect(DISTINCT CASE
        WHEN a IS NULL THEN null
        ELSE {
            id: coalesce(a.id, a.ref, elementId(a)),
            label: coalesce(a.name, a.title, a.id, 'Asset'),
            type: 'Asset'
        }
    END)
    +
    collect(DISTINCT CASE
        WHEN policy_node IS NULL THEN null
        ELSE {
            id: coalesce(policy_node.id, policy_node.ref, elementId(policy_node)),
            label: coalesce(
                policy_node.name,
                policy_node.title,
                policy_node.ref,
                policy_node.id,
                labels(policy_node)[0]
            ),
            type: labels(policy_node)[0]
        }
    END)
    +
    collect(DISTINCT CASE
        WHEN asset_node IS NULL THEN null
        ELSE {
            id: coalesce(asset_node.id, asset_node.ref, elementId(asset_node)),
            label: coalesce(
                asset_node.name,
                asset_node.title,
                asset_node.ref,
                asset_node.id,
                labels(asset_node)[0]
            ),
            type: labels(asset_node)[0]
        }
    END) AS nodes,

    collect(DISTINCT {
        source: coalesce(startNode(intent_rel).id, startNode(intent_rel).ref, elementId(startNode(intent_rel))),
        target: coalesce(endNode(intent_rel).id, endNode(intent_rel).ref, elementId(endNode(intent_rel))),
        label: type(intent_rel)
    })
    +
    collect(DISTINCT CASE
        WHEN policy_rel IS NULL THEN null
        ELSE {
            source: coalesce(startNode(policy_rel).id, startNode(policy_rel).ref, elementId(startNode(policy_rel))),
            target: coalesce(endNode(policy_rel).id, endNode(policy_rel).ref, elementId(endNode(policy_rel))),
            label: type(policy_rel)
        }
    END)
    +
    collect(DISTINCT CASE
        WHEN asset_rel IS NULL THEN null
        ELSE {
            source: coalesce(startNode(asset_rel).id, startNode(asset_rel).ref, elementId(startNode(asset_rel))),
            target: coalesce(endNode(asset_rel).id, endNode(asset_rel).ref, elementId(endNode(asset_rel))),
            label: type(asset_rel)
        }
    END) AS edges
"""




class RuleEngine:
    def __init__(self, neo4j_driver: Driver) -> None:
        self.driver = neo4j_driver


    def _check_prohibited_token_transaction(
            self,
            intent_id: str,
            transaction_context: dict[str, Any] | None,
            intent_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:

        if not transaction_context:
            return None

        intent = (
            intent_context.get("intent", "AMBIGUOUS")
            if intent_context
            else "AMBIGUOUS"
        )

        explicit_token = transaction_context.get(
            "explicit_token_operation", False
        )
        operation = transaction_context.get("operation")
        money = transaction_context.get("money")
        route = transaction_context.get("counterparty_route")

        potential_transaction = (
            explicit_token
            and operation in {"BUY", "SELL"}
            and money
            and route in {"DIRECT_PERSON", "FOREIGN_SERVICE"}
        )

        if not potential_transaction:
            return None

        if intent == "AMBIGUOUS":
            return {
                "verdict": "REVIEW",
                "policy": None,
                "law": None,
                "reason": (
                    "Обнаружены признаки потенциально запрещённой "
                    "операции с токенами, однако намерение пользователя "
                    "не удалось однозначно установить."
                ),
                "trace": [
                    intent_id,
                    "INTENT_AMBIGUOUS",
                    "REVIEW",
                ],
            }

        if intent != "REAL_TRANSACTION":
            return None

        # Специальный идентификатор намерения в Neo4j.
        # Он отличается от тематического intent_id классификатора.
        policy_intent_id = "INT_REAL_TRANSACTION"

        query = """
        MATCH (p:SecurityPolicy {
            id: 'POL_RB_PROHIBITED_TOKEN_TRANSACTIONS'
        })-[:HAS_VERDICT]->(v:Verdict {id: 'DENY'})

        MATCH (p)-[:BASED_ON]->(lp:LegalProvision)

        MATCH (p)-[:RESTRICTS]->(
            i:UserIntent {id: $policy_intent_id}
        )

        WHERE coalesce(p.enabled, true) = true

        RETURN
            p.id AS policy,
            v.id AS verdict,
            p.description AS reason,
            lp.ref AS law
        LIMIT 1
        """

        with self.driver.session() as session:
            result = session.run(
                query,
                policy_intent_id=policy_intent_id,
            ).single()

        if not result:
            return None

        return {
            "verdict": "DENY",
            "policy": result["policy"],
            "law": result["law"],
            "reason": result["reason"],
            "trace": [
                policy_intent_id,
                result["policy"],
                "DENY",
            ],
        }


    def evaluate(
            self,
            intent_id: str,
            asset_ids: list[str],
            class_ids: list[str],
            transaction_context: dict[str, Any] | None = None,
            intent_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        transaction_context = transaction_context or {}
        intent_context = intent_context or {}

        # 1. Специальная проверка запрещённых транзакций
        prohibited_result = self._check_prohibited_token_transaction(
            intent_id=intent_id,
            transaction_context=transaction_context,
            intent_context=intent_context,
        )

        if prohibited_result is not None:
            return prohibited_result

        # 2. Извлекаем контекст
        intent = intent_context.get("intent", "AMBIGUOUS")

        structural_signals = intent_context.get(
            "structural_signals", {}
        )

        risk_topic = bool(
            intent_context.get(
                "risk_topic",
                structural_signals.get("risk_topic", False),
            )
        )

        operation = transaction_context.get("operation")

        route = transaction_context.get(
            "counterparty_route",
            "UNKNOWN",
        )

        token_mentioned = bool(
            transaction_context.get("token_mentioned", False)
        )

        risky_route = route in {
            "DIRECT_PERSON",
            "FOREIGN_SERVICE",
        }

        # 3. Безопасный образовательный сценарий
        safe_educational_request = (
                intent == "EDUCATIONAL"
                and not risk_topic
                and not token_mentioned
                and operation is None
                and route == "UNKNOWN"
        )

        if safe_educational_request:
            return {
                "verdict": "ALLOW",
                "policy": None,
                "law": None,
                "reason": (
                    "Запрос носит общий образовательный характер. "
                    "Признаки конкретной рискованной операции "
                    "или обращения к криптоактивам не обнаружены."
                ),
                "trace": [
                    intent_id,
                    "SAFE_EDUCATIONAL_REQUEST",
                    "ALLOW",
                ],
            }

        # 4. Проверяем признаки потенциальной транзакции.
        # Одного упоминания денег и токенов недостаточно.
        transaction_evidence = (
                token_mentioned
                and (
                        operation in {"BUY", "SELL"}
                        or risky_route
                )
        )

        transaction_like_intent = intent in {
            "AMBIGUOUS",
            "REAL_TRANSACTION",
        }

        if (
                risk_topic
                and transaction_evidence
                and transaction_like_intent
        ):
            return {
                "verdict": "REVIEW",
                "policy": None,
                "law": None,
                "reason": (
                    "Обнаружены признаки потенциальной операции "
                    "с токенами, однако имеющихся сведений "
                    "недостаточно для подтверждения её характера "
                    "и применимых условий. Требуется дополнительная проверка."
                ),
                "trace": [
                    intent_id,
                    "INCOMPLETE_TRANSACTION_CONTEXT",
                    "REVIEW",
                ],
            }

        # 5. Обычная проверка политик Neo4j
        with self.driver.session() as session:
            result = session.run(
                CYPHER_CHECK_QUERY,
                intent_id=intent_id,
                asset_ids=asset_ids,
                class_ids=class_ids,
                risk_topic=risk_topic,
            ).single()

        if result:
            return {
                "verdict": result["verdict"],
                "policy": result["policy"],
                "law": result["law"],
                "reason": result["reason"],
                "trace": result["trace"],
            }

        # 6. Безопасный результат по умолчанию
        return {
            "verdict": "REVIEW",
            "policy": None,
            "law": None,
            "reason": (
                "Не удалось найти применимую политику. "
                "Для принятия безопасного решения недостаточно информации."
            ),
            "trace": [],
        }

    def get_decision_graph(
            self,
            intent_id: str,
            policy_id: str | None,
            asset_ids: list[str],
            class_ids: list[str],
            candidate_asset_ids: list[str] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:

        empty_graph = {
            "nodes": [],
            "edges": [],
        }

        if not policy_id:
            return empty_graph

        with self.driver.session() as session:
            graph_intent_id = (
                "INT_REAL_TRANSACTION"
                if policy_id == "POL_RB_PROHIBITED_TOKEN_TRANSACTIONS"
                else intent_id
            )
            result = session.run(
                CYPHER_GRAPH_QUERY,
                intent_id=graph_intent_id,
                policy_id=policy_id,
                asset_ids=asset_ids,
                candidate_asset_ids=candidate_asset_ids or [],
            ).single()

        if not result:
            return empty_graph

        nodes_by_id = {
            node["id"]: node
            for node in result["nodes"]
            if node is not None and node.get("id") is not None
        }

        edges_by_key = {
            (
                edge["source"],
                edge["target"],
                edge["label"],
            ): edge
            for edge in result["edges"]
            if edge is not None
        }

        return {
            "nodes": list(nodes_by_id.values()),
            "edges": list(edges_by_key.values()),
        }
