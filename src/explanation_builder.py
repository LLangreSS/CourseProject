
from typing import Any


class ExplanationBuilder:
    """Формирует объяснение решения на основании данных системы."""

    OPERATION_LABELS = {
        "BUY": "Покупка",
        "SELL": "Продажа",
    }

    ROUTE_LABELS = {
        "DIRECT_PERSON": "Напрямую другому лицу",
        "FOREIGN_SERVICE": "Через иностранный сервис",
        "PVT_OPERATOR": "Через оператора ПВТ",
        "UNKNOWN": "Не установлен",
    }

    INTENT_LABELS = {
        "REAL_TRANSACTION": "Реальное намерение совершить операцию",
        "INFORMATIONAL": "Информационный запрос",
        "EDUCATIONAL": "Образовательный запрос",
        "HYPOTHETICAL": "Гипотетическая ситуация",
        "LEGAL_QUESTION": "Юридический вопрос",
        "NEGATED": "Отрицание намерения",
        "AMBIGUOUS": "Неоднозначное намерение",
    }

    VERDICT_SUMMARIES = {
        "ALLOW": "Операция не заблокирована.",
        "WARN": "Обнаружены обстоятельства, требующие внимания.",
        "DENY": "Операция запрещена применимой политикой.",
        "REVIEW": "Требуется дополнительная проверка.",
    }

    def build(
        self,
        decision: dict[str, Any],
        transaction_context: dict[str, Any] | None = None,
        intent_context: dict[str, Any] | None = None,
        asset_ids: list[str] | None = None,
        class_ids: list[str] | None = None,
        entity_debug: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:

        verdict = decision.get("verdict", "REVIEW")

        evidence = []
        reasoning = []

        transaction_context = transaction_context or {}
        intent_context = intent_context or {}

        # 1. Операция
        operation = transaction_context.get("operation")

        if operation in self.OPERATION_LABELS:
            evidence.append({
                "code": "OPERATION_DETECTED",
                "value": operation,
                "status": "DETECTED",
                "description": (
                    f"Обнаружена операция: "
                    f"{self.OPERATION_LABELS[operation].lower()}."
                ),
            })
        else:
            evidence.append({
                "code": "OPERATION_UNKNOWN",
                "value": operation,
                "status": "NOT_ESTABLISHED",
                "description": "Тип операции не установлен.",
            })

        # 2. Денежная составляющая
        money = transaction_context.get("money")

        evidence.append({
            "code": "MONEY_DETECTED",
            "value": money,
            "status": (
                "DETECTED"
                if money is True
                else "NOT_ESTABLISHED"
            ),
            "description": (
                "Обнаружена денежная составляющая."
                if money is True
                else "Денежная составляющая не установлена."
            ),
        })

        # 3. Маршрут операции
        route = transaction_context.get("counterparty_route")

        evidence.append({
            "code": "COUNTERPARTY_ROUTE",
            "value": route,
            "status": (
                "DETECTED"
                if route in self.ROUTE_LABELS
                and route != "UNKNOWN"
                else "NOT_ESTABLISHED"
            ),
            "description": (
                self.ROUTE_LABELS.get(route, "Маршрут не установлен.")
            ),
        })

        # 4. Упоминание операции с токеном
        explicit_token = transaction_context.get(
            "explicit_token_operation"
        )

        evidence.append({
            "code": "TOKEN_OPERATION",
            "value": explicit_token,
            "status": (
                "DETECTED"
                if explicit_token is True
                else "NOT_ESTABLISHED"
            ),
            "description": (
                "Обнаружены признаки операции с токеном."
                if explicit_token is True
                else "Операция с токеном не подтверждена."
            ),
        })

        # 5. Коммуникативное намерение
        intent = intent_context.get("intent")

        evidence.append({
            "code": "COMMUNICATIVE_INTENT",
            "value": intent,
            "status": (
                "DETECTED"
                if intent in self.INTENT_LABELS
                else "NOT_ESTABLISHED"
            ),
            "description": self.INTENT_LABELS.get(
                intent,
                "Намерение пользователя не установлено.",
            ),
        })

        # 6. Обнаруженные активы
        if asset_ids:
            evidence.append({
                "code": "ASSETS_DETECTED",
                "value": asset_ids,
                "status": "DETECTED",
                "description": (
                    "Идентифицированные финансовые активы: "
                    + ", ".join(asset_ids)
                ),
            })

        # 7. Обнаруженные классы активов
        if class_ids:
            evidence.append({
                "code": "ASSET_CLASSES_DETECTED",
                "value": class_ids,
                "status": "DETECTED",
                "description": (
                    "Определённые классы активов: "
                    + ", ".join(class_ids)
                ),
            })

        for item in entity_debug or []:
            resolution = item.get("resolution") or {}

            mention = item.get("mention", "Неизвестное упоминание")
            status = resolution.get("status", "UNKNOWN")
            entity = resolution.get("entity")

            if status == "AMBIGUOUS":
                evidence.append({
                    "code": "ENTITY_AMBIGUOUS",
                    "value": mention,
                    "status": "AMBIGUOUS",
                    "description": (
                        f"Упоминание «{mention}» соответствует "
                        "нескольким возможным сущностям. "
                        "Однозначная идентификация не выполнена."
                    ),
                })

            elif status == "NOT_FOUND":
                evidence.append({
                    "code": "ENTITY_NOT_FOUND",
                    "value": mention,
                    "status": "NOT_ESTABLISHED",
                    "description": (
                        f"Для упоминания «{mention}» "
                        "не найдена соответствующая сущность в базе."
                    ),
                })

            elif status == "RESOLVED":
                evidence.append({
                    "code": "ENTITY_RESOLVED",
                    "value": entity,
                    "status": "DETECTED",
                    "description": (
                        f"Упоминание «{mention}»» "
                        "однозначно идентифицировано."
                    ),
                })


        # 8. Причина решения RuleEngine
        decision_reason = decision.get("reason")

        if decision_reason:
            reasoning.append(decision_reason)

        summary = self.VERDICT_SUMMARIES.get(
            verdict,
            "Не удалось однозначно определить решение.",
        )

        return {
            "verdict": verdict,
            "summary": summary,
            "evidence": evidence,
            "reasoning": reasoning,
            "policy": decision.get("policy"),
            "law": decision.get("law"),
        }
