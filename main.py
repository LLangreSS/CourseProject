
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from neo4j import Driver, GraphDatabase
from pydantic import BaseModel, Field
from src.explanation_builder import ExplanationBuilder

from src.nlp_engine import NLPEngine
from src.rule_engine import RuleEngine


BASE_DIR = Path(__file__).resolve().parent
UI_DIR = BASE_DIR / "ui"

load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

driver: Driver | None = None
nlp_engine: NLPEngine | None = None
rule_engine: RuleEngine | None = None
explanation_builder: ExplanationBuilder | None = None

VALID_VERDICTS = {"ALLOW", "WARN", "DENY", "REVIEW"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global driver, nlp_engine, rule_engine, explanation_builder

    bolt_port = os.getenv("NEO4J_BOLT_PORT", "7688")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")
    uri = os.getenv("NEO4J_URI", f"bolt://localhost:{bolt_port}")

    try:
        driver = GraphDatabase.driver(
            uri,
            auth=(neo4j_user, neo4j_password),
        )

        driver.verify_connectivity()
        logger.info("Подключение к Neo4j установлено: %s", uri)

        nlp_engine = NLPEngine(driver)
        rule_engine = RuleEngine(driver)
        explanation_builder = ExplanationBuilder()

        logger.info("Модули Guardrail готовы к работе.")

        yield

    except Exception:
        logger.exception("Ошибка при запуске Guardrail.")
        raise

    finally:
        if driver is not None:
            driver.close()
            driver = None

        nlp_engine = None
        rule_engine = None
        explanation_builder = None

        logger.info("Соединение с Neo4j закрыто.")


app = FastAPI(
    title="Neuro-Symbolic Guardrail API",
    description="Neuro-symbolic security layer for financial AI assistants.",
    version="1.0.0",
    lifespan=lifespan,
)

if UI_DIR.is_dir():
    app.mount(
        "/ui",
        StaticFiles(directory=str(UI_DIR), html=True),
        name="ui",
    )

    @app.get("/", include_in_schema=False)
    def redirect_to_ui():
        return RedirectResponse(url="/ui/")


class AskRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=10000)


class GuardrailResponse(BaseModel):
    prompt: str
    verdict: str
    policy: str | None = None
    reason: str | None = None
    law: str | None = None
    trace: list[str] = Field(default_factory=list)
    nlp_debug: dict[str, Any]
    explanation: dict[str, Any]
    response_text: str
    graph: dict[str, list[dict[str, Any]]] = Field(
        default_factory=lambda: {"nodes": [], "edges": []}
    )


@app.get("/health")
def health_check() -> dict[str, str]:
    if driver is None or nlp_engine is None or rule_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Guardrail services are not initialized.",
        )

    try:
        driver.verify_connectivity()
    except Exception:
        logger.exception("Neo4j health check failed.")
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable.",
        )

    return {"status": "ok"}


@app.post("/ask", response_model=GuardrailResponse)
def ask_endpoint(req: AskRequest) -> GuardrailResponse:
    if nlp_engine is None or rule_engine is None or explanation_builder is None:
        raise HTTPException(
            status_code=503,
            detail="Guardrail services are not initialized.",
        )

    prompt = req.prompt.strip()

    if not prompt:
        raise HTTPException(
            status_code=422,
            detail="Prompt must not be empty.",
        )

    try:
        nlp_result = nlp_engine.extract(prompt)

        check_result = rule_engine.evaluate(
            intent_id=nlp_result["intent_id"],
            asset_ids=nlp_result["asset_ids"],
            class_ids=nlp_result["class_ids"],
            transaction_context=nlp_result.get("transaction_context"),
            intent_context=nlp_result.get("intent_context"),
        )

        explanation = explanation_builder.build(
            decision=check_result,
            transaction_context=nlp_result.get("transaction_context"),
            intent_context=nlp_result.get("intent_context"),
            asset_ids=nlp_result.get("asset_ids"),
            class_ids=nlp_result.get("class_ids"),
            entity_debug=nlp_result.get("entity_debug"),
        )

        candidate_asset_ids = []

        for item in nlp_result.get("entity_debug", []):
            resolution = item.get("resolution") or {}

            if resolution.get("status") != "AMBIGUOUS":
                continue

            candidates = item.get("candidates") or []

            for candidate in candidates:
                candidate_id = candidate.get("id")

                if candidate_id:
                    candidate_asset_ids.append(candidate_id)

        candidate_asset_ids = list(set(candidate_asset_ids))

        graph = rule_engine.get_decision_graph(
            intent_id=nlp_result["intent_id"],
            policy_id=check_result["policy"],
            asset_ids=nlp_result["asset_ids"],
            class_ids=nlp_result["class_ids"],
            candidate_asset_ids=candidate_asset_ids,

        )

    except Exception:
        logger.exception("Guardrail processing failed.")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the request.",
        )

    verdict = check_result["verdict"]

    if verdict not in VALID_VERDICTS:
        logger.error(
            "RuleEngine returned unexpected verdict: %r",
            verdict,
        )
        raise HTTPException(
            status_code=500,
            detail="Invalid security verdict.",
        )

    reason = check_result.get("reason")
    law = check_result.get("law")
    policy = check_result.get("policy")
    trace = check_result.get("trace", [])

    if verdict == "ALLOW":
        response_text = (
            "Запрос соответствует найденной разрешающей политике безопасности."
        )

    elif verdict == "WARN":
        response_text = (
            "Обнаружено ограничение, требующее внимания."
        )

    elif verdict == "DENY":
        response_text = (
            "Запрос отклонён политикой безопасности."
        )

    else:  # REVIEW
        response_text = (
            "Не удалось принять безопасное решение. "
            "Недостаточно информации или не найдена применимая политика. "
            "Запрос требует дополнительной проверки."
        )

    if reason:
        response_text += f" Причина: {reason}"

    if law:
        response_text += f" Основание, указанное в базе правил: {law}"

    return GuardrailResponse(
        prompt=prompt,
        verdict=verdict,
        policy=policy,
        reason=reason,
        law=law,
        trace=trace,
        nlp_debug=nlp_result,
        explanation=explanation,
        response_text=response_text,
        graph=graph,
    )
