
import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from neo4j import Driver, GraphDatabase


# Корневая директория проекта KP.
BASE_DIR = Path(__file__).resolve().parent.parent

# Добавляем корень проекта в PYTHONPATH.
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Загружаем переменные окружения.
load_dotenv(BASE_DIR / ".env")

# Импортируем приложение после настройки путей и окружения.
from main import app


@pytest.fixture(scope="session")
def neo4j_driver() -> Driver:
    """Сессионная фикстура для подключения к Neo4j."""

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7688")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD")

    if not neo4j_password:
        pytest.fail("NEO4J_PASSWORD не задан в .env")

    driver = GraphDatabase.driver(
        uri,
        auth=(neo4j_user, neo4j_password),
    )

    with driver.session() as session:
        session.run("RETURN 1").consume()

    yield driver

    driver.close()


@pytest.fixture(scope="session")
def client(neo4j_driver: Driver):
    """Тестовый клиент FastAPI с инициализированным Lifespan."""

    with TestClient(app) as test_client:
        yield test_client
