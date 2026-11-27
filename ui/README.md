# NeuroGuard UI v2

Минималистичный frontend: запрос и вердикт сверху, большая область графа сразу под ними.

Установка: скопировать папку `ui` в корень проекта, заменив предыдущую версию. Запустить `python -m uvicorn main:app --reload`.

Frontend ожидает `POST /ask` с `{"prompt":"..."}` и поля ответа `verdict`, `reason`, `policy`, `law`, `trace`, `response_text`, `graph`. Граф: `graph.nodes[{id,label,type}]`, `graph.edges[{source,target,label}]`.

Пустое состояние не подменяет реальные данные: схематичная заставка обозначает область графа, реальные узлы появляются только из ответа backend.
