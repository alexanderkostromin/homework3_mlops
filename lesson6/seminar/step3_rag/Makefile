PYTHON=python
POETRY=poetry
DATABASE=step3_rag/poses_database.json

install:
	$(POETRY) install

run:
	@echo "Запуск RAG-агента"
	PYTHONPATH=.:../step2_function_calling/src $(POETRY) run python src/rag_agent.py
	@echo "RAG-агент завершил свою работу"
