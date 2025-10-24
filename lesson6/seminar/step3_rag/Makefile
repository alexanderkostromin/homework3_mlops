PYTHON=python
POETRY=poetry
NOTEBOOK=notebooks/rag_demo.ipynb
DATABASE=step3_rag/poses_database.json

install:
	$(POETRY) install

notebook:
	$(POETRY) run jupyter notebook $(NOTEBOOK)

run:
	@echo "Запуск RAG-агента"
	PYTHONPATH=.:../step2_function_calling/src $(POETRY) run python src/rag_agent.py
	@echo "RAG-агент завершил свою работу"
