.PHONY: test eval promptfoo cost smoke up down api ui

test:
	python -m pytest -q

eval:
	python scripts/run_evals.py

promptfoo:
	promptfoo eval -c promptfooconfig.yaml

cost:
	python scripts/cost_report.py

smoke:
	python scripts/smoke_test.py

up:
	docker compose up --build

down:
	docker compose down

api:
	uvicorn hcm_agent.api:app --reload

ui:
	streamlit run hcm_agent/ui.py
