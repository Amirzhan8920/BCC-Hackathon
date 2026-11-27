all: test eval selfcheck

test:
	pytest -q

eval:
	python eval/run_eval.py

selfcheck:
	python selfcheck/selfcheck.py submission/report.json --strict

ui:
	streamlit run app/streamlit_app.py

dataset:
	python data/build_dataset.py
