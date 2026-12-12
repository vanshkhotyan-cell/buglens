.PHONY: demo eval test

demo:
python -m streamlit run app/streamlit_app.py --server.port 8501

eval:
python -m experiments.run_final_evaluation
python -m experiments.final_acceptance

test:
python -m pytest -q
