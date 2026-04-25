.PHONY: install preprocess train evaluate agent dashboard test lint clean

install:
	pip install -r requirements.txt

preprocess:
	python scripts/preprocess.py --input data/raw/ --output data/processed/

train:
	python train.py --config configs/train_config.yaml

evaluate:
	python evaluate.py --config configs/train_config.yaml --checkpoint models/checkpoints/best_model.pt

agent:
	python agent/run_agent.py --mode simulate --data data/processed/test.pkl

dashboard:
	streamlit run dashboard/app.py --server.port 8501

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	black src/ agent/ scripts/ tests/
	isort src/ agent/ scripts/ tests/
	flake8 src/ agent/ scripts/ tests/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache/ .coverage htmlcov/
