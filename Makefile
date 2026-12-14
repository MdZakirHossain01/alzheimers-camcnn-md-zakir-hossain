export PYTHONPATH := src

data:
	mkdir -p data/raw/extracted
	curl -L -o data/raw/alz.zip https://www.kaggle.com/api/v1/datasets/download/uraninjo/augmented-alzheimer-mri-dataset
	echo "87b0be89d24a55d03da8774129a924588c7841b14cb44cebe9865851028edbf4  data/raw/alz.zip" | sha256sum -c
	unzip -q -o data/raw/alz.zip -d data/raw/extracted

validate:
	python -m alzheimers_camcnn validate

experiments:
	python -m alzheimers_camcnn experiments

report:
	python -m alzheimers_camcnn report

test:
	python -m compileall -q src app.py
	pytest -q

lint:
	ruff check src tests app.py
