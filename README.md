# ML Classification with DVC + Seaborn Iris Dataset

### Pipeline:
1. Prepare data
2. Train model
3. Evaluate

### Commands to run:

git init
dvc init

python src/prepare.py
dvc add data/raw/iris.csv

dvc repro
