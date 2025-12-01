# 🌸 Iris Classification MLOps Pipeline

A production-ready Machine Learning Operations (MLOps) pipeline for classifying the classic Iris dataset using DVC (Data Version Control) for experiment tracking and reproducibility.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Data%20Version%20Control-13ADC7?style=for-the-badge&logo=dvc&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=for-the-badge&logo=python&logoColor=white)

## 📋 Overview

This project demonstrates a complete MLOps workflow for building, training, and evaluating a machine learning model. The pipeline uses **DVC** to manage data versioning, track experiments, and ensure reproducibility across different environments.

### What's Inside

The repository contains a three-stage ML pipeline:

1. **Data Preparation** (`prepare.py`) - Downloads and prepares the Iris dataset from Seaborn
2. **Model Training** (`train.py`) - Trains a Random Forest Classifier with configurable hyperparameters
3. **Model Evaluation** (`evaluate.py`) - Evaluates the model and generates performance metrics

## 🏗️ Project Structure

```
MLOps/
├── data/
│   └── raw/
│       └── iris.csv          # Dataset (versioned with DVC)
├── models/
│   └── model.pkl             # Trained model artifact
├── metrics/
│   └── metrics.json          # Evaluation metrics (accuracy, F1-score)
├── src/
│   ├── prepare.py            # Data preparation script
│   ├── train.py              # Model training script
│   └── evaluate.py          # Model evaluation script
├── dvc.yaml                  # DVC pipeline configuration
├── params.yaml               # Hyperparameters configuration
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## 🔄 Pipeline Workflow

The DVC pipeline orchestrates the following stages:

```
┌─────────────┐
│   Prepare   │ → Downloads Iris dataset from Seaborn
└──────┬──────┘
       │
       ▼
┌─────────────┐
│    Train    │ → Trains RandomForestClassifier
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Evaluate   │ → Generates accuracy & F1-score metrics
└─────────────┘
```

### Pipeline Stages

- **prepare**: Downloads the Iris dataset and saves it to `data/raw/iris.csv`
- **train**: 
  - Loads the dataset and splits it into train/test sets
  - Trains a Random Forest Classifier with parameters from `params.yaml`
  - Saves the trained model to `models/model.pkl`
- **evaluate**:
  - Loads the trained model and evaluates on the full dataset
  - Computes accuracy and weighted F1-score
  - Saves metrics to `metrics/metrics.json`

## ⚙️ Configuration

Model hyperparameters are configured in `params.yaml`:

```yaml
train:
  test_size: 0.2          # Train/test split ratio
  random_state: 42        # Random seed for reproducibility
  n_estimators: 100       # Number of trees in Random Forest
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Git
- DVC

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd MLOps
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv mlops
   mlops\Scripts\activate  # Windows
   # source mlops/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize DVC** (if not already initialized)
   ```bash
   dvc init
   ```

### Running the Pipeline

**Run the complete pipeline:**
```bash
dvc repro
```

This command will:
- Execute all pipeline stages in the correct order
- Track dependencies and outputs
- Skip stages that haven't changed (caching)

**Run individual stages:**
```bash
# Prepare data
python src/prepare.py

# Train model
python src/train.py

# Evaluate model
python src/evaluate.py
```

**Add data to DVC tracking:**
```bash
dvc add data/raw/iris.csv
```

## 📊 Model Performance

The trained model achieves:
- **Accuracy**: 100% (perfect classification on Iris dataset)
- **F1-Score**: 1.0 (weighted average)

*Note: The Iris dataset is a classic, well-separated dataset, making it ideal for demonstrating MLOps workflows.*

## 🛠️ Tech Stack

- **Python** - Programming language
- **DVC** - Data version control and pipeline orchestration
- **scikit-learn** - Machine learning library (RandomForestClassifier)
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Seaborn** - Statistical data visualization (dataset source)

## 📝 License

This project is open source and available for educational purposes.

---

**Built with ❤️ for MLOps best practices**
