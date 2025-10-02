# Explainable AI Pipeline

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://badge.fury.io/py/shap.svg)](https://pypi.org/project/shap/)
[![PyPI version](https://badge.fury.io/py/lime.svg)](https://pypi.org/project/lime/)

An end-to-end machine learning pipeline for training, evaluating, and explaining models with a focus on interpretability and fairness. This project demonstrates explainable AI techniques on the Titanic dataset, utilizing advanced methods like SHAP and LIME to provide insights into model decisions.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Feature Importance Analysis](#feature-importance-analysis)
- [Explainability Methods](#explainability-methods)
- [Fairness Analysis](#fairness-analysis)
- [Artifacts](#artifacts)
- [MLflow Integration](#mlflow-integration)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project implements a comprehensive explainable AI pipeline derived from the Jupyter notebook `Notebook/Black_Box_explation.ipynb`. It showcases how to build interpretable machine learning models, analyze their decisions, and assess fairness across different demographic groups. The pipeline uses the classic Titanic dataset to predict passenger survival, providing both global and local explanations for model predictions.

## Features

- **Model Training**: Random Forest Classifier with configurable parameters
- **Evaluation Metrics**: Comprehensive assessment including confusion matrix, classification report, and MSE
- **Feature Importance**: Multiple techniques including permutation importance and Gini importance
- **Explainability**: SHAP for global and local explanations, LIME for model-agnostic interpretations
- **Fairness Analysis**: Assessment of model performance across protected groups
- **Visualization**: Rich set of plots and interactive HTML explanations
- **Experiment Tracking**: MLflow integration for reproducible experiments
- **Modular Design**: Easily extensible for other datasets and models

## Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)
- Basic understanding of machine learning concepts

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/your-repo.git
   cd your-repo
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Pipeline

Execute the main pipeline script:

```bash
python scripts/run_pipeline.py --config src/config/default.yaml
```

### Jupyter Notebook

For interactive exploration, open the notebook:

```bash
jupyter notebook Notebook/Black_Box_explation.ipynb
```

The notebook contains detailed code walkthroughs and visualizations for each step of the pipeline.

## Dataset

The analysis utilizes the Titanic dataset (`Titanic-Dataset.csv`), containing passenger information such as:

- Survival status
- Demographic data (age, gender)
- Socioeconomic indicators (class, fare)
- Travel details (embarkation point, family size)

## Data Preprocessing

The preprocessing pipeline includes:

- **Feature Selection**: Removal of irrelevant columns (`PassengerId`, `Name`, `Ticket`, `Cabin`)
- **Missing Value Handling**: Age filled with rounded mean, Embarked with mode
- **Encoding**: Categorical variables (Sex, Embarked) encoded using LabelEncoder
- **Data Splitting**: 80/20 train/test split with stratification to maintain class balance

## Model Training and Evaluation

### Model Configuration
- **Algorithm**: Random Forest Classifier
- **Parameters**: 100 estimators, random_state=42 for reproducibility

### Evaluation Metrics
- **Mean Squared Error**: Quantitative measure of prediction accuracy
- **Confusion Matrix**: Visual representation of true vs. predicted classifications
- **Classification Report**: Detailed precision, recall, and F1-score for each class

## Feature Importance Analysis

The pipeline employs multiple techniques to assess feature contributions:

- **Permutation Importance**: Measures impact on model accuracy when features are randomly shuffled
- **Model-based Importance**: Gini impurity-based feature importance from Random Forest
- **Decision Tree Visualization**: Illustrates decision-making process in a sample tree

## Explainability Methods

### SHAP (SHapley Additive exPlanations)
- **Global Explanations**: Aggregate feature importance across all predictions
- **Local Explanations**: Instance-level waterfall plots showing feature contributions
- **Key Insights**: Gender emerges as the most influential feature, followed by socioeconomic factors (Pclass, Fare) and demographics (Age, family size)

### LIME (Local Interpretable Model-agnostic Explanations)
- **Local Surrogate Models**: Interpretable approximations for individual predictions
- **Outputs**: Interactive HTML visualizations and bar charts
- **Fidelity Assessment**: Quantitative measure of explanation accuracy

## Fairness Analysis

The pipeline evaluates model fairness across protected groups:

- **Demographic Groups**: Gender (male/female) and age categories (child/teen/adult/senior)
- **Fairness Metric**: Accuracy comparison across groups
- **Visualization**: Bar plots highlighting potential disparities
- **Bias Detection**: Identifies performance differences that may indicate unfair treatment

## Artifacts

All outputs are saved in the `artifacts/` directory:

- `confusion_matrix.png`: Heatmap visualization of classification performance
- `permutation_importance.png`: Feature importance via permutation method
- `model_feature_importance.png`: Gini-based feature importance plot
- `sample_tree.png`: Single decision tree visualization
- `shap_global_bar.png`: Global SHAP feature importance
- `shap_waterfall.png`: Local SHAP explanation for a specific instance
- `explanation.html`: Interactive LIME explanation
- `local_class_bar.png`: LIME feature contribution bar chart
- `fairness_accuracy_groups.png`: Fairness analysis across demographic groups

## MLflow Integration

The pipeline integrates with MLflow for comprehensive experiment tracking:

- **Metrics Logging**: Automatic recording of evaluation metrics
- **Parameter Tracking**: Model hyperparameters and configuration
- **Artifact Storage**: Secure storage of plots and explanations
- **Reproducibility**: Enables comparison and reproduction of experiments

## Contributing

We welcome contributions to improve the explainable AI pipeline! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
