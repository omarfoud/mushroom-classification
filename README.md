# Mushroom Classification Project

This repository contains a machine learning pipeline to classify mushrooms as **edible** or **poisonous** based on their physical characteristics. It uses a Random Forest Classifier trained on preprocessed tabular data.

## Project Structure

- `mashroom_pred.py`: The main Python script that handles data preprocessing, feature engineering, model training, validation, and generating predictions.
- `train.csv`: Training dataset containing physical characteristics and the target classification (`class`).
- `test.csv`: Test dataset for which predictions need to be generated.
- `submission.csv`: Generated output containing the predictions for the test dataset.
- `requirements.txt` / `req.txt`: File listing all dependencies required to run the project.

## Dataset

The dataset is from the Kaggle Playground Series S4E8 competition:

🔗 **[Download the data here](https://www.kaggle.com/competitions/playground-series-s4e8/data)**

Download `train.csv` and `test.csv` from the link above and place them in the project root directory.

## Features & Pipeline Workflow

1. **Data Preprocessing**:
   - Drops columns with high missing value ratios (greater than 10,000 missing values).
   - Imputes remaining missing values with the mode of their respective columns.
   - Drops unnecessary identifiers (like `id` column) during training.

2. **Categorical Encoding**:
   - Encodes target label (`class`) using `LabelEncoder`.
   - One-hot encodes categorical features using `pd.get_dummies`.
   - Aligns the training and test set columns, filling missing categorical categories in the test set with `0`.

3. **Model & Validation**:
   - Splits data into 80% training and 20% validation sets.
   - Trains a `RandomForestClassifier` with balanced class weights.
   - Evaluates performance using classification accuracy, precision, recall, and F1-score.

4. **Prediction Output**:
   - Generates predictions on the test set.
   - Inverse-transforms labels back to their original text categories (`edible`, `poisonous`).
   - Exports the final predictions to a competition-compliant `submission.csv`.

## Installation

Ensure you have Python installed, then install the dependencies using pip:

```bash
pip install -r requirements.txt
```

## How to Run

1. Place `train.csv` and `test.csv` in the root folder.
2. Run the classification script:

```bash
python mashroom_pred.py
```

3. Find the final predictions in `submission.csv`.
