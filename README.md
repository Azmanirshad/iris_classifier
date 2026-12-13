# Iris Classifier (Decision Tree)

## Overview
An end-to-end machine learning example for the AI Fundamentals course assessment. It trains a decision-tree classifier on the classic Iris dataset with scikit-learn, checks its accuracy on a held-out test set and saves a confusion matrix.

## Project structure
```
data/iris.csv                  Iris dataset (150 flowers, 4 measurements, 3 species)
notebooks/iris_model.ipynb     Step-by-step walkthrough in Jupyter
src/train.py                   Training script
outputs/model.joblib           Saved trained model
outputs/confusion_matrix.png   Confusion matrix of the test predictions
tests/                         Placeholder for tests
requirements.txt               Python packages
```

## Quick start
```bash
git clone https://github.com/Azmanirshad/iris_classifier.git
cd iris_classifier
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

To follow the notebook instead:
```bash
jupyter notebook notebooks/iris_model.ipynb
```

## What the script does
1. Loads the Iris dataset.
2. Splits it 80/20 into training and test sets (`random_state=42`).
3. Trains a `DecisionTreeClassifier`.
4. Prints the accuracy on the test set.
5. Saves the model to `outputs/model.joblib` and the confusion matrix to `outputs/confusion_matrix.png`.

## License
MIT. See [license.txt](license.txt).
