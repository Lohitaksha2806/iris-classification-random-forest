# Iris Classification Using Random Forest

A beginner-friendly machine learning project that uses the **Random Forest Classifier** from `scikit-learn` to classify Iris flowers into three species.

## Project Overview

This project demonstrates a basic supervised machine learning classification workflow using the built-in Iris dataset from `scikit-learn`. The Python script loads and explores the dataset, trains a Random Forest classifier, makes a sample prediction, and evaluates the model using a training and testing split.

## Dataset

The Iris dataset contains 150 flower samples belonging to three species:

- Setosa
- Versicolor
- Virginica

Each sample is described by four numerical features:

- Sepal length
- Sepal width
- Petal length
- Petal width

The dataset is included in `scikit-learn`, so no separate dataset file is required.

## Algorithm

**Random Forest Classifier**

Random Forest is an ensemble learning algorithm. It builds multiple decision trees and combines their predictions to classify input data.

## Technologies Used

- Python
- scikit-learn

## Repository Structure

```text
iris-classification-random-forest/
│
├── README.md
└── iris-classification-random-forest.py
```

## Installation

Make sure Python is installed. Install the required library:

```bash
python -m pip install scikit-learn
```

## How to Run

1. Clone the repository:

   ```bash
   git clone <YOUR-GITHUB-REPOSITORY-URL>
   ```

2. Open the project folder:

   ```bash
   cd iris-classification-random-forest
   ```

3. Run the Python script:

   ```bash
   python iris-classification-random-forest.py
   ```

## Workflow

1. **Import libraries:** Import the Iris dataset loader and the Random Forest and train-test split utilities from `scikit-learn`.
2. **Load the dataset:** Load the Iris dataset, including its feature data, target labels, feature names, and species names.
3. **Explore the dataset:** Inspect the dataset information and dimensions.
4. **Create the classifier:** Initialize a `RandomForestClassifier`.
5. **Train the initial model:** Fit the classifier using the dataset and inspect the feature importances.
6. **Make a sample prediction:** Pass a sample flower's four measurements to the trained classifier and obtain the predicted species and class probabilities.
7. **Split the data:** Divide the dataset into training and testing subsets using an 80:20 split.
8. **Train and test:** Fit the classifier on the training subset and predict the labels for the testing subset.
9. **Evaluate:** Compare the predictions with the actual test labels and calculate the model's accuracy.

## Expected Sample Input

The script uses the following sample measurements for a flower:

```python
[[5.1, 3.5, 1.4, 0.2]]
```

The values are in this order:

| Feature | Value |
|---|---:|
| Sepal length | 5.1 |
| Sepal width | 3.5 |
| Petal length | 1.4 |
| Petal width | 0.2 |

The classifier predicts the flower species from these measurements. The predicted class and probability values are produced when the script is run.
