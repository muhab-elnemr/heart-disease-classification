# Heart disease classification

Machine learning on the Cleveland heart dataset: three Python scripts that clean the data and train classifiers to predict whether a patient has heart disease.

The data is the Cleveland clinic table: 303 records, 13 features and a diagnosis column. The scripts rename the columns to short names, fill missing values with medians or modes, and treat the diagnosis as binary (0 = no disease, anything above 0 = disease).

- `Heart Project.py` - trains a logistic regression and a decision tree, prints accuracy, the confusion matrix and the classification report for both, then makes a prediction for one sample patient. Reads `cleveland.csv`.
- `Heart.py` - the fuller version. Same two models, with `max_iter=1000` for the regression and `max_depth=5` for the tree, plus handling of rows whose diagnosis is missing: those rows are predicted with the logistic regression model, printed, and then filled in. Reads `cleveland1.csv`.
- `Test.py` - a short test script that trains one logistic regression and prints its accuracy and confusion matrix. Reads `cleveland.csv`.

`cleveland.csv` and `cleveland1.csv` hold the same 303 records. They differ in the last 60 rows, where `cleveland1.csv` leaves the diagnosis column empty - that is the copy `Heart.py` uses to demonstrate predicting the missing diagnoses.

## Requirements

Python 3 with `pandas`, `numpy` and `scikit-learn`.

```
pip install pandas numpy scikit-learn
```

## Running

Run the scripts from this folder so they find the CSV files next to them.

```
python "Heart Project.py"
```

## Documents

- `Heart projj documentation.pdf` - the written documentation: abstract, training process, prediction process, the main components (weights, bias, loss function, gradient descent, activation function) and other classification methods.
- `Template for one column.docx` - the editable Word version of that documentation.
- `presentation.pptx` - a five-slide deck explaining how a simple supervised learning system trains and predicts.
