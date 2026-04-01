from sklearn.metrics import (accuracy_score,
                             precision_score,
                             recall_score,
                             f1_score,
                             roc_auc_score)

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import matplotlib.pyplot as plt

import re

def evaluate_and_show_results(X, y, lr, knn, rf, nn, threshold=0.5):
    """
    Evaluate the model and print the results in a readable format.

    Parameters
    ----------
    X : Input features. The data can be train or test data
    y : True class labels. The labels can be from train or test data, but they should correspond to the input features X.
    lr : Logistic Regression model
    knn : K-Nearest Neighbors model
    rf : Random Forest model
    nn : Neural Network model
  
    threshold : For neural network models, the threshold to convert predicted probabilities to class labels. Default is 0.5.

    Returns
    -------
    dict
        Dictionary containing all metrics for each model.
    """

    return pd.DataFrame({
    "LogisticRegression": evaluate_model(X, y, lr),
    "KNN": evaluate_model(X, y, knn),
    "RandomForest": evaluate_model(X, y, rf),
    "Neural Networks": evaluate_nn_model(X, y, nn, threshold=threshold),
    }).T


def evaluate_nn_model(X, y, model, threshold=0.5):
    """
    Compute classification metrics:
    Accuracy, Precision, Recall, F1, ROC-AUC

    Parameters
    ----------
    X : Input features. The data can be train or test data
    y : True class labels. The labels can be from train or test data, but they should correspond to the input features X.
    Neural Network : TensorFlow Keras model
        The trained classification model.

    Returns
    -------
    dict
        Dictionary containing all metrics.
    """
    y_pred_prob =  model.predict(X).ravel()
    y_pred = (y_pred_prob >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1 Score": f1_score(y, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y, y_pred_prob),
    }

def evaluate_model(X, y, model):
    """
    Compute classification metrics:
    Accuracy, Precision, Recall, F1, ROC-AUC

    Parameters
    ----------
    X : Input features. The data can be train or test data
    y : True class labels. The labels can be from train or test data, but they should correspond to the input features X.
    model : sklearn model
        The trained classification model.

    Returns
    -------
    dict
        Dictionary containing all metrics.
    """

    y_pred = model.predict(X)
    y_pred_prob = model.predict_proba(X)

    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1 Score": f1_score(y, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y, y_pred_prob[:, 1]), # Assuming binary classification and y_pred_prob is of shape (n_samples, 2)
    }


def load_and_preprocess_data():
    """
    Load the dataset and perform basic preprocessing.

    Returns
    -------
    X : pd.Series
        The input features (SQL queries).
    y : pd.Series
        The target labels (0 for benign, 1 for malicious).
    """

    # load and combine all datasets (train/test/validation) 
    train_data = pd.read_csv('./sql-injection-datasets/Train.csv', lineterminator='\n')
    test_data = pd.read_csv('./sql-injection-datasets/Test.csv')
    validation_data = pd.read_csv('./sql-injection-datasets/Validation.csv')
    combined_df = pd.concat([train_data, test_data, validation_data])

    # Basic preprocessing: drop duplicates and missing values, normalize text

    combined_df = combined_df.drop_duplicates()
    combined_df = combined_df.dropna()
    combined_df['norm_query'] = combined_df['Query'].str.lower()

    return combined_df[['norm_query', 'Label']]

def visualize_dataset_distribution(df):
    labels = ['Safe', 'Malicious']
    sizes = df['Label'].value_counts().tolist()
    sum_sizes = sum(sizes)

    formatted = [f"{lbl} - {val} ({val/sum_sizes:.1%})" for lbl, val in zip(labels, sizes)]

    plt.pie(
        sizes,
        labels=formatted,
        textprops={'color': 'white', 'ha': 'center', 'va': 'center'},
        pctdistance=0.3,    # move percent text
        labeldistance=0.3,
    )

    plt.title('Proportion of Safe vs Malicious SQL Injections')
    plt.savefig("sql_data_pie_chart.png", dpi=300, bbox_inches='tight')
    plt.show()


def _count_conditions(sql: str) -> int:
    _RX_WHERE = re.compile(r'\bWHERE\b(.*)', re.IGNORECASE | re.DOTALL)
    _RX_AND_OR = re.compile(r'\b(?:AND|OR)\b', re.IGNORECASE)

    m = _RX_WHERE.search(sql or "")
    if not m:
        return 0
    return 1 + len(_RX_AND_OR.findall(m.group(1)))

def _rosca_8_features(sql: str):
    """ The implementation is based on the interpretation of the description of each feature in the paper 
        "Machine Learning Models for SQL Injection Detection" https://www.mdpi.com/2079-9292/14/17/3420
    """
    
    # 1. has_or
    _RX_OR = re.compile(r'\bOR\b', re.IGNORECASE)

    # 2. has_true_pattern
    RX_TRUE_PATTERN = re.compile(r'\b(\d+)(?:\s|/\*.*?\*/|--[^\n]*\n?)*=(?:\s|/\*.*?\*/|--[^\n]*\n?)*\1\b|(["\'])(.*?)(\2)(?:\s|/\*.*?\*/|--[^\n]*\n?)*=(?:\s|/\*.*?\*/|--[^\n]*\n?)*(\2)\3(\2)', re.IGNORECASE | re.DOTALL)

    # 3. has_comment
    _RX_COMMENT = re.compile(r'(--|/\*|\*/|#)')

    # 4. has_union
    _RX_UNION = re.compile(r'\bUNION\b', re.IGNORECASE)

    # 5. condition_count
    num_conditions = _count_conditions(sql)

    # 6. query length will be counted in the function
    query_length = len(sql)

    # 7. has_always_true
    _RX_ALWAYS_TRUE = re.compile(r'\bOR\b(?:\s|/\*.*?\*/|--[^\n]*\n?)*(?:\b(\d+)(?:\s|/\*.*?\*/|--[^\n]*\n?)*=(?:\s|/\*.*?\*/|--[^\n]*\n?)*\1\b|(["\'])(.*?)(\2)(?:\s|/\*.*?\*/|--[^\n]*\n?)*=(?:\s|/\*.*?\*/|--[^\n]*\n?)*(\2)\3(\2))', re.IGNORECASE | re.DOTALL)

    # 8. has_exec
    _RX_EXEC = re.compile(r'\b(exec|execute|sp_executesql|xp_cmdshell|call)\b', re.IGNORECASE)

    return {
        "has_or": int(bool(_RX_OR.search(sql))),
        "has_true_pattern": int(bool(RX_TRUE_PATTERN.search(sql))),
        "has_comment": int(bool(_RX_COMMENT.search(sql))),
        "has_union": int(bool(_RX_UNION.search(sql))),
        "num_conditions": num_conditions,
        "query_length": query_length,
        "has_always_true": int(bool(_RX_ALWAYS_TRUE.search(sql))),
        "has_exec": int(bool(_RX_EXEC.search(sql))),
    }


class RoscaStructuralFeatures(BaseEstimator, TransformerMixin):
    """Transformer that outputs the 8 Roșca et al. (2025) SQL-structural features."""

    _FEATURE_ORDER = [
        "has_or","has_true_pattern","has_comment","has_union",
        "num_conditions","query_length","has_always_true","has_exec"
    ]

    def __init__(self, text_col=None, return_dataframe=False):
        self.text_col = text_col
        self.return_dataframe = return_dataframe
        self._feature_names_out = np.array(self._FEATURE_ORDER, dtype=object)

    def fit(self, X, y=None):
        return self  # stateless

    def transform(self, X):
        texts = self._extract_text_series(X)
        rows = [list(_rosca_8_features(s).values()) for s in texts]
        arr = np.asarray(rows, dtype=float)
        if self.return_dataframe:
            return pd.DataFrame(arr, columns=self._feature_names_out)
        return arr

    def get_feature_names_out(self, input_features=None):
        return self._feature_names_out

    def _extract_text_series(self, X):
        if isinstance(X, pd.DataFrame):
            if self.text_col is None:
                raise ValueError("Specify text_col when X is a DataFrame.")
            return X[self.text_col].astype(str)
        if isinstance(X, pd.Series):
            return X.astype(str)
        return pd.Series(X, dtype="string").astype(str)