from pathlib import Path
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


DATA_DIR = Path("/Users/linyuxin/Desktop/IDS/week_0809/data")

with open(DATA_DIR / "train_core_vs_neg.json", "r", encoding="utf-8") as f:
    train_data = json.load(f)

with open(DATA_DIR / "test_core_vs_neg.json", "r", encoding="utf-8") as f:
    test_data = json.load(f)

X_train_texts = [t for (t, y) in train_data]
y_train = [y for (t, y) in train_data]
X_test_texts = [t for (t, y) in test_data]
y_test = [y for (t, y) in test_data]

vectorizer = TfidfVectorizer(
    lowercase=True,
    min_df=5,
    max_df=0.9,
)

X_train = vectorizer.fit_transform(X_train_texts)
X_test = vectorizer.transform(X_test_texts)

clf = LogisticRegression(
    penalty="l1",
    solver="liblinear",
    max_iter=2000,
    random_state=42,
)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification report:")
print(classification_report(y_test, y_pred))

auc = roc_auc_score(y_test, y_prob)
print("ROC AUC:", round(auc, 3))

feature_names = vectorizer.get_feature_names_out()
coefficients = clf.coef_[0]
non_zero = np.count_nonzero(coefficients)

print("Non-zero coefficients:", non_zero)
print("Total coefficients:", len(coefficients))

positive_indices = np.where(coefficients > 0)[0]
positive_indices = positive_indices[np.argsort(coefficients[positive_indices])[::-1]][:15]
negative_indices = np.where(coefficients < 0)[0]
negative_indices = negative_indices[np.argsort(coefficients[negative_indices])][:15]

print("\nTop 15 positive-weight words:")
for index in positive_indices:
    print(feature_names[index], coefficients[index])

print("\nTop 15 negative-weight words:")
for index in negative_indices:
    print(feature_names[index], coefficients[index])

y_test_array = np.array(y_test)
false_positive_indices = np.where((y_test_array == 0) & (y_pred == 1))[0]
false_negative_indices = np.where((y_test_array == 1) & (y_pred == 0))[0]

print("\nFalse positives:", len(false_positive_indices))
for index in false_positive_indices[:10]:
    print(f"\nIndex: {index} | P(CORE): {y_prob[index]:.3f}\n{X_test_texts[index]}")

print("\nFalse negatives:", len(false_negative_indices))
for index in false_negative_indices[:10]:
    print(f"\nIndex: {index} | P(CORE): {y_prob[index]:.3f}\n{X_test_texts[index]}")
