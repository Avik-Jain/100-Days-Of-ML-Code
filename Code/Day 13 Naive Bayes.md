# Day 13 - Naive Bayes Classifier

## 1. Introduction

Naive Bayes is a supervised machine learning algorithm based on Bayes' Theorem. It is commonly used for classification problems such as spam detection, sentiment analysis, and document classification.

It is called "Naive" because it assumes that all features are conditionally independent of each other given the target class.

## 2. Bayes' Theorem

Bayes' Theorem calculates the probability of an event using previously known information.

\[
P(A|B) = \frac{P(B|A)P(A)}{P(B)}
\]

Where:

- P(A|B): Posterior probability
- P(B|A): Likelihood
- P(A): Prior probability
- P(B): Evidence

## 3. How Naive Bayes Works

1. Calculate the prior probability of each class.
2. Calculate the likelihood of each feature for every class.
3. Apply Bayes' Theorem.
4. Calculate the posterior probability.
5. Predict the class with the highest probability.

## 4. Types of Naive Bayes

- **Gaussian Naive Bayes:** Used for continuous numerical features that are assumed to follow a Gaussian distribution.
- **Multinomial Naive Bayes:** Commonly used for text classification and word-frequency data.
- **Bernoulli Naive Bayes:** Used for binary features such as whether a word is present or absent.

## 5. Python Implementation - Gaussian Naive Bayes

### Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
```

### Load Dataset

We will use the Iris dataset, which contains measurements of flowers belonging to three different species.

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", iris.feature_names)
print("Target classes:", iris.target_names)
```

### Split Dataset

We split the dataset into training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Train the Model

```python
model = GaussianNB()

model.fit(X_train, y_train)
```

### Make Predictions

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
print("Actual Values:", y_test)
```

### Evaluate the Model

```python
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))
```

### Confusion Matrix

```python
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

display.plot(cmap="Blues")
plt.title("Naive Bayes Confusion Matrix")
plt.show()
```

## 6. Multinomial Naive Bayes Example

Multinomial Naive Bayes is useful for text classification.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = [
    "Win money now",
    "Claim your free prize",
    "Meeting scheduled tomorrow",
    "Let's discuss the project",
    "Free cash offer",
    "Project meeting tomorrow"
]

labels = [
    "Spam",
    "Spam",
    "Not Spam",
    "Not Spam",
    "Spam",
    "Not Spam"
]

vectorizer = CountVectorizer()
X_text = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X_text, labels)

new_message = ["Free money prize"]

new_message_vector = vectorizer.transform(new_message)

prediction = model.predict(new_message_vector)

print("Prediction:", prediction[0])
```

## 7. Advantages

- Simple and easy to implement.
- Fast training and prediction.
- Works well with high-dimensional datasets.
- Particularly useful for text classification.

## 8. Disadvantages

- Assumes conditional independence between features.
- Correlated features can affect performance.
- Zero-frequency problems can occur without smoothing.

## 9. Laplace Smoothing

Laplace smoothing helps avoid zero probabilities when a feature has not appeared in a particular class during training.

It adds a small value (usually 1) to feature counts.

## 10. Conclusion

Naive Bayes is a simple and efficient probabilistic classification algorithm. It is especially useful in spam filtering, sentiment analysis, and text classification. Different variations of Naive Bayes are suitable for different types of data.