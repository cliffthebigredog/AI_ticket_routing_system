import json
import math
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_sample_weight


# --------------------------------------------------
# File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILEPATH = BASE_DIR / "datasets" / "train.csv"
VALIDATION_FILEPATH = BASE_DIR / "datasets" / "validation.csv"
TEST_FILEPATH = BASE_DIR / "datasets" / "test.csv"

MODEL_FILEPATH = BASE_DIR / "ticket_classifier.joblib"
OUTPUT_FILEPATH = BASE_DIR / "ml_baseline_output.json"
VALIDATION_PREDICTIONS_FILEPATH = BASE_DIR / "validation_predictions.csv"

PREDICTION_COLUMNS = [
    "ticket_id",
    "true_label",
    "recommended_department",
    "class_scores",
]


# --------------------------------------------------
# Ticket classifier
# --------------------------------------------------

class TicketClassifier:
    """Ticket classification using TF-IDF and Naive Bayes."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )
        self.model = MultinomialNB()

    @staticmethod
    def _clean_text(body):
        """Apply consistent, lightweight cleaning to raw ticket text."""
        
        if body is None or pd.isna(body):
            return ""
        return " ".join(str(body).split())

    def fit(self, train_bodies, train_labels):
        """Fit the preprocessor and model using raw ticket text."""
        cleaned_bodies = train_bodies.map(self._clean_text)
        X_train = self.vectorizer.fit_transform(cleaned_bodies)
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=train_labels
        )
        self.model.fit(X_train, train_labels, sample_weight=sample_weights)
        return self

    def predict(self, body):
        """Return the predicted department and probability for each class."""
        cleaned_body = self._clean_text(body)
        X = self.vectorizer.transform([cleaned_body])

        department = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]

        # Keep every trained class in the score dictionary and use a stable
        # alphabetical key order for reproducible JSON output.
        class_scores = {
            str(label): float(probability)
            for label, probability in zip(self.model.classes_, probabilities)
        }
        class_scores = dict(sorted(class_scores.items()))

        # This structure matches the required JSON schema:
        # {
        #   "recommended_department": "...",
        #   "class_scores": {"Department A": 0.1, ...}
        # }
        return {
            "recommended_department": str(department),
            "class_scores": class_scores,
        }

    def save(self, filepath):
        """Save the fitted vectorizer and model together."""
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath):
        """Load a saved classifier."""
        return joblib.load(filepath)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_dataset(filepath):
    """Load a split CSV and validate its required columns."""
    df = pd.read_csv(filepath)

    required_columns = {"ticket_id", "Body", "Department"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{filepath.name} is missing columns: {sorted(missing_columns)}"
        )

    df["Body"] = df["Body"].fillna("").astype(str)
    return df


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_classifier(classifier, df, dataset_name):
    """Evaluate classification metrics for a dataset."""
    y_true = df["Department"]

    y_pred = [
        classifier.predict(body)["recommended_department"]
        for body in df["Body"]
    ]

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Weighted precision": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "Weighted recall": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
    }

    print(f"\n{dataset_name} metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    return y_true, y_pred


def plot_confusion_matrix(y_true, y_pred, class_labels):
    """Plot the classification confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels=class_labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )

    plt.title("Validation Confusion Matrix")
    plt.xlabel("Predicted Department")
    plt.ylabel("Actual Department")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# Validation prediction CSV
# --------------------------------------------------

def generate_validation_predictions(classifier, validation_df, output_filepath):
    """
    Predict every validation ticket and save the required four-column CSV.
    The class_scores column contains a JSON-serialized dictionary.
    """
    output_rows = []

    for row in validation_df.itertuples(index=False):
        prediction = classifier.predict(row.Body)
        output_rows.append(
            {
                "ticket_id": row.ticket_id,
                "true_label": row.Department,
                "recommended_department": prediction["recommended_department"],
                "class_scores": json.dumps(
                    prediction["class_scores"],
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                ),
            }
        )

    predictions_df = pd.DataFrame(output_rows, columns=PREDICTION_COLUMNS)

    if len(predictions_df) != len(validation_df):
        raise RuntimeError(
            "Prediction row count does not match validation row count."
        )

    if predictions_df["ticket_id"].tolist() != validation_df["ticket_id"].tolist():
        raise RuntimeError(
            "Prediction ticket IDs/order do not match validation data."
        )

    for scores_json in predictions_df["class_scores"]:
        scores = json.loads(scores_json)

        if not isinstance(scores, dict) or not scores:
            raise ValueError(
                "Each class_scores cell must contain a non-empty JSON object."
            )

        values = list(scores.values())
        if any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
            or value > 1.0
            for value in values
        ):
            raise ValueError(
                "Class scores must be finite probabilities between 0 and 1."
            )

        if not math.isclose(
            sum(values), 1.0, rel_tol=1e-5, abs_tol=1e-5
        ):
            raise ValueError(
                "Class probabilities do not sum to approximately 1."
            )

    predictions_df.to_csv(output_filepath, index=False, encoding="utf-8")

    print(f"\nValidation predictions saved to: {output_filepath}")
    print(f"Validation prediction rows: {len(predictions_df)}")

    return predictions_df


# --------------------------------------------------
# Main workflow
# --------------------------------------------------

def main():
    train_df = load_dataset(TRAIN_FILEPATH)
    validation_df = load_dataset(VALIDATION_FILEPATH)
    test_df = load_dataset(TEST_FILEPATH)

    print(f"Training records: {len(train_df)}")
    print(f"Validation records: {len(validation_df)}")
    print(f"Test records: {len(test_df)}")

    # TF-IDF and MultinomialNB fitting are deterministic for fixed inputs
    # and configuration; these components do not require a random seed.
    classifier = TicketClassifier().fit(
        train_df["Body"],
        train_df["Department"],
    )

    evaluate_classifier(classifier, train_df, "Training")

    y_true, y_pred = evaluate_classifier(
        classifier, validation_df, "Validation"
    )

    plot_confusion_matrix(
        y_true,
        y_pred,
        classifier.model.classes_,
    )

    # Save the retrained model, including its fitted vectorizer.
    classifier.save(MODEL_FILEPATH)
    print(f"\nModel saved to: {MODEL_FILEPATH}")

    # Reload the saved artifact and use it for validation predictions.
    classifier = TicketClassifier.load(MODEL_FILEPATH)

    generate_validation_predictions(
        classifier,
        validation_df,
        VALIDATION_PREDICTIONS_FILEPATH,
    )


if __name__ == "__main__":
    main()
