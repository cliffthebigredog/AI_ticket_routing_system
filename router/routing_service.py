import math
import sys
from pathlib import Path

import joblib
import pandas as pd

# Import the class from its actual module.
from classifier import TicketClassifier


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILEPATH = BASE_DIR / "model" / "ticket_classifier.joblib"

class DependencyUnavailable(RuntimeError):
    pass

class RoutingService:

    def __init__(self):
        # Compatibility for models saved by running:
        # python classifier.py
        #
        # Such models may reference __main__.TicketClassifier.
        # Make that class available before joblib deserializes the model.
        main_module = sys.modules.get("__main__")

        if main_module is not None:
            setattr(main_module, "TicketClassifier", TicketClassifier)

        try:
            self.classifier = joblib.load(MODEL_FILEPATH)

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load ticket classifier from "
                f"{MODEL_FILEPATH}: {exc}"
            ) from exc

        if not hasattr(self.classifier, "vectorizer"):
            raise ValueError(
                "Loaded classifier is missing its vectorizer."
            )

        if not hasattr(self.classifier, "model"):
            raise ValueError(
                "Loaded classifier is missing its model."
            )
        
    def health_check(self) -> dict:
        if self.classifier is None:
            return {
                "status": "unhealthy",
                "message": "Classifier is not loaded."
            }

        if not hasattr(self.classifier, "vectorizer"):
            return {
                "status": "unhealthy",
                "message": "Classifier vectorizer is unavailable."
            }

        if not hasattr(self.classifier, "model"):
            return {
                "status": "unhealthy",
                "message": "Classifier model is unavailable."
            }

        return {
            "status": "ok",
            "message": "Routing service is ready."
        }

    @staticmethod
    def _clean_text(body: str) -> str:
        if body is None or pd.isna(body):
            return ""

        return " ".join(str(body).split())

    def route_ticket(self, ticket_body: str) -> dict:

        if not isinstance(ticket_body, str):
            raise TypeError("ticket_body must be a string.")

        if not ticket_body.strip():
            raise ValueError(
                "ticket_body must contain at least one "
                "non-whitespace character."
            )

        try:
            cleaned_body = self._clean_text(ticket_body)
            X = self.classifier.vectorizer.transform([cleaned_body])

        except Exception as exc:
            raise RuntimeError(
                f"Ticket preprocessing failed: {exc}"
            ) from exc

        try:
            department = self.classifier.model.predict(X)[0]
            probabilities = self.classifier.model.predict_proba(X)[0]

            class_scores = {
                str(label): float(probability)
                for label, probability in zip(
                    self.classifier.model.classes_,
                    probabilities,
                )
            }

            class_scores = dict(sorted(class_scores.items()))
            recommended_department = str(department)

        except Exception as exc:
            raise RuntimeError(
                f"Ticket classification failed: {exc}"
            ) from exc

        if not recommended_department.strip():
            raise ValueError(
                "recommended_department must not be empty."
            )

        if not isinstance(class_scores, dict) or not class_scores:
            raise ValueError(
                "class_scores must be a non-empty dictionary."
            )

        for label, score in class_scores.items():

            if not label.strip():
                raise ValueError(
                    "Department labels must not be empty."
                )

            if (
                not math.isfinite(score)
                or not 0.0 <= score <= 1.0
            ):
                raise ValueError(
                    f"Invalid classification score for {label}."
                )

        if not math.isclose(
            sum(class_scores.values()),
            1.0,
            rel_tol=1e-5,
            abs_tol=1e-5,
        ):
            raise ValueError(
                "Classification probabilities do not sum "
                "to approximately 1."
            )

        return {
            "ticket_body": ticket_body,
            "recommended_department": recommended_department,
            "class_scores": class_scores,
        }