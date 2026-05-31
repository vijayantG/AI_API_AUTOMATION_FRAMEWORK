"""Validation helpers for LLM API responses."""
from typing import Dict, Any, List, Tuple
from utils.logger import get_logger

logger = get_logger(__name__)


class ResponseValidator:
    """Validates LLM API responses against schema and business rules."""

    @staticmethod
    def validate_response_schema(response: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate response schema from HF API.

        Expected format:
        {
            "sequence": "...",
            "labels": [...],
            "scores": [...]
        }
        """
        required_fields = ["sequence", "labels", "scores"]
        for field in required_fields:
            if field not in response:
                error = f"Missing required field: {field}"
                logger.error(error)
                return False, error

        if not isinstance(response["labels"], list):
            error = "Field 'labels' must be a list"
            logger.error(error)
            return False, error

        if not isinstance(response["scores"], list):
            error = "Field 'scores' must be a list"
            logger.error(error)
            return False, error

        if len(response["labels"]) != len(response["scores"]):
            error = f"Labels and scores length mismatch: {len(response['labels'])} labels vs {len(response['scores'])} scores"
            logger.error(error)
            return False, error

        logger.info("Response schema validation passed")
        return True, ""

    @staticmethod
    def validate_confidence_scores(scores: List[float], threshold: float) -> Tuple[bool, str]:
        """Validate confidence scores meet threshold.

        Args:
            scores: List of confidence scores
            threshold: Minimum confidence threshold (0.0-1.0)
        """
        if not scores:
            error = "No scores to validate"
            logger.error(error)
            return False, error

        max_score = max(scores)
        if max_score < threshold:
            error = f"Max confidence score {max_score} below threshold {threshold}"
            logger.warning(error)
            return False, error

        logger.info(f"Confidence score {max_score} meets threshold {threshold}")
        return True, ""

    @staticmethod
    def validate_labels_in_allowed_set(labels: List[str], allowed: List[str]) -> Tuple[bool, str]:
        """Validate returned labels are in allowed set.

        Args:
            labels: Classification labels from API
            allowed: List of allowed labels
        """
        invalid_labels = [label for label in labels if label not in allowed]
        if invalid_labels:
            error = f"Invalid labels found: {invalid_labels}"
            logger.error(error)
            return False, error

        logger.info(f"All labels are in allowed set: {labels}")
        return True, ""

    @staticmethod
    def validate_response_time(elapsed_ms: float, threshold_ms: float) -> Tuple[bool, str]:
        """Validate response time is within threshold.

        Args:
            elapsed_ms: Response time in milliseconds
            threshold_ms: Maximum allowed response time
        """
        if elapsed_ms > threshold_ms:
            error = f"Response time {elapsed_ms}ms exceeds threshold {threshold_ms}ms"
            logger.warning(error)
            return False, error

        logger.info(f"Response time {elapsed_ms}ms is within threshold {threshold_ms}ms")
        return True, ""

    @staticmethod
    def validate_scores_are_valid_probabilities(scores: List[float]) -> Tuple[bool, str]:
        """Validate scores are valid probabilities (0.0-1.0)."""
        for score in scores:
            if not isinstance(score, (int, float)):
                error = f"Score must be numeric, got {type(score)}"
                logger.error(error)
                return False, error

            if score < 0.0 or score > 1.0:
                error = f"Score {score} is outside valid range [0.0, 1.0]"
                logger.error(error)
                return False, error

        logger.info("All scores are valid probabilities")
        return True, ""


class PayloadBuilder:
    """Builds payloads for HF zero-shot classification API."""

    @staticmethod
    def build_classification_payload(
        text: str,
        candidate_labels: List[str],
    ) -> Dict[str, Any]:
        """Build payload for zero-shot classification.

        Args:
            text: Text to classify
            candidate_labels: List of possible labels
        """
        return {
            "inputs": text,
            "parameters": {
                "candidate_labels": candidate_labels,
            },
        }

    @staticmethod
    def validate_payload(payload: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate payload structure and content."""
        if "inputs" not in payload:
            return False, "Missing 'inputs' field"

        if not isinstance(payload["inputs"], str):
            return False, "'inputs' must be a string"

        if not payload["inputs"] or len(payload["inputs"].strip()) == 0:
            return False, "'inputs' cannot be empty"

        if "parameters" not in payload:
            return False, "Missing 'parameters' field"

        if "candidate_labels" not in payload["parameters"]:
            return False, "Missing 'candidate_labels' in parameters"

        if not isinstance(payload["parameters"]["candidate_labels"], list):
            return False, "'candidate_labels' must be a list"

        if len(payload["parameters"]["candidate_labels"]) == 0:
            return False, "'candidate_labels' list is empty"

        logger.info("Payload validation passed")
        return True, ""
