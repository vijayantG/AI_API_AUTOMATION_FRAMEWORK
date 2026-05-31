"""Positive test cases for document classification using HF API."""
import pytest
import sys
import os
import json
import time
from unittest.mock import Mock, patch

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.api_client import LLMAPIClient, APIResponse
from utils.config import load_config
from utils.helpers import PayloadBuilder, ResponseValidator
from schemas.classification_schema import HFClassificationSchema


@pytest.fixture
def config():
    """Load configuration."""
    return load_config()


@pytest.fixture
def api_client(config):
    """Create API client."""
    return LLMAPIClient(
        api_url=config.hf_api_url,
        api_key=config.hf_api_key,
        timeout=config.timeout,
    )


@pytest.fixture
def clinical_payload():
    """Load clinical document payload."""
    payload_path = os.path.join(project_root, "payloads", "clinical_document.json")
    with open(payload_path) as f:
        return json.load(f)


class TestPositiveDocumentClassification:
    """Positive test cases for document classification."""

    @pytest.mark.unit
    def test_payload_builder_valid_payload(self):
        """Test payload builder creates valid payload."""
        payload = PayloadBuilder.build_classification_payload(
            text="Clinical trial data",
            candidate_labels=["Clinical", "Finance", "Legal"],
        )

        is_valid, error = HFClassificationSchema.validate_request(payload)
        assert is_valid is True, f"Payload validation failed: {error}"
        assert payload["inputs"] == "Clinical trial data"
        assert len(payload["parameters"]["candidate_labels"]) == 3

    @pytest.mark.unit
    def test_payload_builder_validation(self, clinical_payload):
        """Test payload builder validation."""
        is_valid, error = PayloadBuilder.validate_payload(clinical_payload)
        assert is_valid is True, f"Payload validation failed: {error}"

    @pytest.mark.unit
    def test_api_response_success_creation(self):
        """Test APIResponse creation for successful response."""
        response_data = {
            "sequence": "Test text",
            "labels": ["Clinical", "Finance", "Legal"],
            "scores": [0.95, 0.04, 0.01],
        }
        response = APIResponse(
            status_code=200,
            data=response_data,
            elapsed_ms=450.5,
        )

        assert response.success is True
        assert response.status_code == 200
        assert response.elapsed_ms == 450.5

    @pytest.mark.unit
    def test_response_schema_validation_valid(self):
        """Test response schema validation with valid response."""
        valid_response = {
            "sequence": "Patient clinical trial report",
            "labels": ["Clinical", "Legal", "Finance"],
            "scores": [0.97, 0.02, 0.01],
        }

        is_valid, error = HFClassificationSchema.validate_response(valid_response)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_confidence_score_validation_passes_threshold(self):
        """Test confidence score validation when above threshold."""
        scores = [0.95, 0.04, 0.01]
        threshold = 0.80

        is_valid, error = ResponseValidator.validate_confidence_scores(scores, threshold)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_confidence_score_validation_fails_threshold(self):
        """Test confidence score validation when below threshold."""
        scores = [0.60, 0.35, 0.05]
        threshold = 0.80

        is_valid, error = ResponseValidator.validate_confidence_scores(scores, threshold)
        assert is_valid is False
        assert "below threshold" in error

    @pytest.mark.unit
    def test_labels_in_allowed_set_valid(self, config):
        """Test label validation with allowed labels."""
        labels = ["Clinical", "Finance", "Legal"]

        is_valid, error = ResponseValidator.validate_labels_in_allowed_set(
            labels, config.allowed_labels
        )
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_labels_in_allowed_set_invalid(self, config):
        """Test label validation with invalid labels."""
        labels = ["Clinical", "InvalidLabel", "Finance"]

        is_valid, error = ResponseValidator.validate_labels_in_allowed_set(
            labels, config.allowed_labels
        )
        assert is_valid is False
        assert "Invalid labels" in error

    @pytest.mark.unit
    def test_response_time_validation_passes_threshold(self, config):
        """Test response time validation when within threshold."""
        elapsed_ms = 1500
        threshold_ms = config.response_time_threshold_ms

        is_valid, error = ResponseValidator.validate_response_time(elapsed_ms, threshold_ms)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_response_time_validation_exceeds_threshold(self, config):
        """Test response time validation when exceeding threshold."""
        elapsed_ms = 6000
        threshold_ms = config.response_time_threshold_ms

        is_valid, error = ResponseValidator.validate_response_time(elapsed_ms, threshold_ms)
        assert is_valid is False
        assert "exceeds threshold" in error

    @pytest.mark.unit
    def test_probability_scores_validation_valid(self):
        """Test probability score validation with valid scores."""
        scores = [0.95, 0.04, 0.01]

        is_valid, error = ResponseValidator.validate_scores_are_valid_probabilities(scores)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_probability_scores_validation_invalid_range(self):
        """Test probability score validation with out-of-range scores."""
        scores = [0.95, 1.5, 0.01]

        is_valid, error = ResponseValidator.validate_scores_are_valid_probabilities(scores)
        assert is_valid is False
        assert "outside valid range" in error

    @pytest.mark.unit
    def test_api_client_headers_generation(self, api_client):
        """Test API client header generation."""
        headers = api_client._get_headers()

        assert "Content-Type" in headers
        assert headers["Content-Type"] == "application/json"
        assert "User-Agent" in headers
        assert "LLMTestingFramework" in headers["User-Agent"]

    @pytest.mark.unit
    def test_api_response_failure_creation(self):
        """Test APIResponse creation for failed response."""
        response = APIResponse(
            status_code=400,
            error="Bad Request",
            elapsed_ms=100.0,
        )

        assert response.success is False
        assert response.status_code == 400
        assert response.error == "Bad Request"

    @pytest.mark.unit
    def test_complete_classification_flow_simulation(self, clinical_payload, config):
        """Test complete classification flow (mock)."""
        # Build payload
        payload = clinical_payload
        is_valid, error = PayloadBuilder.validate_payload(payload)
        assert is_valid is True

        # Validate request schema
        is_valid, error = HFClassificationSchema.validate_request(payload)
        assert is_valid is True

        # Simulate successful response
        mock_response_data = {
            "sequence": payload["inputs"],
            "labels": ["Clinical", "Finance", "Legal"],
            "scores": [0.92, 0.05, 0.03],
        }

        # Validate response schema
        is_valid, error = HFClassificationSchema.validate_response(mock_response_data)
        assert is_valid is True

        # Validate business rules
        is_valid, error = ResponseValidator.validate_confidence_scores(
            mock_response_data["scores"], config.confidence_threshold
        )
        assert is_valid is True

        is_valid, error = ResponseValidator.validate_labels_in_allowed_set(
            mock_response_data["labels"], config.allowed_labels
        )
        assert is_valid is True

        is_valid, error = ResponseValidator.validate_response_time(450, config.response_time_threshold_ms)
        assert is_valid is True
