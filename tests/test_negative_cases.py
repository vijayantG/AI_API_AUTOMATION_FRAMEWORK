"""Negative test cases for error handling."""
import pytest
import sys
import os
import json

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.helpers import PayloadBuilder, ResponseValidator
from schemas.classification_schema import HFClassificationSchema


class TestNegativeScenarios:
    """Negative test cases for error handling."""

    @pytest.mark.unit
    def test_invalid_payload_missing_inputs(self):
        """Test payload validation with missing inputs field."""
        invalid_payload = {
            "parameters": {
                "candidate_labels": ["Clinical", "Finance"]
            }
        }

        is_valid, error = PayloadBuilder.validate_payload(invalid_payload)
        assert is_valid is False
        assert "inputs" in error.lower()

    @pytest.mark.unit
    def test_invalid_payload_missing_parameters(self):
        """Test payload validation with missing parameters."""
        invalid_payload = {
            "inputs": "Some text"
        }

        is_valid, error = PayloadBuilder.validate_payload(invalid_payload)
        assert is_valid is False
        assert "parameters" in error.lower()

    @pytest.mark.unit
    def test_invalid_payload_empty_candidate_labels(self):
        """Test payload validation with empty candidate labels."""
        invalid_payload = {
            "inputs": "Some text",
            "parameters": {
                "candidate_labels": []
            }
        }

        is_valid, error = PayloadBuilder.validate_payload(invalid_payload)
        assert is_valid is False
        assert "empty" in error.lower()

    @pytest.mark.unit
    def test_invalid_payload_non_string_inputs(self):
        """Test payload validation with non-string inputs."""
        invalid_payload = {
            "inputs": 12345,
            "parameters": {
                "candidate_labels": ["Clinical", "Finance"]
            }
        }

        is_valid, error = PayloadBuilder.validate_payload(invalid_payload)
        assert is_valid is False
        assert "string" in error.lower()

    @pytest.mark.unit
    def test_invalid_payload_non_list_labels(self):
        """Test payload validation with non-list candidate labels."""
        invalid_payload = {
            "inputs": "Some text",
            "parameters": {
                "candidate_labels": "Clinical,Finance"
            }
        }

        is_valid, error = PayloadBuilder.validate_payload(invalid_payload)
        assert is_valid is False
        assert "list" in error.lower()

    @pytest.mark.unit
    def test_response_schema_missing_sequence(self):
        """Test response schema validation with missing sequence."""
        invalid_response = {
            "labels": ["Clinical", "Finance"],
            "scores": [0.9, 0.1]
        }

        is_valid, error = HFClassificationSchema.validate_response(invalid_response)
        assert is_valid is False
        assert "sequence" in error.lower()

    @pytest.mark.unit
    def test_response_schema_missing_labels(self):
        """Test response schema validation with missing labels."""
        invalid_response = {
            "sequence": "Test text",
            "scores": [0.9, 0.1]
        }

        is_valid, error = HFClassificationSchema.validate_response(invalid_response)
        assert is_valid is False
        assert "labels" in error.lower()

    @pytest.mark.unit
    def test_response_schema_missing_scores(self):
        """Test response schema validation with missing scores."""
        invalid_response = {
            "sequence": "Test text",
            "labels": ["Clinical", "Finance"]
        }

        is_valid, error = HFClassificationSchema.validate_response(invalid_response)
        assert is_valid is False
        assert "scores" in error.lower()

    @pytest.mark.unit
    def test_response_schema_labels_scores_mismatch(self):
        """Test response validation with mismatched labels/scores."""
        invalid_response = {
            "sequence": "Test text",
            "labels": ["Clinical", "Finance"],
            "scores": [0.9, 0.1, 0.0]
        }

        is_valid, error = HFClassificationSchema.validate_response(invalid_response)
        assert is_valid is False
        assert "length" in error.lower()

    @pytest.mark.unit
    def test_invalid_confidence_scores_outside_range(self):
        """Test confidence score validation with out-of-range scores."""
        scores = [0.95, 1.5, 0.01]

        is_valid, error = ResponseValidator.validate_scores_are_valid_probabilities(scores)
        assert is_valid is False

    @pytest.mark.unit
    def test_invalid_confidence_scores_negative(self):
        """Test confidence score validation with negative scores."""
        scores = [0.95, -0.1, 0.15]

        is_valid, error = ResponseValidator.validate_scores_are_valid_probabilities(scores)
        assert is_valid is False
        assert "outside valid range" in error

    @pytest.mark.unit
    def test_empty_scores_list_validation(self):
        """Test confidence validation with empty scores list."""
        scores = []
        threshold = 0.80

        is_valid, error = ResponseValidator.validate_confidence_scores(scores, threshold)
        assert is_valid is False

    @pytest.mark.unit
    def test_invalid_labels_not_in_allowed_set(self):
        """Test label validation with invalid labels."""
        invalid_labels = ["Clinical", "NonExistent", "Financial"]
        allowed = ["Clinical", "Finance", "Legal"]

        is_valid, error = ResponseValidator.validate_labels_in_allowed_set(
            invalid_labels, allowed
        )
        assert is_valid is False
        assert "Invalid" in error

    @pytest.mark.unit
    def test_payload_loading_from_invalid_file(self):
        """Test loading invalid payload file."""
        invalid_payload_path = os.path.join(project_root, "payloads", "invalid_document.json")

        with open(invalid_payload_path) as f:
            invalid_payload = json.load(f)

        is_valid, error = PayloadBuilder.validate_payload(invalid_payload)
        assert is_valid is False

    @pytest.mark.unit
    def test_payload_loading_from_empty_file(self):
        """Test loading empty payload file."""
        empty_payload_path = os.path.join(project_root, "payloads", "empty_document.json")

        with open(empty_payload_path) as f:
            empty_payload = json.load(f)

        is_valid, error = PayloadBuilder.validate_payload(empty_payload)
        assert is_valid is False
