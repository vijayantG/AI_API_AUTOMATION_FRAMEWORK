"""Schema validation tests."""
import pytest
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from schemas.classification_schema import HFClassificationSchema


class TestSchemaValidation:
    """Schema validation test suite."""

    @pytest.mark.unit
    def test_valid_request_schema(self):
        """Test valid request schema."""
        valid_request = {
            "inputs": "Clinical trial report",
            "parameters": {
                "candidate_labels": ["Clinical", "Finance", "Legal"]
            }
        }

        is_valid, error = HFClassificationSchema.validate_request(valid_request)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_valid_response_schema(self):
        """Test valid response schema."""
        valid_response = {
            "sequence": "Clinical trial report",
            "labels": ["Clinical", "Finance", "Legal"],
            "scores": [0.95, 0.04, 0.01]
        }

        is_valid, error = HFClassificationSchema.validate_response(valid_response)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_request_schema_with_empty_text(self):
        """Test request schema with empty text."""
        invalid_request = {
            "inputs": "",
            "parameters": {
                "candidate_labels": ["Clinical", "Finance"]
            }
        }

        is_valid, error = HFClassificationSchema.validate_request(invalid_request)
        assert is_valid is False

    @pytest.mark.unit
    def test_request_schema_with_single_label(self):
        """Test request schema with single candidate label."""
        valid_request = {
            "inputs": "Some text",
            "parameters": {
                "candidate_labels": ["Clinical"]
            }
        }

        is_valid, error = HFClassificationSchema.validate_request(valid_request)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_response_schema_with_zero_scores(self):
        """Test response schema with zero confidence scores."""
        valid_response = {
            "sequence": "Some text",
            "labels": ["Clinical", "Finance"],
            "scores": [0.0, 1.0]
        }

        is_valid, error = HFClassificationSchema.validate_response(valid_response)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_response_schema_with_single_label(self):
        """Test response schema with single label."""
        valid_response = {
            "sequence": "Some text",
            "labels": ["Clinical"],
            "scores": [1.0]
        }

        is_valid, error = HFClassificationSchema.validate_response(valid_response)
        assert is_valid is True, f"Validation failed: {error}"

    @pytest.mark.unit
    def test_request_schema_invalid_type_inputs(self):
        """Test request schema with invalid inputs type."""
        invalid_request = {
            "inputs": ["not", "a", "string"],
            "parameters": {
                "candidate_labels": ["Clinical"]
            }
        }

        is_valid, error = HFClassificationSchema.validate_request(invalid_request)
        assert is_valid is False

    @pytest.mark.unit
    def test_request_schema_invalid_type_labels(self):
        """Test request schema with invalid labels type."""
        invalid_request = {
            "inputs": "Some text",
            "parameters": {
                "candidate_labels": "not-a-list"
            }
        }

        is_valid, error = HFClassificationSchema.validate_request(invalid_request)
        assert is_valid is False

    @pytest.mark.unit
    def test_request_schema_missing_parameters_field(self):
        """Test request schema missing parameters."""
        invalid_request = {
            "inputs": "Some text"
        }

        is_valid, error = HFClassificationSchema.validate_request(invalid_request)
        assert is_valid is False

    @pytest.mark.unit
    def test_response_schema_invalid_score_values(self):
        """Test response schema with invalid score values."""
        invalid_response = {
            "sequence": "Some text",
            "labels": ["Clinical", "Finance"],
            "scores": [1.5, -0.5]
        }

        is_valid, error = HFClassificationSchema.validate_response(invalid_response)
        assert is_valid is False

    @pytest.mark.unit
    def test_response_schema_string_scores(self):
        """Test response schema with string scores."""
        invalid_response = {
            "sequence": "Some text",
            "labels": ["Clinical", "Finance"],
            "scores": ["0.9", "0.1"]
        }

        is_valid, error = HFClassificationSchema.validate_response(invalid_response)
        assert is_valid is False

    @pytest.mark.unit
    def test_schema_definitions_exist(self):
        """Test that schema definitions are properly defined."""
        assert HFClassificationSchema.REQUEST_SCHEMA is not None
        assert HFClassificationSchema.RESPONSE_SCHEMA is not None
        assert "properties" in HFClassificationSchema.REQUEST_SCHEMA
        assert "properties" in HFClassificationSchema.RESPONSE_SCHEMA
