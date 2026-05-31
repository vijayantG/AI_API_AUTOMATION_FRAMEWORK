"""Schema validation for HF zero-shot classification API."""
from jsonschema import Draft7Validator, ValidationError
from typing import Dict, Any, Tuple
from utils.logger import get_logger

logger = get_logger(__name__)


class HFClassificationSchema:
    """Schema definitions for HF BART zero-shot classification API."""

    REQUEST_SCHEMA = {
        "type": "object",
        "properties": {
            "inputs": {
                "type": "string",
                "minLength": 1,
                "description": "Text to classify",
            },
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Possible classification labels",
                    }
                },
                "required": ["candidate_labels"],
            },
        },
        "required": ["inputs", "parameters"],
    }

    RESPONSE_SCHEMA = {
        "type": "object",
        "properties": {
            "sequence": {
                "type": "string",
                "description": "Original text that was classified",
            },
            "labels": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "description": "Ranked classification labels",
            },
            "scores": {
                "type": "array",
                "items": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "minItems": 1,
                "description": "Confidence scores for each label",
            },
        },
        "required": ["sequence", "labels", "scores"],
    }

    @staticmethod
    def validate_request(data: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate request against schema.

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            Draft7Validator(HFClassificationSchema.REQUEST_SCHEMA).validate(data)
            logger.info("Request schema validation successful")
            return True, ""
        except ValidationError as e:
            error_msg = f"Request validation failed: {e.message}"
            logger.error(error_msg)
            return False, error_msg

    @staticmethod
    def validate_response(data: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate response against schema.

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            Draft7Validator(HFClassificationSchema.RESPONSE_SCHEMA).validate(data)

            # Additional validation: labels and scores must have matching lengths
            if len(data.get("labels", [])) != len(data.get("scores", [])):
                error_msg = f"Labels and scores length mismatch: {len(data.get('labels', []))} labels vs {len(data.get('scores', []))} scores"
                logger.error(error_msg)
                return False, error_msg

            logger.info("Response schema validation successful")
            return True, ""
        except ValidationError as e:
            error_msg = f"Response validation failed: {e.message}"
            logger.error(error_msg)
            return False, error_msg
