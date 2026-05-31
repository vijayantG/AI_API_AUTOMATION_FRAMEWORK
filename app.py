"""Main FastAPI application for LLM API testing framework."""
import sys
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.logger import get_logger
from utils.config import load_config
from utils.api_client import LLMAPIClient
from utils.helpers import PayloadBuilder, ResponseValidator
from schemas.classification_schema import HFClassificationSchema

logger = get_logger(__name__)
config = load_config()

app = FastAPI(
    title="LLM API Testing Framework",
    description="Enterprise-grade AI/LLM inference API automation testing",
    version="1.0.0",
)


class ClassificationRequest(BaseModel):
    """Request model for document classification."""
    text: str
    candidate_labels: List[str]


class ClassificationResponse(BaseModel):
    """Response model for classification."""
    sequence: str
    labels: List[str]
    scores: List[float]
    elapsed_ms: float


@app.on_event("startup")
async def startup_event():
    """Application startup event."""
    logger.info(f"LLM Testing Framework started with config: {config.to_dict()}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "1.0.0"}


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "LLM API Testing Framework is running"}


@app.get("/config")
async def get_config():
    """Get current framework configuration."""
    return config.to_dict()


@app.post("/classify", response_model=ClassificationResponse)
async def classify_document(request: ClassificationRequest):
    """
    Classify a document using HF BART zero-shot classification.

    Args:
        request: ClassificationRequest with text and labels

    Returns:
        ClassificationResponse with classification results
    """
    try:
        # Build payload
        payload = PayloadBuilder.build_classification_payload(
            text=request.text,
            candidate_labels=request.candidate_labels,
        )

        # Validate payload
        is_valid, error = PayloadBuilder.validate_payload(payload)
        if not is_valid:
            logger.error(f"Invalid payload: {error}")
            raise HTTPException(status_code=400, detail=f"Invalid payload: {error}")

        # Validate schema
        is_valid, error = HFClassificationSchema.validate_request(payload)
        if not is_valid:
            logger.error(f"Schema validation failed: {error}")
            raise HTTPException(status_code=400, detail=f"Schema error: {error}")

        # Create client and make request
        client = LLMAPIClient(
            api_url=config.hf_api_url,
            api_key=config.hf_api_key,
            timeout=config.timeout,
        )

        response = client.post_classification(payload)

        if not response.success:
            logger.error(f"API request failed: {response.error}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"API error: {response.error}",
            )

        # Validate response schema
        is_valid, error = HFClassificationSchema.validate_response(response.data)
        if not is_valid:
            logger.error(f"Response schema validation failed: {error}")
            raise HTTPException(status_code=502, detail=f"Invalid API response: {error}")

        # Validate business rules
        is_valid, error = ResponseValidator.validate_confidence_scores(
            response.data["scores"], config.confidence_threshold
        )
        if not is_valid:
            logger.warning(f"Confidence threshold not met: {error}")

        is_valid, error = ResponseValidator.validate_labels_in_allowed_set(
            response.data["labels"], config.allowed_labels
        )
        if not is_valid:
            logger.warning(f"Labels validation warning: {error}")

        is_valid, error = ResponseValidator.validate_response_time(
            response.elapsed_ms, config.response_time_threshold_ms
        )
        if not is_valid:
            logger.warning(f"Response time warning: {error}")

        client.close()

        return ClassificationResponse(
            sequence=response.data["sequence"],
            labels=response.data["labels"],
            scores=response.data["scores"],
            elapsed_ms=response.elapsed_ms,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level=config.log_level.lower(),
    )
