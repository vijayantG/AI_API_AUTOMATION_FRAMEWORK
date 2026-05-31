# AI API Automation Framework - LLM Testing Edition

Enterprise-grade automation framework for testing AI/LLM inference APIs with comprehensive validation, schema enforcement, and real-world inference testing using Hugging Face models.

## Overview

This framework automates testing of LLM document classification APIs using the **Hugging Face BART zero-shot classification model**. It provides:

- **Real API Integration**: Uses free Hugging Face inference API endpoints
- **Schema Validation**: Comprehensive JSON schema validation for requests/responses
- **Business Rule Validation**: Confidence scores, response time, label validation
- **Enterprise Logging**: Rotating logs with detailed error tracking
- **Scalable Architecture**: Reusable components for multiple API testing scenarios
- **Test Automation**: Positive, negative, and schema validation test suites

## Supported LLM APIs

### Hugging Face BART Zero-Shot Classification
- **Endpoint**: `https://api-inference.huggingface.co/models/facebook/bart-large-mnli`
- **Model**: Facebook BART Large MNLI (Multi-Class Natural Language Inference)
- **Free Tier**: No API key required for testing
- **Use Case**: Document classification with custom labels

## Project Structure

```
AI_API_AUTOMATION_FRAMEWORK/
├── app.py                              # FastAPI application
├── requirements.txt                    # Clean dependencies
├── pytest.ini                          # Pytest configuration
├── README.md                           # This file
│
├── tests/
│   ├── __init__.py
│   ├── test_document_classification.py # Positive & integration tests
│   ├── test_negative_cases.py          # Error handling tests
│   └── test_schema_validation.py       # Schema validation tests
│
├── schemas/
│   ├── __init__.py
│   └── classification_schema.py        # HF API schema definitions
│
├── utils/
│   ├── __init__.py
│   ├── api_client.py                   # LLM API client
│   ├── config.py                       # Configuration management
│   ├── logger.py                       # Logging setup
│   └── helpers.py                      # Validation helpers
│
├── payloads/
│   ├── __init__.py
│   ├── clinical_document.json          # Valid clinical document
│   ├── invalid_document.json           # Invalid payload
│   └── empty_document.json             # Empty payload
│
├── reports/                            # Test reports (auto-generated)
│   └── __init__.py
│
├── logs/                               # Application logs (auto-generated)
│   └── framework.log
│
└── testdata/
    └── test_data.json                  # Test data samples
```

## Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

```bash
# Clone or navigate to project
cd AI_API_AUTOMATION_FRAMEWORK

# Install dependencies
pip install -r requirements.txt

# Create .env file (optional)
cat > .env << EOF
HF_API_KEY=                          # Leave empty for free tier
CONFIDENCE_THRESHOLD=0.80            # Minimum confidence score
RESPONSE_TIME_THRESHOLD_MS=5000      # Max response time (ms)
LOG_LEVEL=INFO
DEBUG=False
EOF
```

## API Payload Format

### Request Structure
```json
{
  "inputs": "Patient clinical trial report with adverse effects observed.",
  "parameters": {
    "candidate_labels": ["Clinical", "Finance", "Legal"]
  }
}
```

### Response Structure
```json
{
  "sequence": "Patient clinical trial report...",
  "labels": ["Clinical", "Finance", "Legal"],
  "scores": [0.97, 0.02, 0.01]
}
```

## Usage

### Running Tests

```bash
# Run all tests
pytest

# Run only unit tests
pytest -m unit

# Run with HTML report
pytest --html=reports/report.html

# Run specific test file
pytest tests/test_document_classification.py -v

# Run negative test cases
pytest tests/test_negative_cases.py -v

# Run schema validation tests
pytest tests/test_schema_validation.py -v
```

### Using the API Client

```python
from utils.api_client import LLMAPIClient
from utils.config import load_config
from utils.helpers import PayloadBuilder, ResponseValidator

# Load configuration
config = load_config()

# Create client
client = LLMAPIClient(
    api_url=config.hf_api_url,
    api_key=config.hf_api_key,
    timeout=config.timeout
)

# Build payload
payload = PayloadBuilder.build_classification_payload(
    text="Patient clinical notes...",
    candidate_labels=["Clinical", "Finance", "Legal"]
)

# Send request
response = client.post_classification(payload)

# Check response
if response.success:
    print(f"Classification: {response.data['labels'][0]}")
    print(f"Confidence: {response.data['scores'][0]:.2%}")
    print(f"Response time: {response.elapsed_ms:.2f}ms")
else:
    print(f"Error: {response.error}")
```

### Building Custom Payloads

```python
from utils.helpers import PayloadBuilder

# Create payload for custom documents
payload = PayloadBuilder.build_classification_payload(
    text="Your document text here",
    candidate_labels=["Label1", "Label2", "Label3"]
)

# Validate before sending
is_valid, error = PayloadBuilder.validate_payload(payload)
```

### Validating Responses

```python
from utils.helpers import ResponseValidator
from schemas.classification_schema import HFClassificationSchema

# Validate response schema
is_valid, error = HFClassificationSchema.validate_response(response_data)

# Validate business rules
ResponseValidator.validate_confidence_scores(scores, threshold=0.80)
ResponseValidator.validate_labels_in_allowed_set(labels, allowed_list)
ResponseValidator.validate_response_time(elapsed_ms, threshold_ms)
ResponseValidator.validate_scores_are_valid_probabilities(scores)
```

## Test Coverage

### Positive Tests (test_document_classification.py)
- ✓ Valid payload creation and validation
- ✓ Response schema validation
- ✓ Confidence score threshold validation (>0.80)
- ✓ Response time validation
- ✓ Valid probability score ranges (0.0-1.0)
- ✓ Complete classification flow

### Negative Tests (test_negative_cases.py)
- ✓ Missing input fields
- ✓ Invalid data types
- ✓ Empty/null values
- ✓ Out-of-range scores
- ✓ Mismatched labels/scores
- ✓ Invalid labels not in allowed set

### Schema Tests (test_schema_validation.py)
- ✓ Request schema validation
- ✓ Response schema validation
- ✓ Field type validation
- ✓ Required field validation
- ✓ Array length validation

## Configuration

Create `.env` file in project root:

```env
# Hugging Face API
HF_API_KEY=                    # Optional for free tier

# Validation thresholds
CONFIDENCE_THRESHOLD=0.80      # Minimum confidence (0.0-1.0)
RESPONSE_TIME_THRESHOLD_MS=5000  # Max response time

# Framework settings
TIMEOUT=30                      # Request timeout (seconds)
LOG_LEVEL=INFO                  # INFO, DEBUG, WARNING, ERROR
DEBUG=False                     # Enable debug mode
```

## Validation Rules

### Confidence Score Threshold
- Default: 0.80 (80%)
- Ensures only high-confidence classifications are accepted
- Range: 0.0 - 1.0

### Response Time Threshold
- Default: 5000ms (5 seconds)
- Ensures API performance meets SLAs
- Configurable per environment

### Allowed Labels
- Clinical, Finance, Legal, Technical, Marketing
- Prevents invalid classifications
- Extensible for custom domains

## Architecture

### API Client (utils/api_client.py)
- Handles all HTTP communication
- Measures response timing
- Implements error handling
- Supports custom headers

### Configuration (utils/config.py)
- Environment variable management
- Centralized settings
- Validation thresholds
- API endpoints

### Helpers (utils/helpers.py)
- Response validation
- Payload building
- Business rule enforcement
- Schema compliance checking

### Logging (utils/logger.py)
- Rotating file handlers
- Console output
- Structured logging
- Daily log rotation (10MB max, 5 backups)

## Logging

Logs are automatically generated in the `logs/` directory:

```bash
# View latest logs
tail -f logs/framework.log

# View specific date
cat logs/automation_20240527.log
```

## Best Practices

1. **Always Validate Payloads**: Use `PayloadBuilder.validate_payload()` before sending
2. **Check Response Schema**: Validate responses against schema
3. **Handle Errors Gracefully**: Check `response.success` before accessing data
4. **Log Important Events**: Use logger for tracking API calls
5. **Set Appropriate Timeouts**: Consider network conditions
6. **Monitor Response Times**: Track performance over time
7. **Test Edge Cases**: Use negative test suite for robustness

## Extending the Framework

### Adding New Document Types

```python
# Add to payloads/
{
  "inputs": "Your document",
  "parameters": {
    "candidate_labels": ["Label1", "Label2", "Label3"]
  }
}

# Test it
pytest tests/ -v
```

### Adding New Validation Rules

```python
# utils/helpers.py
@staticmethod
def validate_custom_rule(data):
    # Your validation logic
    return is_valid, error_message
```

### Testing Different Models

The framework can be extended to test other HF models by updating `config.hf_api_url`.

## Troubleshooting

### Import Errors
```bash
# Ensure project root is in PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
pytest tests/
```

### Missing Dependencies
```bash
pip install -r requirements.txt
```

### API Rate Limiting
- Hugging Face free tier has rate limits
- Add delays between requests for high volume testing
- Consider upgrading for production use

### Configuration Not Loading
- Verify `.env` file exists in project root
- Check variable names match exactly
- Use defaults if .env is missing

## Performance Metrics

Typical response times with Hugging Face free API:
- First request: 2-5 seconds (model loading)
- Subsequent requests: 1-3 seconds
- Cold start (after idle): 2-5 seconds

## Support

For issues:
1. Check logs in `logs/` directory
2. Run with `DEBUG=True` for detailed output
3. Review test cases for usage examples
4. Verify HF API availability

## License

Proprietary - Enterprise LLM API Testing Framework

## Changelog

### v1.0.0
- Initial release
- HF BART integration
- Comprehensive test suite
- Schema validation
- Response validation
