# LLM API Gateway & Token Billing QA Suite

![LLM Gateway & Billing QA Tests](https://github.com/valga292-stack/llm-gateway-qa/actions/workflows/run-tests.yml/badge.svg)

Automated QA framework written in Python, Pytest, and Pydantic for testing a unified LLM API gateway (GPT-4o, Claude 3.5 Sonnet, Gemini 2.5 Pro, DeepSeek-R1), token-based billing, idempotency, and error handling.

## Key Features & Test Coverage
- **Token Cost Calculation & Multi-Model Billing (gateway_billing.py):**
  - Accurate input/output token cost computation across different LLM providers.
  - Balance sufficiency checks (402 Payment Required) and authentication validation (401 Unauthorized).
- Idempotency & Fault Tolerance:
  - Duplicate request_id protection to prevent double charging.
  - Automatic balance refund on upstream provider timeout (504 Gateway Timeout).
- Strict Contract Validation (Pydantic):
  - Boundary checks for token limits (prompt_tokens, completion_tokens), temperature ranges, and unsupported models (400 Bad Request).
- **CI/CD Pipeline (.github/workflows/run-tests.yml):**
  - Automated test execution on every push via GitHub Actions with self-contained HTML report artifacts.

## Project Structure
llm-gateway-qa/
├── .github/workflows/
│   └── run-tests.yml       # GitHub Actions CI/CD workflow
├── gateway_billing.py      # LLM gateway billing & refund logic
├── test_llm_gateway.py     # Parametrized Pytest test suite
├── requirements.txt        # Project dependencies
└── README.md               # Documentation
## Quick Start
python -m pip install -r requirements.txt
python -m pytest -v
