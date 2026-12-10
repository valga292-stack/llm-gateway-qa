import pytest
from pydantic import ValidationError
from gateway_billing import LLMCompletionRequest, LLMGatewayService


@pytest.fixture
def gateway() -> LLMGatewayService:
    return LLMGatewayService(initial_balances={"user_alex": 1.00, "user_low": 0.001})


@pytest.mark.parametrize(
    "model, prompt_tokens, completion_tokens, expected_cost",
    [
        ("gpt-4o", 1000, 1000, 0.02),
        ("claude-3-5-sonnet", 2000, 500, 0.0135),
        ("gemini-2.5-pro", 4000, 1000, 0.02),
        ("deepseek-r1", 1000, 2000, 0.009),
    ],
)
def test_successful_billing_across_models(
    gateway, model, prompt_tokens, completion_tokens, expected_cost
):
    req = LLMCompletionRequest(
        request_id=f"req_{model}",
        user_id="user_alex",
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    resp = gateway.process_completion(req)

    assert resp.status_code == 200
    assert resp.charged_amount == expected_cost
    assert resp.remaining_balance == round(1.00 - expected_cost, 6)


def test_idempotency_prevents_double_charge(gateway):
    req = LLMCompletionRequest(
        request_id="req_duplicate_001",
        user_id="user_alex",
        model="gpt-4o",
        prompt_tokens=1000,
        completion_tokens=1000,
    )
    first_resp = gateway.process_completion(req)
    second_resp = gateway.process_completion(req)

    assert first_resp == second_resp
    assert gateway.balances["user_alex"] == 0.98


def test_insufficient_balance_returns_402(gateway):
    req = LLMCompletionRequest(
        request_id="req_broke_001",
        user_id="user_low",
        model="gpt-4o",
        prompt_tokens=1000,
        completion_tokens=1000,
    )
    with pytest.raises(RuntimeError, match="402 Payment Required"):
        gateway.process_completion(req)

    assert gateway.balances["user_low"] == 0.001


def test_provider_timeout_refunds_balance(gateway):
    req = LLMCompletionRequest(
        request_id="req_timeout_001",
        user_id="user_alex",
        model="claude-3-5-sonnet",
        prompt_tokens=2000,
        completion_tokens=1000,
    )
    with pytest.raises(TimeoutError, match="504 Gateway Timeout"):
        gateway.process_completion(req, simulate_provider_timeout=True)

    assert gateway.balances["user_alex"] == 1.00


def test_unauthorized_user_returns_401(gateway):
    req = LLMCompletionRequest(
        request_id="req_unauth_001",
        user_id="ghost_user",
        model="deepseek-r1",
        prompt_tokens=500,
        completion_tokens=500,
    )
    with pytest.raises(PermissionError, match="401 Unauthorized"):
        gateway.process_completion(req)


def test_unsupported_model_returns_400(gateway):
    req = LLMCompletionRequest(
        request_id="req_bad_model",
        user_id="user_alex",
        model="unknown-llm-v9",
        prompt_tokens=100,
        completion_tokens=100,
    )
    with pytest.raises(ValueError, match="400 Bad Request"):
        gateway.process_completion(req)


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"prompt_tokens": 0, "completion_tokens": 100},
        {"prompt_tokens": 100, "completion_tokens": -5},
        {"prompt_tokens": 100, "completion_tokens": 100, "temperature": 2.5},
    ],
)
def test_pydantic_contract_validation(invalid_kwargs):
    base = {
        "request_id": "req_val_001",
        "user_id": "user_alex",
        "model": "gpt-4o",
    }
    base.update(invalid_kwargs)
    with pytest.raises(ValidationError):
        LLMCompletionRequest(**base)
