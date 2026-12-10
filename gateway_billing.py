from pydantic import BaseModel, Field

# Тарифы за 1 000 токенов (в условных кредитах / USD)
MODEL_RATES: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "claude-3-5-sonnet": {"input": 0.003, "output": 0.015},
    "gemini-2.5-pro": {"input": 0.0025, "output": 0.010},
    "deepseek-r1": {"input": 0.001, "output": 0.004},
}


class LLMCompletionRequest(BaseModel):
    request_id: str = Field(..., min_length=3)
    user_id: str = Field(..., min_length=2)
    model: str
    prompt_tokens: int = Field(..., gt=0, le=128_000)
    completion_tokens: int = Field(..., ge=0, le=32_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class LLMCompletionResponse(BaseModel):
    status_code: int
    request_id: str
    model: str
    charged_amount: float
    remaining_balance: float
    message: str


class LLMGatewayService:
    """
    Имитация единого API-шлюза к LLM-моделям с биллингом токенов,
    идемпотентностью запросов и возвратом средств при сбое модели.
    """

    def __init__(self, initial_balances: dict[str, float]):
        self.balances: dict[str, float] = {
            uid: round(bal, 6) for uid, bal in initial_balances.items()
        }
        self.processed_requests: dict[str, LLMCompletionResponse] = {}

    def calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        if model not in MODEL_RATES:
            raise ValueError(f"400 Bad Request: Неподдерживаемая модель '{model}'")

        rates = MODEL_RATES[model]
        cost = (prompt_tokens / 1000.0) * rates["input"] + (
            completion_tokens / 1000.0
        ) * rates["output"]
        return round(cost, 6)

    def process_completion(
        self, req: LLMCompletionRequest, simulate_provider_timeout: bool = False
    ) -> LLMCompletionResponse:
        # 1. Защита от повторного списания (идемпотентность по request_id)
        if req.request_id in self.processed_requests:
            return self.processed_requests[req.request_id]

        # 2. Проверка пользователя
        if req.user_id not in self.balances:
            raise PermissionError(f"401 Unauthorized: Пользователь '{req.user_id}' не найден")

        # 3. Расчет стоимости запроса
        cost = self.calculate_cost(req.model, req.prompt_tokens, req.completion_tokens)
        current_balance = self.balances[req.user_id]

        # 4. Проверка достаточности баланса
        if current_balance < cost:
            raise RuntimeError(
                f"402 Payment Required: Недостаточно средств (нужно {cost}, доступно {current_balance})"
            )

        # 5. Списание средств перед вызовом провайдера
        self.balances[req.user_id] = round(current_balance - cost, 6)

        # 6. Если внешний LLM-провайдер упал по таймауту (504), делаем полный возврат (refund)
        if simulate_provider_timeout:
            self.balances[req.user_id] = round(self.balances[req.user_id] + cost, 6)
            raise TimeoutError(
                f"504 Gateway Timeout: Таймаут модели '{req.model}'. Средства ({cost}) возвращены на баланс."
            )

        response = LLMCompletionResponse(
            status_code=200,
            request_id=req.request_id,
            model=req.model,
            charged_amount=cost,
            remaining_balance=self.balances[req.user_id],
            message="OK",
        )
        self.processed_requests[req.request_id] = response
        return response

