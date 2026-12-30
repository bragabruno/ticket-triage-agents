"""Caches LLM responses in Redis. If Redis is down, calls go straight to the model."""

import hashlib
import logging

import redis

from triage.llm.base import LLM, LLMRequest, LLMResponse

logger = logging.getLogger("triage.cache")


class CachedLLM:
    def __init__(self, inner: LLM, client: redis.Redis, ttl_seconds: int) -> None:
        self._inner = inner
        self._redis = client
        self._ttl = ttl_seconds
        self.model = inner.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        digest = hashlib.sha256(f"{self.model}\n{request.model_dump_json()}".encode()).hexdigest()
        key = f"llm:{digest}"
        try:
            if stored := self._redis.get(key):
                response = LLMResponse.model_validate_json(stored)
                # Tokens still count towards the budget, so a cached run takes the same path.
                return response.model_copy(update={"cached": True, "cost_usd": 0.0})
        except redis.RedisError as exc:
            logger.warning("LLM cache read failed: %s", exc)
        response = self._inner.complete(request)
        try:
            self._redis.set(key, response.model_dump_json(), ex=self._ttl)
        except redis.RedisError as exc:
            logger.warning("LLM cache write failed: %s", exc)
        return response
