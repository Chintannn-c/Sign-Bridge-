"""
SignBridge Centralized Groq LPU API Management System.
Uses shared cascade/health machinery from llm_provider with the Groq SDK.
"""

import os
import time
import logging
from typing import Dict, Any, List, Optional

from .llm_provider import (
    BaseKeyInfo,
    BaseKeyManager,
    BaseLLMManager,
    ErrorClassifier,
    ErrorType,
    KeyStatus,
    LLMResult,
    mask_key,
    order_candidate_models,
)

logger = logging.getLogger("SignBridge.GroqManager")

GroqKeyStatus = KeyStatus
GroqErrorType = ErrorType
GroqResult = LLMResult

PREFERRED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama-3.1-70b-versatile",
    "gemma2-9b-it",
    "mixtral-8x7b-32768",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]


class KeyInfo(BaseKeyInfo):
    """Runtime health and Groq client holder for an API key."""

    def _init_sdk_client(self):
        try:
            from groq import Groq
            self.client = Groq(api_key=self.api_key)
        except Exception as e:
            logger.warning(f"[Groq] Failed to initialize Groq SDK for {self.key_id}: {e}")
            self.status = GroqKeyStatus.INVALID


class KeyManager(BaseKeyManager):
    """Manages Groq API keys (GROQ_API_KEY_1, GROQ_API_KEY_2, GROQ_API_KEY)."""

    def __init__(self):
        super().__init__(
            key_cls=KeyInfo,
            env_prefix="GROQ",
            fallback_env="GROQ_API_KEY",
            provider_tag="Groq",
            logger=logger,
            rate_limit_base_sec=10.0,
        )


class ModelSelector:
    """Task-aware Groq model selector with auto-discovery."""

    @staticmethod
    def get_candidate_models(key_info: KeyInfo) -> List[str]:
        return order_candidate_models(
            key_info,
            PREFERRED_GROQ_MODELS,
            ModelSelector.discover_models_for_key,
        )

    @staticmethod
    def discover_models_for_key(key_info: KeyInfo):
        if not key_info.client:
            return
        discovered = []
        try:
            for m in key_info.client.models.list().data:
                mid = getattr(m, "id", "")
                if mid and not any(skip in mid.lower() for skip in ("whisper", "guard", "orpheus", "tts", "audio", "canopylabs")):
                    discovered.append(mid)
        except Exception as e:
            logger.debug(f"[Groq] Model discovery notice on {key_info.key_id}: {e}")
        key_info.discovered_models = discovered
        key_info.discovery_time = time.time()
        if discovered:
            logger.info(f"[Groq] Discovered {len(discovered)} supported models on {key_info.key_id}.")


class GroqManager(BaseLLMManager):
    """Centralized, resilient Groq LPU API Manager."""

    provider_tag = "Groq"
    provider_display = "Groq"
    max_backoff = 6.0
    _logger = logger

    def __init__(self):
        self.key_manager: KeyManager = KeyManager()
        self.max_retries: int = int(os.environ.get("GROQ_MAX_RETRIES", "3"))
        self.max_model_fallbacks: int = int(os.environ.get("GROQ_MAX_MODEL_FALLBACKS", "4"))
        self.timeout_sec: float = float(os.environ.get("GROQ_TIMEOUT", "20.0"))

    def generate(
        self,
        prompt: str,
        system_instruction: str = "You are SignBridge AI assistant.",
        temperature: float = 0.3,
        max_tokens: int = 300,
        timeout: Optional[float] = None,
    ) -> GroqResult:
        models = self._select_models_or_raise(ModelSelector.get_candidate_models)
        return self._run_cascade(
            models,
            lambda key_info, model_name, call_timeout: {
                "key_info": key_info,
                "model_name": model_name,
                "prompt": prompt,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": call_timeout,
            },
            timeout=timeout,
        )

    def _call_sdk(
        self,
        key_info: KeyInfo,
        model_name: str,
        prompt: str,
        system_instruction: str,
        temperature: float,
        max_tokens: int,
        timeout: Optional[float] = None,
    ) -> str:
        """Low-level Groq completions caller."""
        client = key_info.client
        if not client:
            raise RuntimeError(f"Groq client not initialized for {key_info.key_id}")

        call_timeout = timeout if timeout is not None else self.timeout_sec
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ]
        extra_kwargs = {"reasoning_format": "hidden"} if any(r in model_name.lower() for r in ("deepseek", "r1", "qwen")) else {}

        try:
            response = client.chat.completions.create(
                model=model_name, messages=messages, temperature=temperature,
                max_tokens=max_tokens, timeout=call_timeout, **extra_kwargs,
            )
        except Exception as e:
            if extra_kwargs and "reasoning_format" in str(e).lower():
                response = client.chat.completions.create(
                    model=model_name, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, timeout=call_timeout,
                )
            else:
                raise

        if response.choices:
            content = getattr(response.choices[0].message, "content", None)
            if content:
                return str(content)
        raise RuntimeError(f"Empty response choice from Groq ({model_name})")

    def get_health_status(self) -> Dict[str, Any]:
        return {
            "service": "Groq LPU Manager",
            "is_available": self.is_available(),
            "total_keys": len(self.key_manager.keys),
            "keys": [k.to_health_dict() for k in self.key_manager.keys],
            "max_retries": self.max_retries,
            "max_model_fallbacks": self.max_model_fallbacks,
            "priority_models": PREFERRED_GROQ_MODELS[:5],
        }


groq_manager = GroqManager()
