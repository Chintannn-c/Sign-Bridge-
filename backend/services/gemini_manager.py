"""
SignBridge Centralized Google Generative AI / Gemini API Management System.
Uses shared cascade/health machinery from llm_provider with the modern google-genai SDK.
"""

import os
import time
import logging
from typing import Any, Dict, List, Optional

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

logger = logging.getLogger("SignBridge.GeminiManager")

GeminiKeyStatus = KeyStatus
GeminiErrorType = ErrorType
GeminiResult = LLMResult

TASK_PRIORITY_MODELS: Dict[str, List[str]] = {
    "text": [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-pro-exp-02-05",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-1.5-pro",
        "gemini-pro",
    ],
    "vision": [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
        "gemini-1.5-pro",
    ],
    "structured": [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
    ],
}


class KeyInfo(BaseKeyInfo):
    """Runtime health and google-genai client holder for a Gemini API key."""

    def _init_sdk_client(self):
        self.sdk_mode: Optional[str] = None
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
            self.sdk_mode = "genai"
        except Exception as e:
            logger.warning(f"[Gemini] Failed to load google-genai SDK for {self.key_id}: {e}")
            self.status = GeminiKeyStatus.INVALID

    def to_health_dict(self) -> Dict[str, Any]:
        info = super().to_health_dict()
        info["sdk_mode"] = self.sdk_mode or "none"
        return info


class KeyManager(BaseKeyManager):
    """Manages Gemini API keys (GEMINI_API_KEY_1, GEMINI_API_KEY_2, GOOGLE_API_KEY)."""

    def __init__(self):
        super().__init__(
            key_cls=KeyInfo,
            env_prefix="GEMINI",
            fallback_env="GOOGLE_API_KEY",
            provider_tag="Gemini",
            logger=logger,
            rate_limit_base_sec=15.0,
        )


class ModelSelector:
    """Task-aware Gemini model selector with auto-discovery."""

    @staticmethod
    def get_candidate_models(key_info: KeyInfo, task_type: str = "text") -> List[str]:
        preferred = TASK_PRIORITY_MODELS.get(task_type, TASK_PRIORITY_MODELS["text"])
        return order_candidate_models(
            key_info,
            preferred,
            ModelSelector.discover_models_for_key,
            extra_filter=lambda m: any(p in m for p in ("gemini-2", "gemini-1.5", "gemini")),
        )

    @staticmethod
    def discover_models_for_key(key_info: KeyInfo):
        if not key_info.client or not hasattr(key_info.client, "models"):
            return
        discovered = []
        try:
            for m in key_info.client.models.list():
                mid = (getattr(m, "name", "") or getattr(m, "id", "")).replace("models/", "").strip()
                if mid and "gemini" in mid and "embedding" not in mid and "aqa" not in mid:
                    discovered.append(mid)
        except Exception as e:
            logger.debug(f"[Gemini] Model discovery notice on {key_info.key_id}: {e}")
        key_info.discovered_models = discovered
        key_info.discovery_time = time.time()
        if discovered:
            logger.info(f"[Gemini] Discovered {len(discovered)} supported models on {key_info.key_id}.")


class GeminiManager(BaseLLMManager):
    """Centralized, resilient Gemini API Manager."""

    provider_tag = "Gemini"
    provider_display = "Google Gemini"
    max_backoff = 8.0
    _logger = logger

    def __init__(self):
        self.key_manager: KeyManager = KeyManager()
        self.max_retries: int = int(os.environ.get("GEMINI_MAX_RETRIES", "3"))
        self.max_model_fallbacks: int = int(os.environ.get("GEMINI_MAX_MODEL_FALLBACKS", "4"))
        self.timeout_sec: float = float(os.environ.get("GEMINI_TIMEOUT", "30.0"))

    def generate(
        self,
        prompt: str,
        system_instruction: str = "You are SignBridge AI assistant.",
        task_type: str = "text",
        temperature: float = 0.3,
        max_output_tokens: int = 300,
        timeout: Optional[float] = None,
    ) -> GeminiResult:
        models = self._select_models_or_raise(lambda k: ModelSelector.get_candidate_models(k, task_type=task_type))
        return self._run_cascade(
            models,
            lambda key_info, model_name, call_timeout: {
                "key_info": key_info,
                "model_name": model_name,
                "prompt": prompt,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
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
        max_output_tokens: int,
        timeout: Optional[float] = None,
    ) -> str:
        """Low-level google-genai SDK caller."""
        client = key_info.client
        if not client or not hasattr(client, "models"):
            raise RuntimeError(f"SDK client not initialized for {key_info.key_id}")

        call_kwargs: Dict[str, Any] = {"model": model_name, "contents": prompt}
        try:
            from google.genai import types as genai_types
            cfg_kwargs: Dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            if system_instruction:
                cfg_kwargs["system_instruction"] = system_instruction
            effective_timeout = timeout if timeout is not None else self.timeout_sec
            if effective_timeout:
                cfg_kwargs["http_options"] = genai_types.HttpOptions(timeout=int(max(1000, effective_timeout * 1000)))
            call_kwargs["config"] = genai_types.GenerateContentConfig(**cfg_kwargs)
        except Exception:
            call_kwargs["contents"] = f"{system_instruction}\n\nUser Input: {prompt}" if system_instruction else prompt

        response = client.models.generate_content(**call_kwargs)
        raw_text = getattr(response, "text", None)
        if raw_text is not None:
            return str(raw_text)
        raise RuntimeError(f"Empty response from Gemini ({model_name})")

    def get_health_status(self) -> Dict[str, Any]:
        return {
            "service": "Google Gemini Manager",
            "is_available": self.is_available(),
            "total_keys": len(self.key_manager.keys),
            "keys": [k.to_health_dict() for k in self.key_manager.keys],
            "max_retries": self.max_retries,
            "max_model_fallbacks": self.max_model_fallbacks,
            "priority_models_text": TASK_PRIORITY_MODELS["text"][:5],
        }


gemini_manager = GeminiManager()
