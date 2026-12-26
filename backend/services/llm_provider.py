"""
Shared resilient LLM provider infrastructure (key health, error classification,
model discovery ordering, and Model x Key retry/fallback cascade).
"""

import os
import time
import threading
import logging
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict


class KeyStatus(Enum):
    AVAILABLE = "AVAILABLE"
    COOLDOWN = "COOLDOWN"
    RATE_LIMITED = "RATE_LIMITED"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    INVALID = "INVALID"


class ErrorType(Enum):
    RATE_LIMIT = "RATE_LIMIT"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    AUTHENTICATION_ERROR = "AUTHENTICATION_ERROR"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    PERMISSION_ERROR = "PERMISSION_ERROR"
    SERVER_ERROR = "SERVER_ERROR"
    TIMEOUT = "TIMEOUT"
    NETWORK_ERROR = "NETWORK_ERROR"
    INVALID_REQUEST = "INVALID_REQUEST"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


class LLMResult(TypedDict):
    text: str
    provider: str
    model: str
    key_id: str
    fallback_used: bool
    retries: int


_ERROR_RULES: Tuple[Tuple[ErrorType, Tuple[str, ...]], ...] = (
    # Check QUOTA_EXHAUSTED before RATE_LIMIT so 429 quota errors don't downgrade to brief rate limits
    (ErrorType.QUOTA_EXHAUSTED, ("quota", "insufficient_quota", "billing", "exceeded your current quota")),
    (ErrorType.RATE_LIMIT, ("429", "resourceexhausted", "rate_limit", "rate limit", "too many requests")),
    # Check AUTHENTICATION_ERROR before PERMISSION_ERROR so 403 API_KEY_INVALID still invalidates bad keys
    (ErrorType.AUTHENTICATION_ERROR, (
        "401", "api_key_invalid", "invalid_api_key", "unauthenticated",
        "api key not valid", "authentication", "invalid api key",
    )),
    (ErrorType.PERMISSION_ERROR, ("403", "permission_denied", "permission denied")),
    (ErrorType.MODEL_NOT_FOUND, (
        "terms", "model_terms_required", "requires terms", "404", "not found",
        "model_not_found", "is not found for api version", "unsupported model",
        "model not supported", "does not exist", "decommissioned",
    )),
    (ErrorType.SERVER_ERROR, ("500", "503", "unavailable", "internalservererror", "server error")),
    (ErrorType.TIMEOUT, ("timeout", "timed out", "deadline exceeded")),
    (ErrorType.NETWORK_ERROR, ("connection", "network", "failed to establish a new connection")),
    (ErrorType.INVALID_REQUEST, ("400", "invalidargument", "invalid_request_error", "bad request")),
)


def mask_key(key: Optional[str]) -> str:
    """Safely mask an API key for logs without exposing credentials."""
    if not key:
        return "NONE"
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}...{key[-4:]}"


class ErrorClassifier:
    """Classifies raw SDK and HTTP exceptions into actionable ErrorType values."""

    @staticmethod
    def classify(exc: Exception) -> Tuple[ErrorType, str]:
        err_str = str(exc)
        err_lower = err_str.lower()
        for err_type, markers in _ERROR_RULES:
            if any(m in err_lower for m in markers):
                return err_type, err_str
        return ErrorType.UNKNOWN_ERROR, err_str


class BaseKeyInfo:
    """Runtime health and cooldown tracker for a single API key."""

    def __init__(self, key_id: str, api_key: str):
        self.key_id: str = key_id
        self.api_key: str = api_key.strip()
        self.masked: str = mask_key(self.api_key)
        self.status: KeyStatus = KeyStatus.AVAILABLE
        self.success_count: int = 0
        self.failure_count: int = 0
        self.cooldown_until: float = 0.0
        self.consecutive_failures: int = 0
        self.last_used: Optional[float] = None
        self.last_error_type: Optional[ErrorType] = None
        self.last_error_message: Optional[str] = None
        self.client: Any = None
        self.discovered_models: List[str] = []
        self.discovery_time: float = 0.0
        self._init_sdk_client()

    def _init_sdk_client(self):
        """Subclasses override to instantiate provider SDK client."""

    def is_available(self, now: Optional[float] = None) -> bool:
        """Return whether key is usable right now, recovering expired cooldowns."""
        if self.status == KeyStatus.INVALID:
            return False
        current_time = now if now is not None else time.time()
        if self.status in (KeyStatus.COOLDOWN, KeyStatus.RATE_LIMITED, KeyStatus.QUOTA_EXHAUSTED):
            if current_time >= self.cooldown_until:
                self.status = KeyStatus.AVAILABLE
                self.consecutive_failures = 0
                return True
            return False
        return self.status == KeyStatus.AVAILABLE

    def to_health_dict(self) -> Dict[str, Any]:
        """Sanitized status dictionary for telemetry (no plain-text keys)."""
        now = time.time()
        remaining = max(0.0, round(self.cooldown_until - now, 1)) if self.cooldown_until > now else 0.0
        return {
            "key_id": self.key_id,
            "configured": bool(self.api_key),
            "status": self.status.value,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "consecutive_failures": self.consecutive_failures,
            "cooldown_remaining_sec": remaining,
            "last_error": self.last_error_type.value if self.last_error_type else None,
            "discovered_models_count": len(self.discovered_models),
        }


class BaseKeyManager:
    """Manages key discovery from env, cooldown accounting, and priority rotation."""

    def __init__(
        self,
        key_cls: type,
        env_prefix: str,
        fallback_env: str,
        provider_tag: str,
        logger: logging.Logger,
        rate_limit_base_sec: float = 10.0,
    ):
        self._key_cls = key_cls
        self._env_prefix = env_prefix
        self._fallback_env = fallback_env
        self._tag = provider_tag
        self._logger = logger
        self._rate_limit_base_sec = rate_limit_base_sec
        self._lock = threading.Lock()  # ponytail: single manager lock; per-key if contention matters
        self.keys: List[BaseKeyInfo] = []
        self._load_keys()

    def _load_keys(self):
        self.keys = []
        k1 = os.environ.get(f"{self._env_prefix}_API_KEY_1") or os.environ.get(self._fallback_env)
        k2 = os.environ.get(f"{self._env_prefix}_API_KEY_2")
        if k1 and k1.strip():
            self.keys.append(self._key_cls("KEY_1", k1))
        if k2 and k2.strip() and k2.strip() != (k1.strip() if k1 else ""):
            self.keys.append(self._key_cls("KEY_2", k2))
        legacy_k = os.environ.get(self._fallback_env)
        if legacy_k and legacy_k.strip() and all(k.api_key != legacy_k.strip() for k in self.keys):
            self.keys.append(self._key_cls("KEY_LEGACY", legacy_k))
        valid_count = sum(1 for k in self.keys if k.status != KeyStatus.INVALID)
        self._logger.info(f"[{self._tag}] KeyManager initialized with {len(self.keys)} key(s) ({valid_count} active).")

    def get_available_keys(self) -> List[BaseKeyInfo]:
        now = time.time()
        with self._lock:
            return [k for k in self.keys if k.is_available(now)]

    def record_success(self, key_info: BaseKeyInfo):
        with self._lock:
            key_info.success_count += 1
            key_info.consecutive_failures = 0
            key_info.status = KeyStatus.AVAILABLE
            key_info.last_used = time.time()
            success_count = key_info.success_count
        self._logger.debug(f"[{self._tag}] Request succeeded on {key_info.key_id} (Total Successes: {success_count})")

    def record_failure(self, key_info: BaseKeyInfo, error_type: ErrorType, error_msg: str):
        with self._lock:
            key_info.failure_count += 1
            key_info.consecutive_failures += 1
            key_info.last_error_type = error_type
            key_info.last_error_message = error_msg
            now = time.time()

            if error_type == ErrorType.RATE_LIMIT:
                cooldown_sec = min(120.0, self._rate_limit_base_sec * (2 ** (key_info.consecutive_failures - 1)))
                key_info.status = KeyStatus.RATE_LIMITED
                key_info.cooldown_until = now + cooldown_sec
                self._logger.warning(f"[{self._tag}] {key_info.key_id} rate-limited. Cooldown for {cooldown_sec:.0f}s. Switching key.")
            elif error_type == ErrorType.QUOTA_EXHAUSTED:
                key_info.status = KeyStatus.QUOTA_EXHAUSTED
                key_info.cooldown_until = now + 900.0
                self._logger.error(f"[{self._tag}] {key_info.key_id} quota exhausted. Disabled for 15 mins. Switching key.")
            elif error_type == ErrorType.AUTHENTICATION_ERROR:
                key_info.status = KeyStatus.INVALID
                self._logger.error(f"[{self._tag}] {key_info.key_id} authentication failed (Invalid API Key). Disabled permanently.")
            elif error_type in (ErrorType.SERVER_ERROR, ErrorType.TIMEOUT):
                cooldown_sec = min(30.0, 5.0 * key_info.consecutive_failures)
                key_info.status = KeyStatus.COOLDOWN
                key_info.cooldown_until = now + cooldown_sec
                self._logger.warning(f"[{self._tag}] {key_info.key_id} transient error ({error_type.value}). Cooldown for {cooldown_sec:.0f}s.")

    def reset_health(self):
        with self._lock:
            for k in self.keys:
                if k.status != KeyStatus.INVALID:
                    k.status = KeyStatus.AVAILABLE
                    k.consecutive_failures = 0
                    k.cooldown_until = 0.0


def order_candidate_models(
    key_info: BaseKeyInfo,
    preferred: List[str],
    discover_fn: Callable[[BaseKeyInfo], None],
    extra_filter: Optional[Callable[[str], bool]] = None,
) -> List[str]:
    """Order discovered models according to preferred list, refreshing hourly."""
    now = time.time()
    if not key_info.discovered_models or (now - key_info.discovery_time > 3600):
        discover_fn(key_info)

    if key_info.discovered_models:
        ordered = [m for m in preferred if m in key_info.discovered_models]
        for m in key_info.discovered_models:
            if m not in ordered and (extra_filter is None or extra_filter(m)):
                ordered.append(m)
        return ordered or preferred

    return preferred


class BaseLLMManager:
    """Base cascade runner over (candidate models x active keys x retries)."""

    provider_tag: str = "LLM"
    provider_display: str = "LLM"
    max_backoff: float = 8.0
    _logger: logging.Logger = logging.getLogger("SignBridge.LLM")
    key_manager: BaseKeyManager
    max_retries: int = 3
    max_model_fallbacks: int = 4

    def _call_sdk(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError("Subclasses must implement _call_sdk")

    def is_available(self) -> bool:
        return len(self.key_manager.get_available_keys()) > 0

    def _run_cascade(
        self,
        candidate_models: List[str],
        call_kwargs_fn: Callable[[BaseKeyInfo, str, Optional[float]], Dict[str, Any]],
        timeout: Optional[float] = None,
    ) -> LLMResult:
        total_retries = 0
        overall_errors: List[str] = []
        deadline_ts = (time.monotonic() + timeout) if timeout is not None else None

        for model_idx, model_name in enumerate(candidate_models):
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            active_keys = self.key_manager.get_available_keys()
            if not active_keys:
                break

            for key_info in active_keys:
                if deadline_ts is not None and time.monotonic() >= deadline_ts:
                    break
                self._logger.info(f"[{self.provider_tag}] Attempting request | Model: {model_name} | Key: {key_info.key_id}")

                for attempt in range(1, self.max_retries + 1):
                    remaining = (deadline_ts - time.monotonic()) if deadline_ts is not None else None
                    if remaining is not None and remaining <= 0:
                        break
                    call_timeout = max(0.5, remaining) if remaining is not None else None
                    try:
                        text_output = self._call_sdk(**call_kwargs_fn(key_info, model_name, call_timeout))
                        if text_output and text_output.strip():
                            self.key_manager.record_success(key_info)
                            return {
                                "text": text_output.strip(),
                                "provider": f"{self.provider_display} ({model_name})",
                                "model": model_name,
                                "key_id": key_info.key_id,
                                "fallback_used": (model_idx > 0) or (key_info.key_id != "KEY_1"),
                                "retries": total_retries,
                            }
                    except Exception as e:
                        error_type, err_msg = ErrorClassifier.classify(e)
                        total_retries += 1
                        overall_errors.append(f"[{model_name} / {key_info.key_id}] {error_type.value}: {str(e)[:120]}")

                        if error_type == ErrorType.INVALID_REQUEST:
                            self._logger.error(f"[{self.provider_tag}] Invalid request format: {err_msg}")
                            raise ValueError(f"Invalid {self.provider_tag} request: {err_msg}")

                        if error_type in (ErrorType.MODEL_NOT_FOUND, ErrorType.PERMISSION_ERROR):
                            self._logger.warning(f"[{self.provider_tag}] Model '{model_name}' unavailable or denied on {key_info.key_id} ({error_type.value}). Falling back to next model.")
                            break

                        self.key_manager.record_failure(key_info, error_type, err_msg)

                        if error_type in (ErrorType.RATE_LIMIT, ErrorType.QUOTA_EXHAUSTED, ErrorType.AUTHENTICATION_ERROR):
                            break

                        if error_type in (ErrorType.SERVER_ERROR, ErrorType.TIMEOUT, ErrorType.NETWORK_ERROR):
                            if attempt < self.max_retries:
                                backoff = min(self.max_backoff, 1.0 * (2 ** (attempt - 1)))
                                if deadline_ts is not None and (time.monotonic() + backoff) >= deadline_ts:
                                    break
                                self._logger.info(f"[{self.provider_tag}] Transient error on {key_info.key_id}. Retrying in {backoff:.1f}s (Attempt {attempt}/{self.max_retries})...")
                                time.sleep(backoff)
                            else:
                                self._logger.warning(f"[{self.provider_tag}] Exhausted {self.max_retries} attempts on {key_info.key_id}. Switching key/model.")
                                break

        error_details = "; ".join(overall_errors[-4:]) if overall_errors else "All keys/models exhausted"
        self._logger.error(f"[{self.provider_tag}] All {self.provider_tag} models and keys exhausted. Technical summary: {error_details}")
        raise RuntimeError(f"{self.provider_tag} service temporarily unavailable. (Attempts: {total_retries})")

    def _select_models_or_raise(self, select_fn: Callable[[BaseKeyInfo], List[str]]) -> List[str]:
        available_keys = self.key_manager.get_available_keys()
        if not available_keys:
            all_keys = self.key_manager.keys
            if all_keys:
                min_wait = min((k.cooldown_until - time.time() for k in all_keys if k.cooldown_until > time.time()), default=5.0)
                self._logger.warning(f"[{self.provider_tag}] All keys are currently in cooldown/quota. Shortest wait: {min_wait:.1f}s.")
            raise RuntimeError(f"{self.provider_tag} service temporarily unavailable: No active API keys available.")
        return select_fn(available_keys[0])[: self.max_model_fallbacks]
