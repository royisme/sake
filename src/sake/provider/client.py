import asyncio
import builtins
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from importlib import import_module
from typing import Any, ClassVar

from sake.provider.exceptions import (
    ErrorClass,
    LlmError,
    ProviderError,
    TimeoutError,
    normalize_api_error,
)
from sake.provider.streaming import CloseOnce, closing_stream, guard_idle
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import ReasoningLevel, Role
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamError, StreamEvent

ConfigInput = ProviderConfig | dict[str, Any]


def _coerce_config(config: ConfigInput) -> ProviderConfig:
    """Accept either a ``ProviderConfig`` or a plain dict for ergonomics."""
    if isinstance(config, ProviderConfig):
        return config
    return ProviderConfig.model_validate(config)


class ProviderClient(ABC):
    """Abstract base class for LLM provider clients."""

    # OpenAI-shaped subclasses provide these SDK adapter seams. They are class
    # annotations only; providers that do not use the shared helpers need not
    # initialize them.
    converter: Any
    client: Any

    #: Static capability/metadata for this provider. Subclasses override it.
    METADATA: ClassVar[ProviderMetadata | None] = None

    def __init__(self, config: ConfigInput) -> None:
        self.config = _coerce_config(config)

    def with_no_sdk_retries(self) -> "ProviderClient":
        """Return a view whose managed calls disable vendor SDK retries."""
        return self

    @abstractmethod
    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a chat completion using the provider's API.

        Args:
            messages: Messages to send to the chat completion API.
            model: The model to use; falls back to ``config.model`` when omitted.
            **kwargs: Provider-specific request options.

        Returns:
            A normalized completion response.
        """
        ...

    @abstractmethod
    def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat completion, yielding normalized :class:`StreamEvent` objects.

        Concrete subclasses implement this as an ``async def`` with ``yield``
        (an async generator).  The stream yields ``text`` / ``reasoning`` delta
        events followed by a single terminal ``done`` event carrying the fully
        assembled :class:`~sake.provider.types.completion_response.CompletionResponse`.

        Args:
            messages: Messages to send to the chat completion API.
            model: The model to use; falls back to ``config.model`` when omitted.
            **kwargs: Provider-specific request options.

        Returns:
            An async iterator of :class:`StreamEvent` objects.
        """
        ...

    async def list_models(self) -> list[str]:
        """List available model ids from the provider, if supported.

        Optional discovery capability consumed by the harness ``/login`` and
        ``/switch`` flows — not part of the reasoning loop. The default returns
        an empty list so callers fall back to a custom model entry; providers
        with a models endpoint override this. A successful call also doubles as
        credential validation for the login flow.
        """
        return []

    async def complete_simple(
        self,
        prompt: str,
        *,
        model: str | None = None,
        reasoning: ReasoningLevel = ReasoningLevel.NONE,
        **kwargs: Any,
    ) -> str:
        """Complete a single user prompt and return assistant text."""
        request_kwargs = {**self._reasoning_kwargs(reasoning), **kwargs}
        response = await self.create_chat_completion(
            [{"role": Role.USER, "content": prompt}],
            model=model,
            **request_kwargs,
        )
        return response.choices[0].message.content or ""

    def stream_simple(
        self,
        prompt: str,
        *,
        model: str | None = None,
        reasoning: ReasoningLevel = ReasoningLevel.NONE,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a single user prompt through the normalized event seam."""
        request_kwargs = {**self._reasoning_kwargs(reasoning), **kwargs}
        return self.stream_chat_completion(
            [{"role": Role.USER, "content": prompt}],
            model=model,
            **request_kwargs,
        )

    def request_options(
        self,
        *,
        reasoning: ReasoningLevel = ReasoningLevel.NONE,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Translate provider-agnostic request settings to vendor kwargs.

        The public seam the agent loop / harness uses to inject thinking and
        ``max_tokens`` without knowing each vendor's parameter shape. Reasoning
        maps through :meth:`_reasoning_kwargs`; ``max_tokens`` passes through.
        """
        options = dict(self._reasoning_kwargs(reasoning))
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        return options

    def resolve_model(self, model: str | None = None) -> str:
        """Resolve the model name from the call argument or config."""
        resolved = model or self.config.model
        if not resolved:
            msg = "Model is required in create_chat_completion() or config.model"
            raise ProviderError(msg)
        return resolved

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        """Map a provider-agnostic reasoning hint to provider kwargs."""
        return {}

    async def _create(
        self,
        coro: Any,
        *,
        deadline: float | None = None,
        timeout_seconds: float | None = None,
    ) -> Any:
        """Await a vendor SDK call, normalizing any error.

        Shared construction-wrap for both the non-stream ``create_*`` and the
        stream ``_relay_stream`` path. Per ``provider-layer.md`` (§Error
        normalization) pre-stream request construction failures raise a
        normalized ``LlmError`` — this is that single seam. ``deadline`` is an
        absolute event-loop time bounding a stream open.
        """
        guard = asyncio.timeout_at(deadline)
        try:
            async with guard:
                return await coro
        except LlmError:
            raise
        except builtins.TimeoutError as exc:
            if not guard.expired():
                raise normalize_api_error(exc) from exc
            after = f" after {timeout_seconds:g}s" if timeout_seconds else ""
            raise TimeoutError(
                f"stream open timed out{after} (stage=open)",
                error_class=ErrorClass.TRANSIENT,
            ) from exc
        except Exception as exc:
            raise normalize_api_error(exc) from exc

    async def _relay_stream(
        self,
        vendor_stream: Any,
        model: str,
        *,
        first_deadline: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Iterate a vendor stream, emitting normalized ``StreamEvent`` objects.

        Finalizes the terminal ``done`` event's ``partial`` snapshot, and
        converts a mid-stream vendor failure into a typed ``error`` event
        (distinct from a construction failure, which raises in ``_create`` —
        see ``provider-layer.md`` §Streaming). The stream ends at ``done``, so a
        later stall or error cannot overwrite a complete reply.
        """
        first_budget = self.config.stream_first_timeout
        if first_deadline is not None:
            first_budget = max(0.0, first_deadline - asyncio.get_running_loop().time())
        vendor_stream = CloseOnce(vendor_stream)
        chunks = guard_idle(
            vendor_stream,
            first_budget=first_budget,
            first_timeout=self.config.stream_first_timeout,
            idle_timeout=self.config.stream_idle_timeout,
        )
        try:
            # ``vendor_stream`` is closed here too: a guard closed before its first
            # chunk never enters its own cleanup.
            async with (
                closing_stream(vendor_stream),
                closing_stream(chunks),
                closing_stream(self.converter.convert_stream(chunks)) as events,
            ):
                async for event in events:
                    if event.type == "done":
                        if event.response is not None:
                            event.partial = event.response.choices[0].message
                        yield event
                        return
                    yield event
        except LlmError as exc:
            yield StreamEvent(type="error", error=StreamError.from_exception(exc))
        except Exception as exc:
            yield StreamEvent(
                type="error",
                error=StreamError.from_exception(normalize_api_error(exc)),
            )

    async def _list_openai_models(self) -> list[str]:
        """List models from an OpenAI-shaped ``client.models.list()`` endpoint.

        The three OpenAI-protocol clients share this exact shape; Google's
        GenAI pager differs and keeps its own override. ``client`` is the SDK
        client each subclass builds in ``__init__``.
        """
        page = await self._create(self.client.models.list())
        return sorted(model.id for model in page.data)

    @staticmethod
    def _client_kwargs(config: ProviderConfig) -> dict[str, Any]:
        """Standard SDK constructor kwargs (present-only) shared by most clients.

        Providers whose SDK takes a different shape (e.g. Google nests the
        timeout) build their own kwargs instead.
        """
        kwargs: dict[str, Any] = {}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.base_url:
            kwargs["base_url"] = config.base_url
        if config.timeout is not None:
            kwargs["timeout"] = config.timeout
        return kwargs


class ProviderClientFactory:
    """Factory for creating provider clients from configuration."""

    _registry: ClassVar[dict[str, type[ProviderClient]]] = {}
    _lazy_registry: ClassVar[dict[str, str]] = {}

    def __init__(self, config: ConfigInput) -> None:
        self.config = _coerce_config(config)

    @classmethod
    def register(cls, provider: str, client_cls: type[ProviderClient]) -> None:
        """Register a provider client implementation."""
        cls._registry[provider] = client_cls

    @classmethod
    def register_lazy(cls, provider: str, import_path: str) -> None:
        """Register a provider client by import path, loaded on first use."""
        cls._lazy_registry[provider] = import_path

    @classmethod
    def metadata_for(cls, provider: str) -> ProviderMetadata | None:
        """Return the static metadata registered for a provider, if any."""
        client_cls = cls._client_cls(provider)
        return client_cls.METADATA if client_cls else None

    def create_client(self) -> ProviderClient:
        """Create a client based on the provider config."""
        provider = self.config.provider
        if not provider:
            msg = "Provider name is required in config.provider"
            raise ProviderError(msg)

        client_cls = self._client_cls(provider)
        if client_cls is None:
            msg = f"Unsupported provider: {provider}"
            raise ProviderError(msg)

        return client_cls(self.config)

    @classmethod
    def from_config(cls, config: ConfigInput, **overrides: Any) -> ProviderClient:
        """Build a client from a config, applying overrides and env defaults.

        Missing ``api_key`` / ``base_url`` are resolved from the provider's
        metadata and the environment (e.g. ``$ANTHROPIC_API_KEY``). The input
        config is never mutated — overrides and defaults land on a fresh copy.
        """
        base = _coerce_config(config)
        updates = {k: v for k, v in overrides.items() if v is not None}
        resolved = ProviderConfig.model_validate({**base.model_dump(), **updates})
        if resolved.provider:
            cls._apply_metadata_defaults(resolved)
        return cls(resolved).create_client()

    @classmethod
    def from_spec(cls, spec: str, **overrides: Any) -> ProviderClient:
        """Create a client from a ``"provider@model"`` spec string.

        The part before ``@`` selects the provider; the part after it (optional)
        sets the default model. Any provider-specific setting can be supplied as a
        keyword override (``api_key``, ``base_url``, ``timeout``).

        Examples:
            ProviderClientFactory.from_spec("openai@gpt-5.5")
            ProviderClientFactory.from_spec("anthropic", api_key="sk-...")
        """
        provider, _, model = spec.partition("@")
        provider = provider.strip()
        if not provider:
            msg = f"Invalid provider spec: {spec!r} (expected 'provider@model')"
            raise ProviderError(msg)

        data: dict[str, Any] = {"provider": provider}
        if model := model.strip():
            data["model"] = model
        return cls.from_config(data, **overrides)

    @classmethod
    def _apply_metadata_defaults(cls, config: ProviderConfig) -> None:
        """Fill api_key / base_url in place from provider metadata + environment."""
        metadata = cls.metadata_for(config.provider) if config.provider else None
        if metadata is None:
            return
        if (
            not config.api_key
            and metadata.env_key
            and (env_key := os.environ.get(metadata.env_key))
        ):
            config.api_key = env_key
        if not config.base_url:
            if metadata.env_api_base and (env := os.environ.get(metadata.env_api_base)):
                config.base_url = env
            elif metadata.default_base_url:
                config.base_url = metadata.default_base_url

    @classmethod
    def _client_cls(cls, provider: str) -> type[ProviderClient] | None:
        client_cls = cls._registry.get(provider)
        if client_cls is not None:
            return client_cls
        import_path = cls._lazy_registry.get(provider)
        if import_path is None:
            return None
        module_name, _, attr = import_path.partition(":")
        if not module_name or not attr:
            msg = f"Invalid lazy provider import path: {import_path!r}"
            raise ProviderError(msg)
        module = import_module(module_name)
        loaded = getattr(module, attr)
        if not issubclass(loaded, ProviderClient):
            msg = f"Lazy provider is not a ProviderClient: {import_path!r}"
            raise ProviderError(msg)
        cls._registry[provider] = loaded
        return loaded
