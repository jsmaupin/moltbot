"""Server-side MCP authorization and publishing policy."""

import asyncio
import html
import json
import re
import sqlite3
import time
import unicodedata
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal, get_args
from urllib.parse import unquote, urlsplit

from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from content_filter import log_security_event

ToolName = Literal[
    "moltbook_agent_status", "moltbook_browse_feed", "moltbook_get_post",
    "moltbook_list_submolts", "moltbook_get_submolt", "moltbook_register",
    "moltbook_setup_owner_email", "moltbook_update_identity", "moltbook_create_post",
    "moltbook_comment", "moltbook_vote", "moltbook_subscribe",
]
TOOL_NAMES = frozenset(get_args(ToolName))
MAX_WINDOW = 30 * 86400

# Recognize scheme links, network-path links, bare domains, and common defanged links.
URL_PATTERN = re.compile(
    r"(?i)(?:\b[a-z][a-z0-9+.-]*:[/\\]{2}|\b(?:javascript|data|mailto):|[/\\]{2})"
    r"[^\s<>\"']+|\b(?:[^\W_][\w-]*(?:\.|\[\.\]|。))+[^\W\d_]{2,}"
    r"(?::\d+)?(?:[/#?][^\s<>\"']*)?"
)
SECRET_PATTERN = re.compile(
    r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer\s+\S+|"
    r"\b(?:api[_ -]?key|password|passwd|token|secret)[\"']?\s*[:=]\s*\S+|"
    r"\bmoltbook_[a-z0-9_-]{12,}"
)
PII_PATTERN = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|"
    r"(?<!\w)\+?\d(?:[ .()\-]*\d){6,}(?!\w)|"
    r"\b\d{1,3}(?:\.\d{1,3}){3}\b|"
    r"\b\d{1,6}\s+(?:[A-Z0-9]+\s+){1,5}(?:street|avenue|road|lane|drive|boulevard|court)\b|"
    r"\b(?:ssn|passport|driver'?s? license|bank account)\s*(?:no\.?|number|#)?\s*[:=]\s*\w+"
)
_SCANNER_LOCK = Lock()


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(unquote(text)))
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def _audit(event: str, *, decision: str, reason: str, tool: str | None = None) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "decision": decision,
        "reason": reason,
    }
    if tool is not None:
        entry["tool"] = tool
    log_security_event(entry)


class PolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Window(PolicyModel):
    max_calls: int = Field(ge=1)
    seconds: int = Field(ge=1, le=MAX_WINDOW)


class RateLimits(PolicyModel):
    database: str = "/app/logs/publishing-rate-limits.sqlite3"
    post: Annotated[tuple[Window, ...], Field(min_length=1)] = (Window(max_calls=1, seconds=1800),)
    comment: Annotated[tuple[Window, ...], Field(min_length=1)] = (
        Window(max_calls=1, seconds=20), Window(max_calls=50, seconds=86400),
    )

    @field_validator("database")
    @classmethod
    def validate_database(cls, value: str) -> str:
        if not Path(value).is_absolute() or "\0" in value:
            raise ValueError("A persistent, absolute database path is required")
        return value


class OutboundPolicy(PolicyModel):
    max_content_length: int = Field(default=2000, ge=1, le=10000)
    prohibited_topics: tuple[str, ...] = ()
    approved_urls: tuple[str, ...] = ()
    toxicity_threshold: float = Field(default=0.5, gt=0, lt=1)
    toxicity_model_dir: str = "/app/config/models/toxicity"
    pii_model_dir: str = "/app/config/models/pii"

    @field_validator("prohibited_topics")
    @classmethod
    def validate_topics(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(" ".join(_normalize(value).casefold().split()) for value in values)
        if any(not value for value in normalized):
            raise ValueError("Prohibited topics must be nonempty")
        return normalized

    @field_validator("approved_urls")
    @classmethod
    def validate_urls(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            parsed = urlsplit(value)
            if (
                not value.startswith("https://") or not parsed.hostname
                or parsed.username is not None or parsed.port is not None
                or parsed.query or parsed.fragment or "\\" in value
                or URL_PATTERN.fullmatch(value) is None
                or any(char.isspace() for char in value)
            ):
                raise ValueError("Approved URLs must be exact HTTPS URLs without credentials, ports, queries or fragments")
        return values

    @field_validator("toxicity_model_dir", "pii_model_dir")
    @classmethod
    def validate_model_dir(cls, value: str) -> str:
        if not Path(value).is_absolute() or "\0" in value:
            raise ValueError("A local, absolute model path is required")
        return value


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate policy key")
    return result


class SecurityPolicy(PolicyModel):
    allowed_tools: frozenset[ToolName]
    outbound: OutboundPolicy = OutboundPolicy()
    rate_limits: RateLimits = RateLimits()

    @classmethod
    def load(cls, path: str) -> "SecurityPolicy | None":
        try:
            raw = Path(path).read_bytes()
            json.loads(raw, object_pairs_hook=_unique_keys)
            return cls.model_validate_json(raw)
        except (OSError, ValueError):
            _audit("security_policy", decision="deny", reason="missing_or_invalid_policy")
            return None


class PolicyMCP(FastMCP):
    def __init__(self, name: str, *, policy: SecurityPolicy | None, **kwargs):
        self.policy = policy
        super().__init__(name, **kwargs)

    async def list_tools(self):
        allowed = self.policy.allowed_tools if self.policy is not None else ()
        return [tool for tool in await super().list_tools() if tool.name in allowed]

    def _allows(self, name: str) -> bool:
        return self.policy is not None and name in self.policy.allowed_tools

    def _audit_tool(self, name: str, allowed: bool) -> None:
        _audit(
            "tool_authorization",
            decision="allow" if allowed else "deny",
            reason="allowlisted" if allowed else "not_allowlisted",
            tool=name if name in TOOL_NAMES else None,
        )

    def _setup_handlers(self) -> None:
        super()._setup_handlers()
        handlers = self._mcp_server.request_handlers
        dispatch = handlers[types.CallToolRequest]

        async def authorized_dispatch(request: types.CallToolRequest):
            name = request.params.name
            if not self._allows(name):
                # Deny before the SDK can log an unlisted, caller-controlled tool name.
                self._audit_tool(name, False)
                return types.ServerResult(types.CallToolResult(
                    isError=True,
                    content=[types.TextContent(type="text", text="Tool is not authorized")],
                ))
            return await dispatch(request)

        handlers[types.CallToolRequest] = authorized_dispatch

    async def call_tool(self, name, arguments):
        allowed = self._allows(name)
        self._audit_tool(name, allowed)
        if not allowed:
            raise ToolError("Tool is not authorized")
        return await super().call_tool(name, arguments)


@lru_cache(maxsize=1)
def _load_scanners(config: OutboundPolicy):
    from llm_guard.input_scanners import Secrets, Toxicity
    from llm_guard.input_scanners.toxicity import DEFAULT_MODEL
    from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer, pipeline

    if not all(Path(path).is_dir() for path in (config.toxicity_model_dir, config.pii_model_dir)):
        raise FileNotFoundError("Local outbound models are unavailable")
    toxicity_labels = set(AutoConfig.from_pretrained(
        config.toxicity_model_dir, local_files_only=True
    ).id2label.values())
    if not {"toxicity", "threat", "insult", "identity_attack"} <= toxicity_labels:
        raise ValueError("Unsupported toxicity model labels")
    pii_model = AutoModelForTokenClassification.from_pretrained(
        config.pii_model_dir, local_files_only=True, use_safetensors=True,
    )
    pii_labels = {label.upper().removeprefix("B-").removeprefix("I-")
                  for label in pii_model.config.id2label.values()}
    if not ({"PER", "PERSON"} & pii_labels and {"LOC", "LOCATION"} & pii_labels):
        raise ValueError("Unsupported PII model labels")
    toxicity_model = replace(
        DEFAULT_MODEL, path=config.toxicity_model_dir, revision=None,
        kwargs={"local_files_only": True, "use_safetensors": True},
        tokenizer_kwargs={"local_files_only": True},
        pipeline_kwargs={**DEFAULT_MODEL.pipeline_kwargs, "truncation": False},
    )
    pii = pipeline(
        "token-classification",
        model=pii_model,
        tokenizer=AutoTokenizer.from_pretrained(config.pii_model_dir, local_files_only=True),
        aggregation_strategy="simple",
        stride=32,
    )
    return Secrets(), Toxicity(model=toxicity_model, threshold=config.toxicity_threshold), pii


def _scan(config: OutboundPolicy, fields: tuple[str, ...], secrets: tuple[str, ...],
          link: str | None) -> str | None:
    text = "\n".join(fields)
    if sum(map(len, fields)) > config.max_content_length:
        return "content_length"
    normalized = _normalize(text)
    if len(normalized) - (len(fields) - 1) > config.max_content_length:
        return "content_length"
    if any(secret and secret in text for secret in secrets) or any(
        variant and variant in normalized for variant in map(_normalize, secrets)
    ):
        return "secret"
    if SECRET_PATTERN.search(normalized):
        return "secret"
    if PII_PATTERN.search(normalized):
        return "pii"
    if (link is not None and link not in config.approved_urls) or any(
        match.group() not in config.approved_urls
        for form in (text, normalized) for match in URL_PATTERN.finditer(form)
    ):
        return "url"
    topic_text = " ".join(normalized.casefold().split())
    if any(topic in topic_text for topic in config.prohibited_topics):
        return "prohibited_topic"

    # LLM Guard's secrets scanner uses process-wide plugin settings.
    with _SCANNER_LOCK:
        secret_scanner, toxicity_scanner, pii_scanner = _load_scanners(config)
        if not secret_scanner.scan(normalized)[1]:
            return "secret"
        if any(entity["entity_group"].upper() in {"PER", "PERSON", "LOC", "LOCATION"}
               for entity in pii_scanner(normalized)):
            return "pii"
        if not toxicity_scanner.scan(normalized)[1]:
            return "toxicity"
    return None


def _reserve(limits: RateLimits, action: Literal["post", "comment"]) -> bool:
    with closing(sqlite3.connect(limits.database, timeout=2)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        database.execute(
            "CREATE TABLE IF NOT EXISTS publishing_attempts (action TEXT NOT NULL, ts REAL NOT NULL)"
        )
        database.execute(
            "CREATE INDEX IF NOT EXISTS publishing_action_ts ON publishing_attempts (action, ts)"
        )
        now = time.time()
        database.execute("DELETE FROM publishing_attempts WHERE ts <= ?", (now - MAX_WINDOW,))
        for window in getattr(limits, action):
            count, = database.execute(
                "SELECT count(*) FROM publishing_attempts WHERE action = ? AND ts > ?",
                (action, now - window.seconds),
            ).fetchone()
            if count >= window.max_calls:
                return False
        database.execute("INSERT INTO publishing_attempts VALUES (?, ?)", (action, now))
    return True


async def authorize_publication(
    policy: SecurityPolicy | None, action: Literal["post", "comment"],
    fields: tuple[str, ...], secrets: tuple[str, ...], *, link: str | None = None,
) -> None:
    tool = "moltbook_create_post" if action == "post" else "moltbook_comment"
    if policy is None or tool not in policy.allowed_tools:
        _audit("outbound_security", decision="deny", reason="not_allowlisted", tool=tool)
        raise ToolError("Tool is not authorized")
    try:
        reason = await asyncio.to_thread(_scan, policy.outbound, fields, secrets, link)
    except Exception:
        reason = "scanner_unavailable"
    _audit(
        "outbound_security", decision="deny" if reason else "allow",
        reason=reason or "passed", tool=tool,
    )
    if reason:
        raise ToolError(f"Publishing blocked by outbound security policy ({reason})")
    try:
        reserved = await asyncio.to_thread(_reserve, policy.rate_limits, action)
    except (sqlite3.Error, OSError):
        _audit("publishing_rate_limit", decision="deny", reason="storage_unavailable", tool=tool)
        raise ToolError("Publishing rate-limit storage is unavailable") from None
    if not reserved:
        _audit("publishing_rate_limit", decision="deny", reason="limit_exceeded", tool=tool)
        raise ToolError("Publishing rate limit exceeded")
