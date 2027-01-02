"""The error envelope, and the refusal helpers  (task 2.3; ADR-013, ADR-018, ADR-021).

Every failure leaves this process as ``{"error": {"code", "message", "details"}}``.
Success bodies are plain JSON - the envelope is not wrapped around success, because a
uniform wrapper makes every client unwrap twice and tells it nothing.

**The rule this module exists to enforce: refuse with a reason rather than guess.**
ADR-018 puts it sharply - *a ``getattr`` default that always fires is a fabricated value,
and that is worse than a refusal because it is silent.* Half of this system's behaviour is
refusing correctly: an unconfigured sibling, an oversized run, an unrecognised adapter
scaling, a non-conforming manifest. So refusal is a first-class return, not an exception
path bolted on afterwards.

**Fail closed where correctness is at stake.** A visible refusal is recoverable; a
silently wrong answer is not. That asymmetry is why a corrupted adapter must not load and
why an unknown ``scaling`` value is refused instead of assumed.
"""

from __future__ import annotations

from typing import Any


class Refusal(Exception):  # noqa: N818 - the project-wide name; renaming touches every module
    """A deliberate, named refusal - the normal way this system says no.

    Carries a stable ``code`` because the code is what another application matches on.
    ADR-010 fixes the spelling for an absent optional service as
    ``<service>_not_configured``, and eleven cross-feature refusal codes are spelled
    identically across the feature documents; that agreement is load-bearing, so a new
    code belongs in the feature's own documents before it appears here.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        if not code:
            raise ValueError("a Refusal must name a code; an unnamed refusal is unactionable")
        if not message:
            raise ValueError(f"Refusal {code!r} must carry a message saying what to do next")
        self.code = code
        self.message = message
        self.details: dict[str, Any] = details or {}
        super().__init__(f"{code}: {message}")

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle by the three constructor arguments, not by ``args``.

        ``args`` holds the one rendered string, so the default unpickle called
        ``Refusal("code: message")`` and failed; Celery then stored an
        ``UnpickleableExceptionWrapper`` in place of the refusal and its code (2026-12-21).
        Restored without calling ``__init__``, because subclasses take other arguments.
        """
        return (_restore_refusal, (type(self), self.args, dict(self.__dict__)))

    def envelope(self) -> dict[str, Any]:
        """The wire form. Always these three keys, always in this shape."""
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


def _restore_refusal(cls: type[Refusal], args: tuple[Any, ...], state: dict[str, Any]) -> Refusal:
    """Unpickle a :class:`Refusal` (or a subclass) from its args and attributes."""
    refusal = cls.__new__(cls)
    Exception.__init__(refusal, *args)
    refusal.__dict__.update(state)
    return refusal


def refuse(code: str, message: str, **details: Any) -> Refusal:
    """Build a :class:`Refusal`. ``raise refuse(...)`` reads as the sentence it is.

    The message says **what to do next**, not how the reader should feel (ADR-021). "Set
    MIDATAWORKS_BASE_URL to use contract parts" is useful; "Sorry, something went wrong"
    is not.
    """
    hint = TEACHING_FIX.get(code)
    if hint is not None and "fix" not in details:
        details = {**details, "fix": hint}
    step = TEACHING_NEXT.get(code)
    if step is not None and "next_steps" not in details:
        details = {**details, "next_steps": [{"tool": step[0], "args": {}, "why": step[1]}]}
    return Refusal(code, message, details or None)


#: ENH-018 028 (FR-028.31, FTDD 7): the ``fix`` line an MCP client reads for each new refusal
#: (``mcp_server/teaching.py`` takes ``details["fix"]``). One sentence each: what to change.
TEACHING_FIX: dict[str, str] = {
    "dpo_terms_missing": "add signal_source.dpo = {beta, reference} to the run definition",
    "dpo_reference_unavailable_on_continue": (
        "start a new run or a branch from the checkpoint; a continue cannot rebuild the "
        "original reference"
    ),
    "example_opens_with_assistant": "start each chat row with a user or system turn",
    "dpo_beta_absent": "state signal_source.dpo.beta on the run definition and submit again",
    "dpo_setting_retired": (
        "remove the retired environment setting and state the value on the run definition"
    ),
    "dpo_reference_needs_file_pairs": (
        "use reference frozen_copy, or a pairs part read from a file, with generated pairs"
    ),
    "dpo_reference_stale": "start a new run; the reference file no longer matches its start",
    "dpo_reference_budget_exceeded": (
        "use reference precomputed, an adapter run, or a card with more free memory"
    ),
    # 2026-12-24 (defect 6): the refusal names a miForge worker holding memory, when one does.
    "budget_exceeded": (
        "restart a miForge worker the message names as idle and holding memory (never one it "
        "names as running a task: wait for that task to finish), or reduce batch_size, or use "
        "a smaller model"
    ),
    "kl_reference_required": (
        "set signal_source.grpo.reference to frozen_copy, or kl_coefficient to 0"
    ),
    "generation_temperature_required": (
        "set signal_source.params.temperature above 0 (1 for an on-policy sample)"
    ),
    "gradient_accumulation_not_supported": "set gradient_accumulation to 1; raise batch_size",
    "batch_size_mismatch": "give one batch size, or the same value in both places",
    "template_not_prefix_stable": "use a chat template whose prefixes render stably",
    "example_no_assistant_turn": "give each chat row at least one assistant turn to train on",
    "retention_interval_not_defined": (
        "use the point rule, or a binary aggregation with upper_below_floor"
    ),
    "fp32_master_weights_absent": (
        "train a loaded copy, not an attached one, or use a float32 model"
    ),
}


def not_configured(service: str, *capabilities: str) -> Refusal:
    """An optional sibling is absent - which is **normal**, not an error (ADR-010).

    Names the service and the capabilities that needed it, so the caller learns what it
    cannot do rather than merely that something failed. Never substitute a different
    behaviour for a missing service: a score taken from a fallback provider, recorded as
    though it came from the configured one, is the fabricated value ADR-018 forbids.
    """
    return Refusal(
        f"{service}_not_configured",
        f"{service} is not configured; set its base URL to enable "
        f"{', '.join(capabilities) if capabilities else 'this capability'}.",
        {"service": service, "capabilities_unavailable": list(capabilities)},
    )


def require(value: Any, *, code: str, message: str, **details: Any) -> Any:
    """Return ``value`` when it is present, else refuse by name.

    Exists so that the tempting one-liner is the *correct* one. The shape this replaces -
    ``getattr(obj, "field", some_default)`` - returns the default on a typo in the field
    name, forever, with no signal; this raises.
    """
    if value is None:
        raise Refusal(code, message, details or None)
    return value


_VALIDATE = ("forge_validate_run", "validate the corrected definition before submitting it")

#: ENH-018 028 (FTDD 7): the ``next`` line for each new refusal, ``(tool, why)``. Each tool is
#: checked against the live MCP registry by ``tests/unit/mcp/test_teaching_errors.py``.
TEACHING_NEXT: dict[str, tuple[str, str]] = {
    "dpo_terms_missing": _VALIDATE,
    "dpo_reference_unavailable_on_continue": (
        "forge_plan_branch",
        "plan a branch from the checkpoint; a branch binds its own reference",
    ),
    "example_opens_with_assistant": _VALIDATE,
    "dpo_beta_absent": _VALIDATE,
    "dpo_setting_retired": ("forge_get_settings", "see which retired setting is still set"),
    "dpo_reference_needs_file_pairs": _VALIDATE,
    "dpo_reference_stale": (
        "forge_plan_branch",
        "plan a new run from the checkpoint; it computes its own reference",
    ),
    "dpo_reference_budget_exceeded": (
        "forge_estimate_budget",
        "see the memory the run needs with each reference choice",
    ),
    "kl_reference_required": _VALIDATE,
    "generation_temperature_required": _VALIDATE,
    "gradient_accumulation_not_supported": _VALIDATE,
    "batch_size_mismatch": _VALIDATE,
    "template_not_prefix_stable": _VALIDATE,
    "example_no_assistant_turn": _VALIDATE,
    "retention_interval_not_defined": _VALIDATE,
    "fp32_master_weights_absent": _VALIDATE,
}
