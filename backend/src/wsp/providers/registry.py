"""The provider registry (FR-016.8, WR-2).

Explicit registration, availability by setting, no fallback.

A provider is an **id string** (``miwsp_engine``) with a version and the operations and styles it
supports.
The backend never imports a provider library (the fence in ``test_wsp_fences.py``): the library runs
only
in the worker image. A provider is *available* when its id is in ``WSP_PROVIDERS_AVAILABLE``; asking
for an
unregistered id is ``provider_unknown`` and for a registered but unavailable one
``provider_unavailable``. A retired id (:data:`RETIRED`) is unregistered, so it is
``provider_unknown`` too, and the message says it was retired.
**Nothing falls back to another provider**: a run made by a provider nobody asked for is a
fabricated
provenance (ADR-018).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from core.errors import refuse
from wsp.models import BUNDLE_KINDS
from wsp.settings import WSPSettings


@dataclass(frozen=True)
class ProviderDescriptor:
    id: str
    version: str
    operations: frozenset[str]
    styles: frozenset[str]
    #: Feature 025 (FR-025.4, PD-025-2, PD-025-8): the operations each bundle kind admits.
    #: Required, keyed by exactly ``BUNDLE_KINDS`` (checked at registration): a kind added without
    #: a row must fail loudly, never silently get every operation.
    operations_by_kind: Mapping[str, frozenset[str]]

    def public(self, available: bool) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "operations": sorted(self.operations),
            "operations_by_kind": {
                kind: sorted(ops) for kind, ops in sorted(self.operations_by_kind.items())
            },
            "styles": sorted(self.styles),
            "available": available,
        }


PROVIDERS: dict[str, ProviderDescriptor] = {}


def register(descriptor: ProviderDescriptor) -> None:
    kinds = set(descriptor.operations_by_kind)
    if kinds != set(BUNDLE_KINDS):
        raise ValueError(
            f"provider {descriptor.id!r} must list operations for exactly {sorted(BUNDLE_KINDS)}, "
            f"not {sorted(kinds)}"
        )
    for kind, ops in descriptor.operations_by_kind.items():
        if not ops <= descriptor.operations:
            raise ValueError(f"provider {descriptor.id!r}: {kind} names an unknown operation")
    PROVIDERS[descriptor.id] = descriptor


#: Providers that once ran here and were retired (feature 018, FR-018.18; F18-D3). Each is NOT
#: registered, so a new run naming one is refused ``provider_unknown`` (with this note in the
#: message) and a replay of one of its runs ``replay_unavailable_provider_retired``
#: (``wsp.runs.create_replay``). Its runs keep their records: document, transcript, calls and
#: candidates still read in full.
RETIRED: dict[str, str] = {
    "weightspace": (
        "weightspace 0.3.0 was retired after miwsp_engine passed the switch record "
        "(0xcc/reviews/018_switch.md); its runs stay readable but cannot be replayed"
    ),
}


#: The provider: ``miwsp_engine``, miStudio's own engine in the worker image (feature 018;
#: FR-018.1; D23, D28), the default since the switch (FR-018.17) and the only one since the
#: retirement (FR-018.18). Available only when named in ``WSP_PROVIDERS_AVAILABLE``. The version
#: is the engine's own ``wsp_worker.miwsp_engine.VERSION`` (the backend never imports the worker;
#: a test pins the two equal).
register(
    ProviderDescriptor(
        id="miwsp_engine",
        version="0.1.0",
        operations=frozenset({"inspect", "create", "repair"}),
        styles=frozenset({"session", "program"}),
        # FR-025.4: fitting a lens (create on jlens_layers) stays in miWorkbench (D10).
        operations_by_kind={
            "linear_probe": frozenset({"inspect", "create", "repair"}),
            "sae": frozenset({"inspect", "create", "repair"}),
            "jlens_layers": frozenset({"inspect", "repair"}),
            "jlens_watchlist": frozenset({"inspect", "create", "repair"}),
            # Feature 034 (FR-034.6): an MLP probe is created (a fresh head) and repaired.
            "mlp_probe": frozenset({"inspect", "create", "repair"}),
            # 034-B (FR-034.20): a barrier is repaired, never built from zero.
            "barrier_probe": frozenset({"inspect", "repair"}),
        },
    )
)


def listing(settings: WSPSettings) -> list[dict[str, Any]]:
    on = settings.providers_available()
    return [PROVIDERS[k].public(k in on) for k in sorted(PROVIDERS)]


def get(provider_id: str, settings: WSPSettings) -> ProviderDescriptor:
    descriptor = PROVIDERS.get(provider_id)
    if descriptor is None:
        retired = RETIRED.get(provider_id)
        raise refuse(
            "provider_unknown",
            f"No WSP provider is registered as {provider_id!r}"
            + (f" ({retired})" if retired else "")
            + "; GET /api/v1/wsp/providers lists them.",
            provider=provider_id,
        )
    if provider_id not in settings.providers_available():
        raise refuse(
            "provider_unavailable",
            f"WSP provider {provider_id!r} is not enabled here; the operator enables it in "
            "WSP_PROVIDERS_AVAILABLE. No other provider is used in its place.",
            provider=provider_id,
        )
    return descriptor


def require_operation(descriptor: ProviderDescriptor, operation: str, style: str) -> None:
    if operation not in descriptor.operations or style not in descriptor.styles:
        raise refuse(
            "provider_operation_unsupported",
            f"Provider {descriptor.id!r} does not support {operation} in {style} style.",
        )


def require_kind_operation(descriptor: ProviderDescriptor, operation: str, kind: str) -> None:
    """FR-025.4: ``operation`` on a bundle of ``kind`` is in the provider's per-kind table, else
    ``wsp_operation_not_supported_for_kind`` (before anything is frozen or queued)."""
    allowed = descriptor.operations_by_kind.get(kind, frozenset())
    if operation not in allowed:
        raise refuse(
            "wsp_operation_not_supported_for_kind",
            f"Provider {descriptor.id!r} does not run {operation} on a {kind} bundle; it runs "
            f"{', '.join(sorted(allowed)) or 'nothing'} there.",
            bundle_kind=kind,
            operation=operation,
            allowed=sorted(allowed),
        )
