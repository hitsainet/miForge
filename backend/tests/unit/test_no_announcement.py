"""miForge sends no weight-change announcement (024 FR-024.12; D16; ADR-030).

D16 withdrew the event: a sibling learns that weights changed by comparing identities, never
by a notice from miForge. There is no outbox. Two surfaces could send one:

1. **clients/**: no non-``GET`` sibling call whose path or (literal) body names a weights
   change. The inventory guard in ``test_never_clears.py`` forces any new call through review;
   this pattern catches a notice even when someone declares it.
2. **the live Celery task registry**: no task whose name is a notice, an outbox or a webhook.

Controls (024 build record): M14 plants a ``client.post("/api/v1/events/weights_changed", …)`` in
``clients/miworkbench.py``; M14b registers a ``miforge.notify.weights_changed`` task.
"""

from __future__ import annotations

import re

from tests.support import sibling_calls

#: Words a weight-change notice is made of, in a path or a body key.
NOTICE = re.compile(
    r"weight|commit|checkpoint|notif|announc|webhook|outbox|event|chang|stale|fresh|reload|"
    r"invalidat",
    re.I,
)
#: A task that would carry a notice.
NOTICE_TASK = re.compile(r"announc|notif|webhook|outbox|broadcast|weights[-_.]?changed", re.I)


def test_no_client_call_sends_a_weight_change_notice() -> None:
    sites = sibling_calls.sites()
    writes = [site for site in sites if site.method != "GET"]
    assert writes, "the walk found no non-GET sibling call: it is not reading clients/"
    for site in writes:
        named = [site.path, *(site.body_keys or ())]
        hits = [text for text in named if NOTICE.search(text)]
        assert not hits, (
            f"clients/{site.module}.py:{site.line} {site.method} {site.path} names a weights "
            f"change ({hits}): miForge announces nothing (D16, FR-024.12)"
        )


#: The words of a notice in a path miForge itself never writes to (its own write routes name runs,
#: checkpoints, commits and the like, so :data:`NOTICE` is too wide for the whole source).
NOTICE_ANYWHERE = re.compile(r"weights?[-_]?chang|announc|notif|webhook|outbox|broadcast", re.I)


def test_no_write_anywhere_in_the_source_sends_a_notice() -> None:
    """A notice sent from outside ``clients/`` (``services/``, a task, a tool) is the same breach
    (024 review, G2: one planted in ``services/approval_gates.py`` passed every guard)."""
    writes = sibling_calls.write_calls()
    assert len(writes) > 100, "the walk is not reading backend/src"
    hits = [
        (site.module, site.line, site.method, site.path)
        for site in writes
        if NOTICE_ANYWHERE.search(" ".join([site.path, *(site.body_keys or ())]))
    ]
    assert not hits, f"write calls that announce a weights change: {hits} (D16, FR-024.12)"


def test_no_celery_task_is_a_notice() -> None:
    from workers.celery_app import TASK_CHAIN_SWEEP, celery_app

    celery_app.loader.import_default_modules()
    names = [name for name in celery_app.tasks if not name.startswith("celery.")]
    assert TASK_CHAIN_SWEEP in names, "the task registry is not the production one"
    notices = [name for name in names if NOTICE_TASK.search(name)]
    assert not notices, f"tasks {notices} would announce a weights change (D16, FR-024.12)"
