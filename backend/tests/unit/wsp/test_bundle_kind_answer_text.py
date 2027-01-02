"""Feature 034 (FTASKS 5.3, 15.3; latent defect 0.5(e)): the bundle answers' ``bundle_kind`` text
names every bundle kind miForge takes.

The description read "linear_probe or sae" for two features after J-Lens kinds were added, and an
agent reading the answer contract was told two kinds existed. The text is read from the live model
(what the answer contract generator reads), the kinds from ``wsp.models.BUNDLE_KINDS``, so a kind
added to the table without the text turns this red.
"""

from __future__ import annotations

import re

from schemas.answers_wsp_bundles import WspBundleDocument
from wsp.models import BUNDLE_KINDS


def test_the_bundle_kind_text_names_every_kind() -> None:
    text = WspBundleDocument.model_fields["bundle_kind"].description or ""
    named = set(re.findall(r"[a-z_]+", text))
    missing = [kind for kind in BUNDLE_KINDS if kind not in named]
    assert not missing, f"the bundle_kind description leaves out {missing}"
    assert "barrier_probe" in BUNDLE_KINDS, "the kind table is not the 034-B one"
