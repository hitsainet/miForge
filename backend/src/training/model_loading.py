"""The one place miForge builds a ``transformers`` model: Hub kernels are always off.

Found live 2026-12-25 (run ``llama-adapter-hubbase-tf527``): after transformers 5.27.1,
``from_pretrained`` defaults ``use_kernels`` to **True** when the ``kernels`` package is
installed (transformers 5.27 pins it, so it always is). Model loading then downloaded and
executed compiled kernels from the Hugging Face Hub (``kernels-community/liger-kernels``
``LigerRMSNorm``, ``kernels-community/rotary``, ``kernels-community/activation``):
unpinned, unreviewed third-party code in the worker that holds the GPU lease, and a change
of the math between runs.

Two switches, both needed (read in the installed transformers 5.27.1):

- ``use_kernels=False`` on every ``from_pretrained`` of a model. ``modeling_utils``
  turns an omitted (``None``) value into ``True``; ``False`` makes ``set_use_kernels``
  skip ``kernelize`` entirely.
- ``USE_HUB_KERNELS=NO`` in the process environment. ``hub_kernels._kernels_enabled``
  reads it **at every call** and it gates the paths ``use_kernels`` does not reach:
  ``lazy_load_kernel`` (quantised and fused integrations fetch through it) and
  ``register_kernel_mapping_transformers``. It also forces ``use_kernels`` off if a
  future caller passed ``True``.

``from_config`` never kernelises (``_from_config`` has no ``set_use_kernels``) and
**refuses** a ``use_kernels`` keyword (it reaches the model's ``__init__``), so the
helper sets the environment switch and asserts the built module reports
``use_kernels`` False instead.

``tests/unit/test_no_hub_kernels.py`` asserts every model build in ``src`` goes through
this module, and that each load path hands transformers the switch.
"""

from __future__ import annotations

import os
from typing import Any

HUB_KERNELS_ENV = "USE_HUB_KERNELS"
HUB_KERNELS_OFF = "NO"


def disable_hub_kernels() -> None:
    """Turn transformers' Hub-kernel switch off for this process (read at call time)."""
    os.environ[HUB_KERNELS_ENV] = HUB_KERNELS_OFF


def _refuse_kernelised(module: Any) -> Any:
    if getattr(module, "use_kernels", False):
        raise RuntimeError(
            "transformers kernelised a model miForge built with Hub kernels off; refusing "
            "to train on layers replaced by code fetched from the Hub"
        )
    return module


def load_pretrained_model(auto_model: Any, directory: Any, **kwargs: Any) -> Any:
    """``auto_model.from_pretrained`` with remote code off and Hub kernels off."""
    disable_hub_kernels()
    module = auto_model.from_pretrained(
        directory, trust_remote_code=False, use_kernels=False, **kwargs
    )
    return _refuse_kernelised(module)


def build_model_from_config(auto_model: Any, config: Any) -> Any:
    """``auto_model.from_config`` with remote code off and Hub kernels off."""
    disable_hub_kernels()
    module = auto_model.from_config(config, trust_remote_code=False)
    return _refuse_kernelised(module)
