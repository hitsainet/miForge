"""FP32 master weights for half-precision trainable parameters (FR-028.11, N-01; FTID §7, IC-4).

A bf16 or fp16 parameter cannot hold an update smaller than half its ulp: at lr 1e-5 a bf16
model moved 15.6% of its entries in 200 steps and its median first step was 0, while the loss
still fell. The optimizer is therefore built over :meth:`MasterWeights.parameters` - an FP32
copy of every half-precision trainable parameter, and the parameter itself when it is already
FP32 - and :meth:`MasterWeights.step` moves the gradients onto the masters, steps, and rounds
the masters back into the model.

``step._apply_update`` delegates here when it is handed masters, so ``run_one`` still reads as
three stages (IC-4). The masters are part of trainer state (``master_weights.safetensors``):
without them a resume re-derives them from the rounded weights and loses the sub-ulp part.
"""

from __future__ import annotations

from typing import Any

from core.errors import refuse

#: How a restore obtained the masters, for the log line and the restore's caller.
MASTER_STATE_RESTORED = "restored"
MASTER_STATE_REDERIVED = "rederived"


class MasterWeights:
    """The FP32 parameters an optimizer is built over, paired with the model's own."""

    def __init__(self, module: Any) -> None:
        import torch

        self._names: list[str] = []
        self._params: list[Any] = []
        #: ``(name, model parameter, fp32 master)`` for half-precision parameters only.
        self._pairs: list[tuple[str, Any, Any]] = []
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if p.dtype is torch.float32:
                master = p
            else:
                master = p.detach().float().clone().requires_grad_(True)
                self._pairs.append((name, p, master))
            self._names.append(name)
            self._params.append(master)

    def parameters(self) -> list[Any]:
        """What the optimizer is built over: every trainable parameter's FP32 master."""
        return list(self._params)

    def names(self) -> list[str]:
        """The model's names for :meth:`parameters`, in the same order."""
        return list(self._names)

    @property
    def half_precision(self) -> int:
        """How many trainable parameters have a separate master (0 for an FP32 model)."""
        return len(self._pairs)

    def step(self, optimizer: Any, scheduler: Any) -> None:
        """Gradients onto the masters, one update, one schedule step, masters back.

        The model's gradients are released after the copy: they were consumed through the
        masters, and a gradient left allocated on a half-precision parameter is memory the
        budget did not count.
        """
        import torch

        for _name, p, m in self._pairs:
            m.grad = None if p.grad is None else p.grad.detach().float()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        with torch.no_grad():
            for _name, p, m in self._pairs:
                p.copy_(m)  # rounds to p.dtype
                p.grad = None
        try:
            optimizer.zero_grad(set_to_none=True)
        except TypeError:
            optimizer.zero_grad()

    def state_dict(self) -> dict[str, Any]:
        """The separate masters by parameter name. Empty for an FP32 model."""
        return {name: m.detach().clone() for name, _p, m in self._pairs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore saved masters into these, refusing any that do not fit.

        Raises:
            Refusal: ``trainer_state_inconsistent`` when the saved names, shapes or dtypes
                differ from this run's masters - restoring them would train weights that are
                not the ones the checkpoint holds.
        """
        import torch

        expected = {name: m for name, _p, m in self._pairs}
        mismatched = sorted(set(expected) ^ set(state))
        mismatched += sorted(
            name
            for name in set(expected) & set(state)
            if tuple(state[name].shape) != tuple(expected[name].shape)
            or state[name].dtype is not torch.float32
        )
        if mismatched:
            raise refuse(
                "trainer_state_inconsistent",
                f"The saved FP32 master weights do not fit this run's parameters "
                f"({len(mismatched)} differ, e.g. {mismatched[:3]}). Restoring them would "
                f"train weights other than the checkpoint's. Continue from a checkpoint "
                f"written by this run configuration.",
                mismatched=mismatched[:20],
                expected_masters=len(expected),
                saved_masters=len(state),
            )
        with torch.no_grad():
            for name, m in expected.items():
                m.copy_(state[name])
