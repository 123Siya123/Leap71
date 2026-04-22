"""Abstract base class for a Noyron-style Knowledge Module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time

from ..kernel.voxels import VoxelField


@dataclass
class BuildResult:
    """Returned by :meth:`KnowledgeModule.build`.

    ``voxels`` is the primary output geometry.  ``aux`` holds secondary
    fields (e.g. per-fluid domain masks for a heat exchanger).  ``report``
    is a human-readable summary of the physics derivation — a log that
    lets the engineer see *why* the tool chose a given geometry.
    """
    voxels: VoxelField
    aux: Dict[str, VoxelField] = field(default_factory=dict)
    report: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def log(self, line: str) -> None:
        self.report.append(line)

    def print_report(self) -> None:
        print("\n".join(self.report))
        print(f"[build finished in {self.elapsed_s:.2f} s]")


class KnowledgeModule:
    """Base class for all physics-aware generators.

    Subclasses MUST override :meth:`_build_impl` and SHOULD override
    :meth:`validate`.  The public :meth:`build` method handles timing,
    reporting and basic invariants.
    """

    name = "KnowledgeModule"

    # ------------------------------------------------------------------
    def validate(self) -> List[str]:
        """Return a list of human-readable warnings or errors.  An empty
        list means the inputs are physically sensible.  Subclasses append
        to this list; the base class implementation is a no-op."""
        return []

    # ------------------------------------------------------------------
    def _build_impl(self, result: BuildResult) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    def build(self, strict: bool = True) -> BuildResult:
        issues = self.validate()
        if issues and strict:
            raise ValueError(f"{self.name} validation failed:\n  - "
                             + "\n  - ".join(issues))
        result = BuildResult(voxels=None, report=[])  # type: ignore[arg-type]
        for line in issues:
            result.log(f"[WARN] {line}")
        t0 = time.perf_counter()
        self._build_impl(result)
        result.elapsed_s = time.perf_counter() - t0
        if result.voxels is None:
            raise RuntimeError(f"{self.name}._build_impl did not assign voxels")
        result.log(f"[{self.name}] built {result.voxels}")
        return result
