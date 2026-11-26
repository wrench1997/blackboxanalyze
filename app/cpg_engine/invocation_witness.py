"""Runtime invocation witnesses for PG-429-HLLR.

The witness records only what a local, disposable fixture actually executed.
Evaluator-only ground truth (the vulnerable line, expected verdict, and typed
oracle answer) is deliberately kept outside ``to_model_projection``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    raw = value if isinstance(value, bytes) else _canonical_json(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class InvocationFrame:
    """A function frame observed in the local fixture runtime."""

    file_path: str
    function: str
    role: str  # application | library | runtime
    definition_line: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "function": self.function,
            "role": self.role,
            "definition_line": self.definition_line,
        }


@dataclass(frozen=True)
class InvocationWitness:
    """Bounded evidence that a library path was actually called.

    ``trace_line_hits`` is retained for evaluator-side diagnostics only.  It
    is never returned by ``to_model_projection`` because exact line hits would
    leak the answer that the line-localization model is expected to infer.
    """

    language: str
    entry_file: str
    entry_function: str
    frames: Tuple[InvocationFrame, ...] = ()
    observed_effect: str = "none"
    pre_state: Mapping[str, str] = field(default_factory=dict)
    post_state: Mapping[str, str] = field(default_factory=dict)
    return_shape: str = "none"
    exception_shape: str = "none"
    call_count: int = 0
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    trace_line_hits: Tuple[Tuple[str, int], ...] = ()

    @property
    def app_frames(self) -> Tuple[InvocationFrame, ...]:
        return tuple(frame for frame in self.frames if frame.role == "application")

    @property
    def library_frames(self) -> Tuple[InvocationFrame, ...]:
        return tuple(frame for frame in self.frames if frame.role == "library")

    @property
    def library_call_observed(self) -> bool:
        return bool(self.library_frames and self.call_count >= 1)

    @property
    def evidence_sha256(self) -> str:
        payload = {
            "language": self.language,
            "entry_file": self.entry_file,
            "entry_function": self.entry_function,
            "frames": [frame.to_dict() for frame in self.frames],
            "observed_effect": self.observed_effect,
            "pre_state": dict(self.pre_state),
            "post_state": dict(self.post_state),
            "return_shape": self.return_shape,
            "exception_shape": self.exception_shape,
            "call_count": self.call_count,
            "source_hashes": dict(self.source_hashes),
            "trace_line_hits": list(self.trace_line_hits),
        }
        return _sha256(payload)

    def evaluator_record(self) -> Dict[str, Any]:
        """Return the full bounded record for the evaluator/audit side."""
        return {
            "language": self.language,
            "entry_file": self.entry_file,
            "entry_function": self.entry_function,
            "frames": [frame.to_dict() for frame in self.frames],
            "observed_effect": self.observed_effect,
            "pre_state": dict(self.pre_state),
            "post_state": dict(self.post_state),
            "return_shape": self.return_shape,
            "exception_shape": self.exception_shape,
            "call_count": self.call_count,
            "source_hashes": dict(self.source_hashes),
            "trace_line_hits": [list(item) for item in self.trace_line_hits],
            "library_call_observed": self.library_call_observed,
            "evidence_sha256": self.evidence_sha256,
        }

    def to_model_projection(self) -> Dict[str, Any]:
        """Return label-free runtime context for the line-localization model.

        Exact trace line hits, source hashes, package identifiers and oracle
        answers are intentionally omitted. Function definition lines are safe
        structural context; the root-cause line is not a function definition.
        """
        return {
            "language": self.language,
            "entry_role": "application",
            "entry_function": self.entry_function,
            "observed_app_functions": sorted({frame.function for frame in self.app_frames}),
            "observed_library_functions": sorted({frame.function for frame in self.library_frames}),
            "library_call_observed": self.library_call_observed,
            "observed_effect": self.observed_effect,
            "pre_state_shape": sorted(str(key) for key in self.pre_state),
            "post_state_shape": sorted(str(key) for key in self.post_state),
            "state_changed": dict(self.pre_state) != dict(self.post_state),
            "return_shape": self.return_shape,
            "exception_shape": self.exception_shape,
            "call_count_bucket": min(max(int(self.call_count), 0), 3),
            "evidence_present": True,
        }


def source_hashes(files: Mapping[str, str]) -> Dict[str, str]:
    """Hash source snapshots without retaining source text in evidence."""
    return {
        str(path): hashlib.sha256(str(code).encode("utf-8")).hexdigest()
        for path, code in sorted(files.items())
    }


def frames_from_trace(
    frames: Iterable[InvocationFrame],
    *,
    max_frames: int = 32,
) -> Tuple[InvocationFrame, ...]:
    """Deduplicate and bound a runtime frame sequence."""
    result: List[InvocationFrame] = []
    seen: set[Tuple[str, str, str, Optional[int]]] = set()
    for frame in frames:
        key = (frame.file_path, frame.function, frame.role, frame.definition_line)
        if key in seen:
            continue
        seen.add(key)
        result.append(frame)
        if len(result) >= max_frames:
            break
    return tuple(result)


__all__ = [
    "InvocationFrame",
    "InvocationWitness",
    "frames_from_trace",
    "source_hashes",
]
