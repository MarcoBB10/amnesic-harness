"""Structured task state.

The agent's memory of a task is this record, not the raw conversation:
requirements with their sources, evidence, decisions, check results and
budget checkpoints. It is re-injected (compactly) on every model turn, so
context stays bounded and the trajectory stays auditable. Numbers are kept
as the exact strings they arrived in; nothing here rounds or re-formats a
value, because a summary that turns 0.035 into 0.35 invalidates the work.
"""

from __future__ import annotations

import json
import time


class Requirement:
    def __init__(self, rid: str, text: str, source: str = "",
                 deliverable: str = "", check: str = ""):
        self.id = rid
        self.text = text
        self.source = source          # where the requirement comes from (file/page/clause)
        self.deliverable = deliverable  # container path it is satisfied in, if any
        self.check = check            # shell command that must exit 0, if any
        self.status = "pending"       # pending | done | failed
        self.evidence = ""            # exact pointer: file + value, never a paraphrase

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("id", "text", "source", "deliverable", "check", "status", "evidence")}


class TaskState:
    def __init__(self, instruction: str):
        self.instruction = instruction
        self.started = time.monotonic()
        self.requirements: list[Requirement] = []
        self.findings: list[str] = []
        self.decisions: list[str] = []
        self.check_results: list[dict] = []
        self.checkpoints: dict[str, dict] = {}
        self.input_tokens = 0
        self.output_tokens = 0
        self.model_calls = 0
        self.repair_rounds = 0
        self.phase = "inventory"

    # -- requirements --------------------------------------------------------

    def add_requirements(self, items: list[dict]) -> None:
        for i, item in enumerate(items, 1):
            self.requirements.append(Requirement(
                rid=str(item.get("id") or f"R{i}"),
                text=str(item.get("text", "")),
                source=str(item.get("source", "")),
                deliverable=str(item.get("deliverable", "")),
                check=str(item.get("check", "")),
            ))

    def mark(self, rid: str, status: str, evidence: str = "") -> None:
        for req in self.requirements:
            if req.id == rid:
                req.status = status
                if evidence:
                    req.evidence = evidence
                return

    def open_requirements(self) -> list[Requirement]:
        return [r for r in self.requirements if r.status != "done"]

    # -- accounting ------------------------------------------------------------

    def add_usage(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += int(input_tokens)
        self.output_tokens += int(output_tokens)
        self.model_calls += 1

    def set_checkpoint(self, name: str, note: str = "") -> None:
        self.checkpoints[name] = {
            "elapsed_sec": round(time.monotonic() - self.started, 1),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_calls": self.model_calls,
            "note": note,
        }

    # -- rendering ---------------------------------------------------------------

    def render_context(self, max_chars: int = 20000) -> str:
        lines = ["TASK STATE (authoritative; trust this over recollection):"]
        if self.requirements:
            lines.append("Requirements:")
            for r in self.requirements:
                line = f"- [{r.status}] {r.id}: {r.text}"
                if r.source:
                    line += f" (source: {r.source})"
                if r.deliverable:
                    line += f" -> {r.deliverable}"
                if r.evidence:
                    line += f" | evidence: {r.evidence}"
                lines.append(line)
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"- {f}" for f in self.findings[-20:])
        if self.decisions:
            lines.append("Decisions:")
            lines.extend(f"- {d}" for d in self.decisions[-10:])
        failed = [c for c in self.check_results if not c.get("ok")]
        if failed:
            lines.append("Failing checks (fix these, do not re-argue them):")
            for c in failed[-10:]:
                lines.append(f"- {c.get('name')}: {c.get('detail', '')[:400]}")
        text = "\n".join(lines)
        return text[:max_chars]
