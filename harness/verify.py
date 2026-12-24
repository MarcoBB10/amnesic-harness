"""Deterministic verification.

Two layers, both free of model calls:

1. Built-in deliverable checks: every declared deliverable exists, is
   non-empty, and parses as its format claims (CSV rows read, JSON loads,
   zip integrity, text decodes).
2. Registered command checks: during planning the harness records, per
   requirement, a shell command that re-derives the requirement's facts
   from the ORIGINAL task sources and must exit 0. The verifier runs them
   verbatim; the producer's own outputs are never trusted as their own
   evidence.

Also included: fault-injection utilities (seeded faults). Verifiers are
themselves tested by mutating known-good deliverables — swapped values
that keep totals, scaled coordinates, a deleted required row — and
measuring whether the check suite catches them.
"""

from __future__ import annotations

import csv
import io
import json


async def _deliverable_ok(session, path: str) -> tuple[bool, str]:
    res = await session.exec(
        f"test -f {shell_quote(path)} && stat -c %s {shell_quote(path)} || echo MISSING",
        timeout_sec=60)
    out = (res.get("output") or "").strip()
    if out == "MISSING" or not out:
        return False, "deliverable missing"
    try:
        size = int(out.splitlines()[-1])
    except ValueError:
        return False, f"cannot stat deliverable ({out[:80]})"
    if size == 0:
        return False, "deliverable is empty"
    lower = path.lower()
    try:
        if lower.endswith(".csv"):
            data = await session.read_file(path)
            rows = list(csv.reader(io.StringIO(data.decode("utf-8", "replace"))))
            if len(rows) < 2:
                return False, "csv has no data rows"
        elif lower.endswith(".json"):
            data = await session.read_file(path)
            json.loads(data.decode("utf-8", "replace"))
        elif lower.endswith(".zip"):
            res = await session.exec(
                f"python3 -c \"import zipfile,sys; zipfile.ZipFile({path!r}).testzip() "
                f"and sys.exit(1)\"", timeout_sec=120)
            if res.get("exit_code") not in (0, None):
                return False, "zip integrity check failed"
    except Exception as exc:
        return False, f"format check failed: {exc}"
    return True, f"exists, {size} B, format ok"


def shell_quote(path: str) -> str:
    return "'" + path.replace("'", "'\\''") + "'"


async def run_checks(session, state) -> float:
    """Run every check; record results in state; return the pass fraction."""
    results: list[dict] = []
    for req in state.requirements:
        if req.deliverable:
            ok, detail = await _deliverable_ok(session, req.deliverable)
            results.append({"name": f"{req.id}:deliverable", "ok": ok, "detail": detail})
            if not req.check:
                req.status = "done" if ok else "failed"
                if ok:
                    req.evidence = req.deliverable
        if req.check:
            res = await session.exec(req.check, timeout_sec=600)
            ok = res.get("exit_code") == 0 and not res.get("timed_out")
            detail = (res.get("output") or "")[-400:]
            results.append({"name": f"{req.id}:check", "ok": ok, "detail": detail})
            req.status = "done" if ok else "failed"
            if ok:
                req.evidence = f"check passed: {req.check[:80]}"
    state.check_results = results
    if not results:
        return 0.0
    return sum(1 for r in results if r["ok"]) / len(results)


# -- seeded faults (verifier self-tests) -------------------------------------

def fault_swap_numeric_cells(csv_bytes: bytes, column: str, row_a: int, row_b: int) -> bytes:
    """Swap two values in one numeric column, keeping the column total."""
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    header = rows[0]
    col = header.index(column)
    rows[1 + row_a][col], rows[1 + row_b][col] = rows[1 + row_b][col], rows[1 + row_a][col]
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue().encode("utf-8")


def fault_scale_value(csv_bytes: bytes, column: str, row: int, factor: float) -> bytes:
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    col = rows[0].index(column)
    rows[1 + row][col] = repr(float(rows[1 + row][col]) * factor)
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue().encode("utf-8")


def fault_delete_row(csv_bytes: bytes, row: int) -> bytes:
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    del rows[1 + row]
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue().encode("utf-8")
