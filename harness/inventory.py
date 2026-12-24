"""Phase 0: deterministic inventory of the task container (no model calls).

Walks the workdir and profiles every file with cheap, exact facts: size,
kind, CSV headers and row counts, spreadsheet sheet names, JSON top-level
keys, text heads. The product is a brief the planner works from, so the
model spends its turns on engineering, not on discovering the obvious.
"""

from __future__ import annotations

import json

_INVENTORY_SCRIPT = r'''
import csv, io, json, os, sys, zipfile

root = sys.argv[1]
out = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules")]
    for name in sorted(filenames):
        path = os.path.join(dirpath, name)
        rel = os.path.relpath(path, root)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        entry = {"path": rel, "size": size}
        ext = os.path.splitext(name)[1].lower()
        try:
            if ext in (".csv", ".tsv") and size < 50_000_000:
                with open(path, newline="", encoding="utf-8", errors="replace") as fh:
                    rows = list(csv.reader(fh))
                entry["kind"] = "table"
                entry["header"] = rows[0] if rows else []
                entry["rows"] = max(0, len(rows) - 1)
            elif ext in (".md", ".txt") and size < 200_000:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    entry["kind"] = "text"
                    entry["head"] = fh.read(600)
            elif ext == ".json" and size < 5_000_000:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    data = json.load(fh)
                entry["kind"] = "json"
                entry["keys"] = list(data)[:20] if isinstance(data, dict) else f"list[{len(data)}]"
            elif ext in (".xlsx", ".docx", ".pptx"):
                with zipfile.ZipFile(path) as zf:
                    entry["kind"] = "office-zip"
                    entry["members"] = zf.namelist()[:30]
            elif ext == ".pdf":
                entry["kind"] = "pdf"
                with open(path, "rb") as fh:
                    head = fh.read(200_000)
                entry["pages_hint"] = head.count(b"/Type /Page") or head.count(b"/Type/Page")
            elif ext in (".py", ".js", ".ts", ".yaml", ".yml", ".toml"):
                entry["kind"] = "code"
            else:
                entry["kind"] = ext.lstrip(".") or "binary"
        except Exception as exc:
            entry["profile_error"] = str(exc)[:120]
        out.append(entry)
print(json.dumps(out))
'''


async def build_inventory(session, state) -> str:
    """Run the inventory inside the task container; return the brief text."""
    await session.write_file("/tmp/.harness_inventory.py",
                             _INVENTORY_SCRIPT.encode("utf-8"))
    res = await session.exec(
        f"python3 /tmp/.harness_inventory.py {session.workdir}", timeout_sec=300)
    output = res.get("output", "")
    entries: list[dict] = []
    try:
        entries = json.loads(output[output.index("["):])
    except (ValueError, IndexError):
        state.findings.append("Inventory script output could not be parsed; "
                              "planner must explore manually.")
    lines = [f"WORKDIR: {session.workdir}",
             f"FILES: {len(entries)}"]
    for e in entries:
        line = f"- {e['path']} ({e['size']} B, {e.get('kind', '?')})"
        if e.get("header"):
            line += f" header={e['header']} rows={e.get('rows')}"
        if e.get("keys"):
            line += f" keys={e['keys']}"
        if e.get("members"):
            line += f" members={e['members'][:8]}"
        if e.get("pages_hint"):
            line += f" pages~{e['pages_hint']}"
        lines.append(line)
        if e.get("head"):
            lines.append(f"  head: {e['head'][:300]!r}")
    brief = "\n".join(lines)
    state.findings.append(f"Inventory: {len(entries)} files profiled.")
    return brief
