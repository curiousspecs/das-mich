"""Check every run-2 Freud phrase against the OCR file it was copied from.

    python tools/verify_run2_sources.py --source-dir <folder holding the OCR .txt files>
    python tools/verify_run2_sources.py --write-table      # regenerate run2/SOURCES.md

A phrase passes when its letters and digits, in order, occur in the OCR file's letters
and digits (so line breaks, hyphenation, letter-spacing and stray OCR marks do not
matter, and a changed letter does). The line number of the match is printed so the
page can be read off the nearest running head. The OCR is uncorrected: a pass shows
the phrase is what the OCR says, not that the OCR matches the printed page.

Files are looked up by the names in core/run2_prompts.py (Source.ocr_file); a file
`<source key>.txt` in the folder is accepted too.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from core import run2_prompts as P  # noqa: E402

TABLE_HEAD = """# Run 2 - sources of every instruction phrase

Generated from `core/run2_prompts.py` by `tools/verify_run2_sources.py --write-table`.
Each instruction is its phrases joined by newlines, nothing added. Texts are
uncorrected OCR of the editions below; see the module docstring for how a phrase is
transcribed.

"""


def _alnum(text: str) -> tuple[str, list[int]]:
    """Letters and digits only, plus the source line of each kept character."""
    out, lines, line = [], [], 1
    for ch in text:
        if ch == "\n":
            line += 1
        elif ch.isalnum():
            out.append(ch)
            lines.append(line)
    return "".join(out), lines


def write_table() -> Path:
    body = TABLE_HEAD + P.sources_table() + "\n## Editions\n\n"
    for s in P.SOURCES.values():  # translations are listed once supplied
        sha = s.sha256 or "not recorded"
        body += f"- **[{s.key}]** {s.work}. {s.edition}. OCR file: `{s.ocr_file}` (sha256 {sha}).\n"
    out = HERE / "run2" / "SOURCES.md"
    out.write_text(body, encoding="utf-8", newline="\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-dir", type=Path)
    ap.add_argument("--write-table", action="store_true")
    args = ap.parse_args(argv)
    if args.write_table:
        print(f"wrote {write_table()}")
    if not args.source_dir:
        return 0

    failures = 0
    cache: dict[str, tuple[str, list[int]]] = {}
    sources = dict(P.SOURCES)
    for d in P.GROUPS.values():
        for items in d.values():
            for it in items:
                for v in getattr(it, "versions", ()):
                    sources.setdefault(v.source.key, v.source)
    for key, src in sources.items():
        path = next((p for p in (args.source_dir / src.ocr_file,
                                 args.source_dir / f"{key}.txt") if p.exists()), None)
        if path is None:
            print(f"MISSING  [{key}] {src.ocr_file}")
            failures += 1
            continue
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if src.sha256 and sha != src.sha256:
            print(f"SHA DIFF [{key}] {sha} (recorded {src.sha256})")
            failures += 1
        else:
            print(f"file ok  [{key}] sha256 {sha}{'' if src.sha256 else ' (none recorded)'}")
        cache[key] = _alnum(raw.decode("utf-8", errors="replace"))

    for g, d in P.GROUPS.items():
        for k, items in d.items():
            for it in items:
                if isinstance(it, P.Placeholder):
                    print(f"PLACEHOLDER {g}/{k}")
                    continue
                for label, entry in [("de", it), *[(v.edition, v) for v in it.versions]]:
                    if entry.source.key not in cache:
                        continue
                    hay, lines = cache[entry.source.key]
                    needle, _ = _alnum(entry.as_ocr())
                    at = hay.find(needle)
                    if at < 0:
                        print(f"NOT FOUND {g}/{k} ({label}): {entry.text[:60]!r}")
                        failures += 1
                    else:
                        n = hay.count(needle)
                        print(f"found    {g}/{k} ({label}) line {lines[at]} ({n}x) "
                              f"[{entry.location}]: {entry.text[:50]!r}")
    missing = P.missing_editions(P.EDITIONS)
    if missing:
        print(f"versions not yet supplied: {len(missing)} "
              f"(se {sum(m[3] == 'se' for m in missing)}, rse {sum(m[3] == 'rse' for m in missing)})")
    print("FAILED" if failures else "all phrases found")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
