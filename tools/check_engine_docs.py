#!/usr/bin/env python3
"""Lint the eight engineering docs for L/P drift and for section refs with no file.

The spec (`ENGINE_MASTER_SPEC.md` §1.2) allows exactly one structure to bias routing:
the deterministic logical cache `L`. The physical store `P` may react to residency;
`L` may not. Two kinds of wording break that rule, and both were found by hand once
already, which is why this script exists:

  residency bias     the router, routing or expert selection described as biased,
                     decided or steered by what happens to be resident. A cache that
                     does this cannot pass Gate B, so it is drift even when it reads
                     as a harmless optimisation.
  unattributed       a residency-reactive cache or eviction policy named without
  cache policy       saying whether it belongs to `L` or `P`. Unattributed is how the
                     old single-cache design creeps back in.

It also checks section references. A "§N" that does not name its file is ambiguous the
moment the section is moved or deleted: `LLM_ENGINE_MISSING_COMPONENTS_ANALYSIS.md`
lost §§1–§11 and its refs silently started pointing at nothing. So a reference counts
as resolved when it names a `.md` file, or "Part A"/"Part B" (defined in
`MASTER_LLM_ENGINE_BUILD.md`), or when the number is a heading in the same document.

Matching is paragraph-scoped, not line-scoped, and a paragraph that states the rejection
("cannot pass Gate B", "replaced with the `L`/`P` split", "must not") is not a finding.
That keeps the spec's own description of the wrong design from being reported as the
wrong design.

Usage: python3 tools/check_engine_docs.py
Exit code 0 when nothing is found, 1 otherwise.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOCS = (
    "ENGINE_MASTER_SPEC.md",
    "IMPLEMENTATION_RECOMMENDATION.md",
    "EXPERT_CACHE_V0_1.md",
    "LLM_ENGINE_COMPONENTS.md",
    "FRESH_LLM_ENGINE_ANALYSIS.md",
    "FRESH_LLM_ENGINE_GAPS.md",
    "LLM_ENGINE_MISSING_COMPONENTS_ANALYSIS.md",
    "MASTER_LLM_ENGINE_BUILD.md",
)

# Wording that puts residency on the routing path.
BIAS = (
    re.compile(r"\bbias(?:es|ed)?\s+(?:the\s+)?(?:router|routing|top-?k|expert selection)", re.I),
    re.compile(r"(?:router|routing|top-?k|expert selection)[^.]{0,40}\b(?:biased|driven|decided|steered)\b[^.]{0,40}resident", re.I),
    re.compile(r"favou?r(?:s|ing)?\s+(?:the\s+)?resident|resident[- ]favou?r(?:ing)?", re.I),
    re.compile(r"(?:decided|chosen|steered|selected)\s+by\s+(?:what\s+is\s+resident|what's\s+resident|residency)", re.I),
)

# A residency-reactive policy that does not say which structure it belongs to.
POLICY = (
    re.compile(r"residency[- ]aware\s+(?:sizing|selection|cache|eviction)", re.I),
    re.compile(r"cache policy\s+(?:conditioned|based)\s+on\s+(?:what\s+is\s+)?resident", re.I),
    re.compile(r"evict(?:ion)?[^.]{0,30}based on\s+(?:what\s+is\s+)?resident", re.I),
)

# Attributed to a structure, so not drift.
ATTRIBUTED = re.compile(r"`L`|`P`|\blogical (?:cache|store)\b|\bphysical (?:store|cache)\b", re.I)

# The paragraph rejects the design, so quoting it is correct.
EXEMPT = re.compile(
    r"\bnot\b|never|cannot|can't|without|instead|\bfail|wrong|rejected|must not|\bno\b"
    r"|replaced|replaces|\bstale\b|deleted|removed|obsolete|superseded|forbidden",
    re.I,
)

REF = re.compile(r"§§?\s?(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?")
NAMES_FILE = re.compile(r"[\w./-]+\.md\b|Part [AB]\b")
HEADING = re.compile(r"^#{2,4}\s+(\d+(?:\.\d+)?)[.\s]")


def paragraphs(lines):
    """(start_line, text) for each blank-line-separated block, keeping table rows separate."""
    block, start = [], None
    for number, line in enumerate(lines, 1):
        if line.startswith("|"):
            if block:
                yield start, " ".join(block)
                block, start = [], None
            yield number, line
            continue
        if line.strip():
            if start is None:
                start = number
            block.append(line.strip())
        elif block:
            yield start, " ".join(block)
            block, start = [], None
    if block:
        yield start, " ".join(block)


def own_sections(lines):
    found = set()
    for line in lines:
        match = HEADING.match(line)
        if match:
            found.add(match.group(1))
    return found


def check_doc(name):
    """Findings for one document: (line, kind, detail)."""
    with open(os.path.join(ROOT, name), encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    sections = own_sections(lines)
    findings = []

    for start, text in paragraphs(lines):
        if not EXEMPT.search(text):
            for pattern in BIAS:
                match = pattern.search(text)
                if match:
                    findings.append((start, "residency bias", match.group(0)))
                    break
            for pattern in POLICY:
                match = pattern.search(text)
                if match and not ATTRIBUTED.search(text):
                    findings.append((start, "unattributed cache policy", match.group(0)))
                    break

    for number, line in enumerate(lines, 1):
        if NAMES_FILE.search(line):
            continue
        for match in REF.finditer(line):
            numbers = [group for group in match.groups() if group]
            if any(value not in sections for value in numbers):
                findings.append((number, "section ref names no file", match.group(0)))

    return findings


def main():
    total = 0
    for name in DOCS:
        findings = sorted(set(check_doc(name)))
        total += len(findings)
        if not findings:
            print("%-42s clean" % name)
            continue
        print("%-42s %d finding(s)" % (name, len(findings)))
        for line, kind, detail in sorted(findings):
            print("  %s:%d  %s  [%s]" % (name, line, kind, detail.strip()))
    print()
    if total:
        print("%d finding(s)." % total)
        return 1
    print("All eight docs pass: no residency-biased routing, no unattributed cache policy, "
          "no section reference without a file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
