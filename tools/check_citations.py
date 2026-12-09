#!/usr/bin/env python3
"""Check the repo's citation rule: every arXiv ID cited in a .md file resolves.

The rule (README, Conventions): a paper cited in a document should have an entry in
ML-NEW-TECH.md, and its ID should appear in a data/ snapshot. This script reports the
IDs that break either half, grouped by the kind of document that cites them, because
the four kinds are not judged the same way:

  engine documents   the eight blueprint docs plus README. These are the citations
                     Part 13 exists to back, so a gap here is a real gap and the
                     script exits non-zero for it.
  ML-NEW-TECH.md     the entry source itself. A gap here is a cross-reference with no
                     entry behind it, which is also a real gap.
  PRISM              a different engine and a different paper map. Its picks are not
                     claims the digest backs, so its gaps are reported, not counted
                     against the engine.
  classified/        a generated bucket list over the snapshots. It holds ~1,200 picks
                     by design, most of them never cited by any document, so its gaps
                     are reported as a count.

An ID cited by more than one group is listed once, under the first group that cites it.

Two caveats are deliberate, because both would otherwise produce false alarms.

  "Has an entry" means the ID appears in ML-NEW-TECH.md at all, not that it has a
  table row of its own. The digest cross-references some papers to an earlier part
  instead of repeating the row (Part 14 points at Parts 3, 5 and 7), and those are
  entries too.

    An ID missing from data/ is a prompt to check, not proof of a broken citation. README's
  conventions split that list into the two by-design cases (outside every window; dropped at fetch
  because the ID was already cited) and the one real case (first cited after the snapshot ran), with
  the counts as of 2026-12-09. Part 11's window notes record the IDs merged back so far.

Usage:
  python3 tools/check_citations.py            # exit 1 if an engine doc or the digest fails
  python3 tools/check_citations.py --all      # exit 1 if any group fails
  python3 tools/check_citations.py --verbose  # name the citing file and line of every failure
"""
import glob
import json
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIGEST = "ML-NEW-TECH.md"
PRISM = "PRISM_2026_PAPER_MAP.md"

GROUPS = ("engine documents", DIGEST, PRISM, "classified/")
HARD = ("engine documents", DIGEST)

# New-style arXiv IDs only (YYMM.NNNN or YYMM.NNNNN). No old-style archive/NNNNNNN
# IDs are cited in this repo; a pattern for them would only add false positives on
# file paths and dates.
ID_RE = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?![\d.])")
VERSION_RE = re.compile(r"v\d+$")

# graphify-out/ holds generated graph reports, not citations the repo makes.
SKIP_DIRS = {".git", "graphify-out", "node_modules"}

SOFT_EXAMPLES = 5


def group_of(rel):
    if rel == DIGEST:
        return DIGEST
    if rel == PRISM:
        return PRISM
    if rel.startswith("classified" + os.sep):
        return "classified/"
    return "engine documents"


def md_files():
    """Every .md file in the repo, relative to the root, skipping generated trees."""
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name.endswith(".md"):
                found.append(os.path.relpath(os.path.join(dirpath, name), ROOT))
    return found


def citations(rel):
    """{arxiv_id: [line numbers]} for one file."""
    found = {}
    with open(os.path.join(ROOT, rel), encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            for arxiv_id in ID_RE.findall(line):
                found.setdefault(arxiv_id, []).append(number)
    return found


def snapshot_ids():
    """Union of every id in data/*.json, with any vN suffix removed."""
    ids = set()
    paths = sorted(glob.glob(os.path.join(ROOT, "data", "*.json")))
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            entries = json.load(handle)
        for entry in entries:
            value = entry.get("id") if isinstance(entry, dict) else None
            if value:
                ids.add(VERSION_RE.sub("", value))
    return ids, paths


def who(arxiv_id, where, verbose):
    files = sorted(where[arxiv_id])
    if verbose:
        return "; ".join(
            "%s:%s" % (f, ",".join(str(n) for n in where[arxiv_id][f][:4])) for f in files
        )
    if len(files) > 3:
        return "%s, +%d more" % (", ".join(files[:3]), len(files) - 3)
    return ", ".join(files)


def main(argv):
    everything = "--all" in argv
    verbose = "--verbose" in argv

    where = {}          # id -> {file: [lines]}
    per_group = {}      # group -> set(ids)
    files = md_files()
    for rel in files:
        for arxiv_id, lines in citations(rel).items():
            where.setdefault(arxiv_id, {})[rel] = lines
            per_group.setdefault(group_of(rel), set()).add(arxiv_id)

    digest_ids = set(citations(DIGEST))
    covered, snapshots = snapshot_ids()

    rows = []
    for group in GROUPS:
        ids = per_group.get(group, set())
        if ids:
            rows.append((group,
                         len([f for f in files if group_of(f) == group]),
                         len(ids),
                         sorted(ids - digest_ids),
                         sorted(ids - covered)))

    print("Scanned %d .md files: %d distinct arXiv IDs cited." % (len(files), len(where)))
    print("%s carries %d IDs; %d snapshot(s) in data/ carry %d."
          % (DIGEST, len(digest_ids), len(snapshots), len(covered)))
    print()
    print("%-24s %6s %6s %9s %8s" % ("group", "files", "IDs", "no entry", "no snap"))
    for group, count, ids, no_digest, no_snap in rows:
        print("%-24s %6d %6d %9d %8d" % (group, count, ids, len(no_digest), len(no_snap)))
    print()

    for label, index in (("no entry in " + DIGEST, 3), ("in no data/ snapshot", 4)):
        seen = set()
        for row in rows:
            group, failing = row[0], row[index]
            fresh = [i for i in failing if i not in seen]
            if not fresh:
                continue
            seen.update(fresh)
            hard = group in HARD or everything
            print("%s: %d %s" % (group[0].upper() + group[1:], len(fresh), label))
            if index == 3:
                shown = fresh if hard else fresh[:SOFT_EXAMPLES]
                for arxiv_id in shown:
                    print("  %s  cited in: %s" % (arxiv_id, who(arxiv_id, where, verbose)))
            else:
                shown = fresh if hard else fresh[:SOFT_EXAMPLES]
                print(textwrap.fill(", ".join(shown), width=100,
                                    initial_indent="  ", subsequent_indent="  "))
            if len(shown) < len(fresh):
                print("  ... %d more (--all lists them)" % (len(fresh) - len(shown)))
            print()

    failed_hard = [r[0] for r in rows if r[0] in HARD and (r[3] or r[4])]
    failed_soft = [r[0] for r in rows if r[0] not in HARD and (r[3] or r[4])]

    if failed_hard:
        print("FAIL: %s." % ", ".join(failed_hard))
        return 1
    if everything and failed_soft:
        print("FAIL (--all): %s." % ", ".join(failed_soft))
        return 1
    print("PASS: every cited ID in the engine documents and the digest has an entry and a snapshot.")
    if failed_soft:
        print("Noted, not counted: %s." % ", ".join(failed_soft))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
