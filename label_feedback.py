#!/usr/bin/env python3
"""Label customer feedback with sentiment, topic and severity, then split the
high/critical rows from the rest.

Usage:
    python3 label_feedback.py [--input data/feedback.csv] [--outdir output]

The labeling is rule based (keyword matching), so it runs offline and is fully
deterministic. Each input row is enriched with three new columns:

    sentiment  -> positive | neutral | negative
    topic      -> the most relevant product area (billing, auth, outage, ...)
    severity   -> low | medium | high | critical

Outputs (written to --outdir):
    feedback_labeled.csv    every row with the three new columns
    feedback_priority.csv   only the high + critical rows (needs attention now)
    feedback_backlog.csv    the low + medium rows (the rest)
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Keyword dictionaries
# --------------------------------------------------------------------------- #
# Each entry maps a label to a list of lowercase keyword/phrase signals. Matching
# is done on word boundaries so "bill" does not fire on "billboard".

POSITIVE_SIGNALS = [
    "love", "great", "fantastic", "awesome", "thank you", "thanks", "kind",
    "snappier", "keep up", "wonderful", "excellent", "happy", "amazing",
    "brilliant", "appreciate", "well done",
]

NEGATIVE_SIGNALS = [
    "unacceptable", "disappointed", "frustrating", "frustrated", "panicking",
    "panic", "cancelling", "cancel", "crash", "crashes", "broken", "bug",
    "gone", "disappeared", "lost", "losing", "failing", "fails", "confusing",
    "confused", "gave up", "cannot", "can't", "unable", "over its limit",
    "too many", "not match", "wrong", "cuts off", "stuck", "outage", "down",
    "slow", "typo", "invalid", "problem", "serious",
]

# Topic detection. Order matters: the first topic whose signals match wins for
# ties handled by scoring below, but sensitive topics are checked explicitly.
TOPIC_SIGNALS = {
    "privacy-security": [
        "privacy", "another customer", "someone else", "personal data",
        "delete all of my", "gdpr", "data protection", "regulations",
        "invoices and email",
    ],
    "billing": [
        "charged", "charge", "refund", "invoice", "subscription", "payment",
        "pay", "billing", "annual plan", "monthly", "pricing", "plan include",
        "pro plan", "business plan",
    ],
    "auth-login": [
        "log in", "login", "logging me out", "logs me out", "invalid session",
        "session", "sign in", "signin",
    ],
    "data-loss": [
        "disappeared", "gone", "recover", "saved projects", "lost my",
        "days of work",
    ],
    "outage-reliability": [
        "outage", "down since", "third outage", "cannot log in at all",
        "keeps saying", "server", "downtime",
    ],
    "bug-crash": [
        "crash", "crashes", "bug", "resets", "cuts off", "typo", "recieve",
        "glitch", "not match", "do not match", "logging me out",
    ],
    "performance": [
        "slow", "takes about", "seconds to load", "snappier", "speed",
        "laggy", "performance",
    ],
    "feature-request": [
        "would love", "wish", "suggestion", "integration", "dark mode",
        "keyboard shortcut", "widget", "feature", "batch them", "export",
        "walkthrough would", "example payload",
    ],
    "usability-ux": [
        "confusing", "confused", "could not find", "gave up", "lost on how",
        "unclear", "a bit lost", "hard to",
    ],
    "docs": [
        "docs", "documentation", "api docs", "example", "walkthrough",
    ],
    "support": [
        "support ticket", "support agent", "nobody has replied", "response time",
        "ticket", "support", "agent rina",
    ],
    "notifications": [
        "notifications", "notification preferences", "email notifications",
    ],
    "onboarding": [
        "onboarding", "invite my teammates", "invite my team", "trial",
        "started the trial", "get my whole team set up",
    ],
}

# Severity signals. Critical > high > medium; anything else defaults to low.
CRITICAL_SIGNALS = [
    "privacy", "another customer", "personal data", "delete all of my",
    "over its limit", "charged twice", "board", "do not match",
    "cancelling", "moving to a competitor", "serious privacy",
    "trust these figures",
]

HIGH_SIGNALS = [
    "cannot log in", "can't log in", "disappeared", "gone", "days of work",
    "recover", "outage", "blocking my work", "crashes every time",
    "presentation in two hours", "fixed now", "immediately", "panicking",
    "failing when i try", "stuck on monthly",
]

MEDIUM_SIGNALS = [
    "disappointed", "nobody has replied", "response time", "slow", "confusing",
    "gave up", "too many", "logging me out", "resets", "cuts off",
    "delete all of my personal data",
]


def _compile(words: list[str]) -> list[re.Pattern]:
    """Compile keywords into regexes anchored at a word boundary.

    Anchoring the start with ``\\b`` stops a token from matching inside a larger
    word (e.g. "board" must not fire on "keyboard" or "onboarding") while still
    allowing trailing inflections ("charge" -> "charged"). Spaces in phrases are
    matched flexibly so line wrapping / double spaces do not break a match.
    """
    patterns = []
    for w in words:
        escaped = re.escape(w).replace(r"\ ", r"\s+")
        patterns.append(re.compile(r"\b" + escaped, re.IGNORECASE))
    return patterns


POSITIVE_RE = _compile(POSITIVE_SIGNALS)
NEGATIVE_RE = _compile(NEGATIVE_SIGNALS)
TOPIC_RE = {topic: _compile(words) for topic, words in TOPIC_SIGNALS.items()}
CRITICAL_RE = _compile(CRITICAL_SIGNALS)
HIGH_RE = _compile(HIGH_SIGNALS)
MEDIUM_RE = _compile(MEDIUM_SIGNALS)


def _count_hits(text: str, patterns: list[re.Pattern]) -> int:
    return sum(1 for p in patterns if p.search(text))


def classify_sentiment(text: str) -> str:
    pos = _count_hits(text, POSITIVE_RE)
    neg = _count_hits(text, NEGATIVE_RE)
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"


def classify_topic(text: str) -> str:
    best_topic = "general"
    best_score = 0
    for topic, patterns in TOPIC_RE.items():
        score = _count_hits(text, patterns)
        if score > best_score:
            best_score = score
            best_topic = topic
    return best_topic


def classify_severity(text: str, sentiment: str) -> str:
    if _count_hits(text, CRITICAL_RE):
        return "critical"
    if _count_hits(text, HIGH_RE):
        return "high"
    if _count_hits(text, MEDIUM_RE):
        return "medium"
    # A purely positive/neutral note with no problem signal is low severity.
    return "low"


def label_row(row: dict) -> dict:
    text = row.get("message", "") or ""
    sentiment = classify_sentiment(text)
    topic = classify_topic(text)
    severity = classify_severity(text, sentiment)
    labeled = dict(row)
    labeled["sentiment"] = sentiment
    labeled["topic"] = topic
    labeled["severity"] = severity
    return labeled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/feedback.csv",
                        help="path to the input CSV (default: data/feedback.csv)")
    parser.add_argument("--outdir", default="output",
                        help="directory for the output CSVs (default: output)")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    if not input_path.exists():
        print(f"error: input file not found: {input_path}", file=sys.stderr)
        return 1
    outdir.mkdir(parents=True, exist_ok=True)

    with input_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print("error: input CSV has no header row", file=sys.stderr)
            return 1
        rows = [label_row(r) for r in reader]
        fieldnames = list(reader.fieldnames) + ["sentiment", "topic", "severity"]

    priority = [r for r in rows if r["severity"] in ("high", "critical")]
    backlog = [r for r in rows if r["severity"] in ("low", "medium")]

    def write_csv(path: Path, data: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

    labeled_path = outdir / "feedback_labeled.csv"
    priority_path = outdir / "feedback_priority.csv"
    backlog_path = outdir / "feedback_backlog.csv"
    write_csv(labeled_path, rows)
    write_csv(priority_path, priority)
    write_csv(backlog_path, backlog)

    # ------------------------------------------------------------------ #
    # Console summary
    # ------------------------------------------------------------------ #
    def tally(key: str) -> dict:
        counts: dict[str, int] = {}
        for r in rows:
            counts[r[key]] = counts.get(r[key], 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    print(f"Read {len(rows)} rows from {input_path}\n")
    print("Sentiment:", tally("sentiment"))
    print("Severity: ", tally("severity"))
    print("Topics:   ", tally("topic"))
    print()
    print(f"  {len(priority)} high/critical rows -> {priority_path}")
    print(f"  {len(backlog)} low/medium rows    -> {backlog_path}")
    print(f"  {len(rows)} labeled rows        -> {labeled_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
