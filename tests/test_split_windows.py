# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""The split audit must retain distinct query, incident and side identities."""
from datetime import datetime, timedelta, timezone
from itertools import combinations, product
from random import Random

from evaluation import audit_splits as audit


def _rows():
    rng = Random(31)
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(60):
        t = origin + timedelta(minutes=rng.randrange(60))
        end = t + timedelta(minutes=rng.randrange(1, 15))
        # Use different UTC offsets so string order need not be instant order.
        tz = timezone(timedelta(hours=(-4, 2, 0)[i % 3]))
        row = dict(dataset="demo", system=str(i % 2), incident_id=str(i),
                   start=t.astimezone(tz).isoformat(), end=end.astimezone(tz).isoformat())
        rows.append(row)
    return rows


def _reference(left, right=None):
    left = {audit.incident_key(r): r for r in left}
    if right is None:
        pairs = combinations(left.items(), 2)
    else:
        right = {audit.incident_key(r): r for r in right}
        pairs = product(left.items(), right.items())
    found = []
    for (ak, a), (bk, b) in pairs:
        if ak != bk and ak[:2] == bk[:2]:
            lo = max(audit.instant(a["start"]), audit.instant(b["start"]))
            hi = min(audit.instant(a["end"]), audit.instant(b["end"]))
            if hi > lo:
                found.append(dict(left=list(ak), right=list(bk), overlap_seconds=(hi-lo).total_seconds()))
    return sorted(found, key=audit.canonical)


def test_within_and_cross_split_window_reports_match_pairwise_reference():
    rows = _rows()
    rows.append(dict(rows[0], incident_id="empty", end=rows[0]["start"]))
    for order in (rows, rows[::-1]):
        left = order[:40] + order[:12]  # several queries for one incident count once
        for right in (None, [], order[15:], order):
            assert audit.overlap_windows(left, right) == _reference(left, right)
