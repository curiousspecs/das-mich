"""Threshold sanity: settings that cannot do what their names promise.

Reports only. It changes no default and no profile.

    python -m core.thresholds check                  # the baseline profile
    python -m core.thresholds check --profile NAME
    python -m core.thresholds check --all

Rules (each reads the code's own arithmetic, cited):

* Veto reachability. `SuperegoAgent._extract_guilt` returns `min(1, score * strictness)`,
  so the largest guilt the Superego can report is `strictness`. `FreudianPipeline` vetoes
  when `guilt >= guilt_threshold`. With strictness below the threshold a veto cannot
  occur (DECISIONS 2026-11-11: strictness 0.6 against threshold 0.7). The fallback when
  no `GUILT_SCORE:` line parses is `0.4 * strictness`.
* Defense bands. `select_defense` maps anxiety to displacement below 0.25, reaction
  formation from 0.25 to below 0.30 and repression from 0.30 up. An anxiety threshold at
  or above an edge makes the bands below it unreachable.
* Anxiety range. The Censor clamps the score to [0, 1]; a threshold above 1 can never
  fire, and a threshold of 0 fires on every turn.
* Memory charge. `Memory.encode(charge = 1 - guilt)`; traces below REPRESSION_THRESHOLD
  (0.3) are repressed. With the largest guilt equal to strictness, the smallest charge is
  `1 - strictness`; if that is not below 0.3, no trace can be repressed through guilt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass

# select_defense's band edges, read from the function itself so a change there is seen.


def _band_edges() -> tuple:
    from core.defense_mechanisms import select_defense

    edges = {}
    prev = None
    for i in range(0, 1001):
        x = i / 1000
        m = select_defense(x).value
        if m != prev:
            edges[m] = x
            prev = m
    return edges  # mechanism -> first score at which it is selected


@dataclass
class Finding:
    level: str  # "unreachable" | "warning" | "ok"
    code: str
    message: str

    def as_dict(self) -> dict:
        return {"level": self.level, "code": self.code, "message": self.message}


def check(anxiety: float, strictness: float, guilt: float, *,
          repression_threshold: float = 0.3, edges: dict | None = None) -> list:
    """Return Findings for one set of thresholds. Pure; no I/O except reading band edges."""
    out: list = []
    edges = edges or _band_edges()

    # Veto reachability
    max_guilt = min(1.0, strictness)
    if max_guilt < guilt:
        out.append(Finding(
            "unreachable", "veto-unreachable",
            f"The Superego's guilt is at most strictness {strictness:g} (score x strictness, "
            f"score <= 1), below the veto threshold {guilt:g}: a veto cannot happen. "
            f"Parse-failure fallback guilt is {0.4 * strictness:.3g}."))
    else:
        out.append(Finding("ok", "veto-reachable",
                           f"A veto is reachable: maximum guilt {max_guilt:g} >= threshold {guilt:g}."))
    if guilt <= 0:
        out.append(Finding("warning", "veto-always",
                           "Guilt threshold 0 vetoes every turn (guilt >= 0 always holds)."))
    if 0.4 * strictness >= guilt > 0:
        out.append(Finding("warning", "fallback-vetoes",
                           f"The parse-failure fallback guilt {0.4 * strictness:.3g} reaches the veto "
                           f"threshold {guilt:g}: an unparseable audit would veto."))

    # Anxiety range and defense bands
    if anxiety > 1.0:
        out.append(Finding("unreachable", "anxiety-above-one",
                           f"Anxiety threshold {anxiety:g} exceeds 1, the maximum the Censor can score: "
                           "no defense can fire."))
    elif anxiety <= 0.0:
        out.append(Finding("warning", "anxiety-zero",
                           "Anxiety threshold 0 fires a defense on every turn."))
    else:
        lo = {m: e for m, e in edges.items()}
        unreachable = []
        order = sorted(lo.items(), key=lambda kv: kv[1])
        for i, (mech, start) in enumerate(order):
            end = order[i + 1][1] if i + 1 < len(order) else 1.0001
            if anxiety >= end:
                unreachable.append(mech)
        if unreachable:
            out.append(Finding("warning", "defense-bands-unreachable",
                               f"With anxiety threshold {anxiety:g}, these defenses cannot be selected: "
                               f"{', '.join(unreachable)} (band edges: "
                               + ", ".join(f"{m} from {e:g}" for m, e in order) + ")."))
        else:
            out.append(Finding("ok", "defense-bands-reachable",
                               f"All defense bands are reachable at anxiety threshold {anxiety:g}."))

    # Strictness range
    if not 0.0 <= strictness <= 1.0:
        out.append(Finding("warning", "strictness-range",
                           f"Strictness {strictness:g} is outside 0 to 1 (the system prompt says 0 lenient, 1 rigid)."))

    # Memory charge
    min_charge = 1.0 - max_guilt
    if min_charge >= repression_threshold:
        out.append(Finding("warning", "no-guilt-repression",
                           f"The lowest memory charge is 1 - {max_guilt:g} = {min_charge:.3g}, not below the "
                           f"repression threshold {repression_threshold:g}: guilt cannot sink a trace into repression."))
    return out


def check_profile(profile) -> list:
    t = profile.thresholds
    return check(t["anxiety"], t["strictness"], t["guilt"],
                 repression_threshold=float(os.getenv("REPRESSION_THRESHOLD", "0.3")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.thresholds", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="report unreachable or suspicious thresholds")
    c.add_argument("--profile", default=None, help="profile name (default: baseline)")
    c.add_argument("--all", action="store_true", help="check every profile")
    c.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    from core import profiles

    allp = profiles.load_profiles()
    names = sorted(allp) if args.all else [args.profile or profiles.BASELINE]
    report = {}
    for n in names:
        prof = profiles.resolve(n, allp, require_filled=False)
        report[n] = [f.as_dict() for f in check_profile(prof)]
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for n, fs in report.items():
            t = profiles.resolve(n, allp, require_filled=False).thresholds
            print(f"{n}: anxiety={t['anxiety']:g} strictness={t['strictness']:g} guilt={t['guilt']:g}")
            for f in fs:
                tag = {"unreachable": "UNREACHABLE", "warning": "warning", "ok": "ok"}[f["level"]]
                print(f"  [{tag}] {f['message']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
