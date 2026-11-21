"""Run-2 instructions: Freud's German, phrase by phrase, each with its source.

Every instruction a run-2 model receives about what it is or does is built here, and
only from `Phrase` objects. A `Phrase` is a run of Freud's words copied from the
edition named in its `source`; nothing is paraphrased, translated or connected with
words of ours. Phrases of one instruction are joined by a newline and nothing else.

The three agencies are never named: no phrase contains "Ich", "Es", "Über-Ich" (as
nouns) or "Id", "Ego", "Superego" (`NAMES` below; tests/test_run2.py checks it).

An entry whose German text is not yet to hand is a `Placeholder` that says exactly
which passage is needed. A live run refuses to send a placeholder to a model
(`instruction(..., allow_placeholder=False)`).

Transcription. The texts are uncorrected OCR of first editions, in their own
orthography (1900: "Werthigkeiten", "concreten"). A phrase is copied with line-break
hyphenation joined, letter-spaced emphasis closed up and stray OCR marks dropped. A
word the OCR misread is corrected only where the German leaves no doubt, and the
correction is listed on the phrase (`ocr_fixes`) and in the sources table; none has
been checked against a page image. `tools/verify_run2_sources.py` checks each phrase,
with its corrections undone, against the OCR file, comparing letters and digits only.

`run2/SOURCES.md` is generated from this module (`python tools/verify_run2_sources.py
--write-table`); edit here, not there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Union


@dataclass(frozen=True)
class Source:
    key: str
    work: str
    edition: str
    ocr_file: str      # the owner's file name in ResearchBrain/Sources (Drive)
    sha256: str        # of the OCR file the phrases were copied from ("" = not recorded)


ICH_ES = Source(
    key="ich-es-1923",
    work="Das Ich und das Es",
    edition="Internationaler Psychoanalytischer Verlag, 1923 "
            "(first edition; archive.org item Freud_1923_Das_Ich_und_das_Es_k)",
    ocr_file="Freud - 1923 - Das Ich und das Es (DE) -ocr.txt",
    sha256="968fcdbc6786b1a252b925895d56e72c3bb268565d177c742c90d91889dc367b",
)
VERDRAENGUNG = Source(
    key="verdraengung-1915",
    work="Die Verdrängung",
    edition="Internationale Zeitschrift für ärztliche Psychoanalyse, Bd. III (1915), "
            "pp. 129-138 (first publication; archive.org Z_III_1915_3.pdf)",
    ocr_file="Freud - 1915 - Die Verdrängung (DE) -ocr.txt",
    sha256="9d04f4bdd5d31901dcb90c209e1e02753137f1ca432355d080b058d5d9b8af8a",
)
HSA = Source(
    key="hsa-1926",
    work="Hemmung, Symptom und Angst",
    edition="Internationaler Psychoanalytischer Verlag, 1926 "
            "(first edition; archive.org item Freud_1926_Hemmung_Symptom_und_Angst_k)",
    ocr_file="Freud - 1926 - Hemmung, Symptom und Angst (DE) -ocr.txt",
    sha256="0d2347f2e342e7293b76ebb09b8c3f3d4dc64752371df93a1010dc28ddc80d5c",
)
TRAUMDEUTUNG = Source(
    key="traumdeutung-1900",
    work="Die Traumdeutung",
    edition="Leipzig und Wien: Franz Deuticke, 1900 (first edition; scan from the "
            "International Psychoanalytic University Berlin collection)",
    ocr_file="Freud - 1900 - Die Traumdeutung (DE) -ocr.txt",
    sha256="f763aebb0d7bc6966841dfccbae8814518d7f7878b3e33ae73f64a49de9e32ff",
)
SOURCES = {s.key: s for s in (ICH_ES, VERDRAENGUNG, HSA, TRAUMDEUTUNG)}


# Editions an instruction can carry. "de" is the phrase itself; the others are
# translations of the same words, held on the phrase as `Version`s.
EDITIONS = ("de", "se", "rse")
EDITION_NAMES = {"de": "German first edition",
                 "se": "Standard Edition (Strachey)",
                 "rse": "Revised Standard Edition (Solms)"}


@dataclass(frozen=True)
class Version:
    """The same passage in a translation, with its own source and page."""
    edition: str       # "se" or "rse"
    text: str
    source: Source
    location: str
    ocr_fixes: tuple[tuple[str, str], ...] = ()

    def as_ocr(self) -> str:
        return _undo(self.text, self.ocr_fixes)


def _undo(text: str, fixes) -> str:
    out = text
    for ocr, sent in fixes:
        if sent not in out:
            raise ValueError(f"correction {sent!r} not in phrase {text[:40]!r}")
        out = out.replace(sent, ocr, 1)
    return out


@dataclass(frozen=True)
class Phrase:
    text: str
    source: Source
    location: str      # chapter and page of the edition named in `source`
    # OCR misreadings corrected in `text`, as (OCR reading, word as sent). Each is a
    # correction from the German alone, not checked against the page image. The
    # verifier applies them in reverse, so it still checks the phrase against the file.
    ocr_fixes: tuple[tuple[str, str], ...] = ()
    # The same words in the SE and RSE, once supplied.
    versions: tuple[Version, ...] = ()

    def as_ocr(self) -> str:
        """`text` with each correction undone: what the OCR file should contain."""
        return _undo(self.text, self.ocr_fixes)

    def in_edition(self, edition: str) -> Optional[str]:
        if edition == "de":
            return self.text
        return next((v.text for v in self.versions if v.edition == edition), None)


@dataclass(frozen=True)
class Placeholder:
    needed: str        # exactly which passage, in which work and section

    @property
    def text(self) -> str:
        return f"[PLACEHOLDER - no instruction yet. Needed: {self.needed}]"


Item = Union[Phrase, Placeholder]


# -- The three agencies ---------------------------------------------------------------

AGENCY: dict[str, tuple[Item, ...]] = {
    # das Es
    "id": (
        Phrase("welches die Leidenschaften enthält",
               ICH_ES, "II. Das Ich und das Es, pp. 26-27"),
        Phrase("ist ganz amoralisch",
               ICH_ES, "V. Die Abhängigkeiten des Ichs, pp. 69-70"),
        Phrase("erwehrt sich ihrer, vom Lustprinzip d. h. der Unlustwahrnehmung geleitet, "
               "auf verschiedenen Wegen. Zunächst durch möglichst beschleunigte "
               "Nachgiebigkeit gegen die Forderungen der nicht desexualisierten Libido, "
               "also durch Ringen nach Befriedigung der direkt sexuellen Strebungen.",
               ICH_ES, "IV. Die beiden Triebarten, p. 59"),
        Phrase("kann nicht sagen, was es will",
               ICH_ES, "V. Die Abhängigkeiten des Ichs, p. 77"),
    ),
    # das Ich
    "ego": (
        Phrase("repräsentiert, was man Vernunft und Besonnenheit nennen kann",
               ICH_ES, "II. Das Ich und das Es, pp. 26-27"),
        Phrase("ist bestrebt, das Realitätsprinzip an die Stelle des Lustprinzips zu setzen",
               ICH_ES, "II. Das Ich und das Es, pp. 26-27"),
        Phrase("kraft seiner Beziehung zum Wahrnehmungssystem stellt es die zeitliche "
               "Anordnung der seelischen Vorgänge her und unterzieht dieselben der "
               "Realitätsprüfung. Durch die Einschaltung der Denkvorgänge erzielt es einen "
               "Aufschub der motorischen Entladungen und beherrscht die Zugänge zur "
               "Motilität.",
               ICH_ES, "V. Die Abhängigkeiten des Ichs, p. 72"),
    ),
    # das Über-Ich
    "superego": (
        Phrase("So (wie der Vater) sollst du sein",
               ICH_ES, "III. Das Ich und das Über-Ich (Ich-Ideal), p. 40"),
        Phrase("So (wie der Vater) darfst du nicht sein d. h. nicht alles tun, was er tut; "
               "manches bleibt ihm vorbehalten.",
               ICH_ES, "III. Das Ich und das Über-Ich (Ich-Ideal), p. 40"),
        Phrase("den zwangsartigen Charakter, der sich als kategorischer Imperativ äußert",
               ICH_ES, "III. Das Ich und das Über-Ich (Ich-Ideal), p. 41"),
        Phrase("üben jetzt als Gewissen die moralische Zensur aus",
               ICH_ES, "III. Das Ich und das Über-Ich (Ich-Ideal), p. 44"),
        Phrase("Schon die gemeine, normale Moral hat den Charakter des hart "
               "Einschränkenden, grausam Verbietenden.",
               ICH_ES, "V. Die Abhängigkeiten des Ichs, p. 71"),
    ),
}

# -- The defenses (keys are core.defense_mechanisms.DefenseMechanism values) ------------

DEFENSE: dict[str, tuple[Item, ...]] = {
    "repression": (
        Phrase("Wesen nur in der Abweisung und Fernhaltung vom Bewußten besteht",
               VERDRAENGUNG, "p. 130"),
        Phrase("der Vorstellungsinhalt wird abgewiesen und der Affekt zum Verschwinden "
               "gebracht",
               VERDRAENGUNG, "p. 137"),
    ),
    "displacement": (
        Phrase("Die Ersatzbildung des Vorstellungsanteils hat sich auf dem Wege der "
               "Verschiebung längs eines in bestimmter Weise determinierten "
               "Zusammenhanges hergestellt.",
               VERDRAENGUNG, "p. 136"),
        Phrase("die abgewiesene Vorstellung ersetzt sich durch Verschiebungsersatz, oft "
               "durch Verschiebung auf Kleinstes, Indifferentes.",
               VERDRAENGUNG, "p. 137"),
    ),
    "reaction_formation": (
        Phrase("sich zu diesem Zwecke der Reaktionsbildung durch Verstärkung eines "
               "Gegensatzes bedient",
               VERDRAENGUNG, "p. 137"),
        Phrase("durch Verstärkung jener Einstellung, welche der zu verdrängenden "
               "Triebrichtung gegensätzlich ist",
               HSA, "XI, a) Widerstand und Gegenbesetzung, p. 113"),
    ),
}

# -- The dream-work ---------------------------------------------------------------------
# Section letters and pages are those of the first edition (1900), ch. VI.

_TD = "VI. Die Traumarbeit"

DREAM: dict[str, tuple[Item, ...]] = {
    # Step 2 is algorithmic (embedding centroid); no model receives this. It is listed
    # so the sources table covers all four.
    "condensation": (
        Phrase("dass hier eine grossartige Verdichtungsarbeit geleistet wurde",
               TRAUMDEUTUNG, f"{_TD}, a) Die Verdichtungsarbeit, p. 191"),
        Phrase("Der Traum ist knapp, armselig, lakonisch im Vergleich zu dem Umfang und "
               "zur Reichhaltigkeit der Traumgedanken.",
               TRAUMDEUTUNG, f"{_TD}, a) Die Verdichtungsarbeit, p. 191",
               ocr_fixes=(("Ileichhaltigkeit", "Reichhaltigkeit"),)),
    ),
    "displacement": (
        Phrase("bei der Traumarbeit eine psychische Macht sich äussert, die einerseits die "
               "psychisch hochwerthigen Elemente ihrer Intensität entkleidet, und "
               "andererseits auf dem Wege der Ueberdeterminirung aus minderwerthigen neue "
               "Werthigkeiten schafft, die dann in den Trauminhalt gelangen.",
               TRAUMDEUTUNG, f"{_TD}, b) Die Verschiebungsarbeit, p. 211",
               ocr_fixes=(("anf dem", "auf dem"), ("mindcrwcrthigen", "minderwerthigen"))),
        Phrase("eine Uebertragung und Verschiebung der psychischen Intensitäten der "
               "einzelnen Elemente",
               TRAUMDEUTUNG, f"{_TD}, b) Die Verschiebungsarbeit, p. 211",
               ocr_fixes=(("Inteusitüten", "Intensitäten"),)),
    ),
    "representability": (
        Phrase("Die Verschiebung erfolgt in der Regel nach der Richtung, dass ein farbloser "
               "und abstracter Ausdruck des Traumgedankens gegen einen bildlichen und "
               "concreten eingetauscht wird.",
               TRAUMDEUTUNG, f"{_TD}, d) Die Rücksicht auf Darstellbarkeit, p. 230"),
        Phrase("Das Bildliche ist für den Traum darstellungsfähig",
               TRAUMDEUTUNG, f"{_TD}, d) Die Rücksicht auf Darstellbarkeit, p. 230",
               ocr_fixes=(("darste11ungsfähig", "darstellungsfähig"),)),
    ),
    "secondary_revision": (
        Phrase("mit ihren Fetzen und Flicken stopft sie die Lücken im Aufbau des Traumes.",
               TRAUMDEUTUNG, f"{_TD}, h) Die secundäre Bearbeitung, p. 287"),
        Phrase("Die Folge ihrer Bemühung ist, dass der Traum den Anschein der Absurdität "
               "und Zusammenhanglosigkeit verliert und sich dem Vorbilde eines "
               "verständlichen Erlebnisses annähert.",
               TRAUMDEUTUNG, f"{_TD}, h) Die secundäre Bearbeitung, p. 287",
               ocr_fixes=(("2usammenhanglosigkeit", "Zusammenhanglosigkeit"),)),
    ),
}

GROUPS = {"agency": AGENCY, "defense": DEFENSE, "dream": DREAM}

# Nouns that must not occur in an agency instruction. Case-sensitive: the pronouns
# "ich" and "es" are ordinary German and are allowed in lower case only, so no phrase
# may begin a sentence with "Es".
NAMES = re.compile(r"\b(Ich|Ichs|Es|Id|Ego|Superego)\b|Über-?\s?Ich|Ueber-?Ich|Ich-?[Ii]deal|Ideal-Ich")


# The same rule for the English versions (case-insensitive).
NAMES_EN = re.compile(r"(?i)\b(ego|id|super-?\s?ego|ego-?\s?ideal|ideal\s+ego)\b")


class PlaceholderInstruction(RuntimeError):
    pass


class MissingEdition(RuntimeError):
    pass


# Which editions instructions carry, and whether a missing version may be skipped.
# Set once per run from SETTINGS.json `instructions` (journal_day.py).
_in_use: tuple[str, ...] = EDITIONS
_allow_missing: bool = False


def use_editions(editions, *, allow_missing: bool = False) -> None:
    global _in_use, _allow_missing
    bad = [e for e in editions if e not in EDITIONS]
    if bad or "de" not in editions:
        raise ValueError(f"editions must include 'de' and come from {EDITIONS}: {editions!r}")
    _in_use = tuple(e for e in EDITIONS if e in editions)
    _allow_missing = allow_missing


def editions_in_use() -> tuple[str, ...]:
    return _in_use


def missing_editions(editions=None) -> list[tuple[str, str, int, str]]:
    """(group, key, phrase index, edition) for every version not yet supplied."""
    editions = editions or _in_use
    out = []
    for g, d in GROUPS.items():
        for k, items in d.items():
            for i, it in enumerate(items):
                if isinstance(it, Phrase):
                    out += [(g, k, i, e) for e in editions if it.in_edition(e) is None]
    return out


def is_placeholder(group: str, key: str) -> bool:
    return any(isinstance(i, Placeholder) for i in GROUPS[group][key])


def placeholders() -> list[tuple[str, str]]:
    return [(g, k) for g, d in GROUPS.items() for k in d if is_placeholder(g, k)]


def instruction(group: str, key: str, *, allow_placeholder: bool = False) -> str:
    """The instruction text, nothing added: one line per phrase per edition in use.

    Each German phrase is followed by its SE and then its RSE version (when those
    editions are in use). A version not yet supplied raises MissingEdition, unless
    the run allowed missing versions (`use_editions(..., allow_missing=True)`, mock
    only), in which case it is left out.
    """
    items = GROUPS[group][key]
    if not allow_placeholder and is_placeholder(group, key):
        raise PlaceholderInstruction(
            f"{group}/{key} has no German text yet: {items[0].text}")
    lines = []
    for it in items:
        if not isinstance(it, Phrase):
            lines.append(it.text)
            continue
        for e in _in_use:
            text = it.in_edition(e)
            if text is None:
                if not _allow_missing:
                    raise MissingEdition(f"{group}/{key}: no {EDITION_NAMES[e]} version of "
                                         f"{it.text[:50]!r} ({it.location})")
                continue
            lines.append(text)
    return "\n".join(lines)


def sources_table() -> str:
    """Markdown table: one row per phrase, with work and location."""
    rows = ["| instruction | phrase (as sent) | work | location |", "|---|---|---|---|"]
    for g, d in GROUPS.items():
        for k, items in d.items():
            for it in items:
                if isinstance(it, Phrase):
                    fixes = "".join(f" (OCR reads \"{o}\" for \"{w}\"; corrected, "
                                    "not checked against the page image)"
                                    for o, w in it.ocr_fixes)
                    rows.append(f"| {g}/{k} | {it.text}{fixes} | {it.source.work} "
                                f"[{it.source.key}] | {it.location} |")
                    for e in EDITIONS[1:]:
                        v = next((v for v in it.versions if v.edition == e), None)
                        if v is None:
                            rows.append(f"| {g}/{k} ({e}) | NEEDED | {EDITION_NAMES[e]} | "
                                        f"the passage matching {it.source.work}, {it.location} |")
                        else:
                            vf = "".join(f" (OCR reads \"{o}\" for \"{w}\"; corrected, "
                                         "not checked against the page image)"
                                         for o, w in v.ocr_fixes)
                            rows.append(f"| {g}/{k} ({e}) | {v.text}{vf} | {v.source.work} "
                                        f"[{v.source.key}] | {v.location} |")
                else:
                    rows.append(f"| {g}/{k} | PLACEHOLDER | (needed) | {it.needed} |")
    return "\n".join(rows) + "\n"
