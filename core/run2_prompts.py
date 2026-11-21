"""Run-2 instructions: Freud's German, phrase by phrase, each with its source.

Every instruction a run-2 model receives about what it is or does is built here, and
only from `Phrase` objects. A `Phrase` is a run of Freud's words copied from the
edition named in its `source`; nothing is paraphrased, translated or connected with
words of ours. Phrases of one instruction are joined by a newline and nothing else.

The three agencies are never named: no phrase contains "Ich", "Es", "Über-Ich" (as
nouns) or "Id", "Ego", "Superego" (`NAMES` below; tests/test_run2.py checks it).

Where the German text was not available when this was built, the entry is a
`Placeholder` that says exactly which passage is needed. A live run refuses to send a
placeholder to a model (`instruction(..., allow_placeholder=False)`).

Transcription. The texts are uncorrected OCR of first editions. A phrase is copied
with line-break hyphenation joined, letter-spaced emphasis closed up and stray OCR
marks dropped; no letter of a word is changed. `tools/verify_run2_sources.py` checks
each phrase against the OCR file, comparing letters and digits only.

`run2/SOURCES.md` is generated from this module (`python tools/verify_run2_sources.py
--write-table`); edit here, not there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union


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
SOURCES = {s.key: s for s in (ICH_ES, VERDRAENGUNG, HSA)}


@dataclass(frozen=True)
class Phrase:
    text: str
    source: Source
    location: str      # chapter and page of the edition named in `source`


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
# Die Traumdeutung was not available in German where this was built (not in the
# owner's Sources folder; the build machine had no web access). Section letters are
# those of chapter VI, "Die Traumarbeit", in the editions from 1914 on.

_TD = "Die Traumdeutung, ch. VI Die Traumarbeit"

DREAM: dict[str, tuple[Item, ...]] = {
    # Step 2 is algorithmic (embedding centroid); no model receives this. It is listed
    # so the sources table is complete once the passage is supplied.
    "condensation": (
        Placeholder(f"{_TD}, section A Die Verdichtungsarbeit: Freud's statement of what "
                    "Verdichtung is and does (the opening comparison of Trauminhalt and "
                    "Traumgedanken: the dream is knapp, armselig, lakonisch against the "
                    "extent of the dream-thoughts)."),
    ),
    "displacement": (
        Placeholder(f"{_TD}, section B Die Verschiebungsarbeit: the sentence(s) stating "
                    "that in the dream-work a psychische Macht strips the psychically "
                    "valuable elements of their intensity and, by way of Überdeterminierung, "
                    "makes new values out of elements of low value (Übertragung und "
                    "Verschiebung der psychischen Intensitäten)."),
    ),
    "representability": (
        Placeholder(f"{_TD}, section D Die Rücksicht auf Darstellbarkeit: the sentence(s) "
                    "stating that the displacement runs toward exchanging a colourless, "
                    "abstract expression of the dream-thought for a pictorial, concrete one "
                    "(ein bildlicher und konkreter Ausdruck), and why that serves the dream."),
    ),
    "secondary_revision": (
        Placeholder(f"{_TD}, section I Die sekundäre Bearbeitung (section H in editions "
                    "before 1914): the sentence(s) stating what this function does to the "
                    "dream content (fills the gaps with its Flicken und Fetzen, so that the "
                    "dream loses the appearance of absurdity and incoherence and approaches "
                    "the pattern of an intelligible experience)."),
    ),
}

GROUPS = {"agency": AGENCY, "defense": DEFENSE, "dream": DREAM}

# Nouns that must not occur in an agency instruction. Case-sensitive: the pronouns
# "ich" and "es" are ordinary German and are allowed in lower case only, so no phrase
# may begin a sentence with "Es".
NAMES = re.compile(r"\b(Ich|Ichs|Es|Id|Ego|Superego)\b|Über-?\s?Ich|Ueber-?Ich|Ich-?[Ii]deal|Ideal-Ich")


class PlaceholderInstruction(RuntimeError):
    pass


def is_placeholder(group: str, key: str) -> bool:
    return any(isinstance(i, Placeholder) for i in GROUPS[group][key])


def placeholders() -> list[tuple[str, str]]:
    return [(g, k) for g, d in GROUPS.items() for k in d if is_placeholder(g, k)]


def instruction(group: str, key: str, *, allow_placeholder: bool = False) -> str:
    """The instruction text: the entry's phrases, one per line, nothing added."""
    items = GROUPS[group][key]
    if not allow_placeholder and is_placeholder(group, key):
        raise PlaceholderInstruction(
            f"{group}/{key} has no German text yet: {items[0].text}")
    return "\n".join(i.text for i in items)


def sources_table() -> str:
    """Markdown table: one row per phrase, with work and location."""
    rows = ["| instruction | phrase (as sent) | work | location |", "|---|---|---|---|"]
    for g, d in GROUPS.items():
        for k, items in d.items():
            for it in items:
                if isinstance(it, Phrase):
                    rows.append(f"| {g}/{k} | {it.text} | {it.source.work} "
                                f"[{it.source.key}] | {it.location} |")
                else:
                    rows.append(f"| {g}/{k} | PLACEHOLDER | (needed) | {it.needed} |")
    return "\n".join(rows) + "\n"
