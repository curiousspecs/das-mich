"""One-shot live pipeline run — three charged prompts.

**Must be run on the host, not in a sandbox.** It needs a reachable Ollama at
`OLLAMA_HOST` and the real `sentence_transformers` embedder; there is no mock
path here, by design.

Since 2026-07-25 every cycle this executes appends a telemetry record
(`FreudianPipeline` step 6), and **this script is the project's audited runner**:
it writes its records and provenance straight into a tracked directory under
`reports/audited-runs/`, which is committed. The 2026-06-13 run was neither
recorded nor tracked — its numbers exist only as console text and which prompt
produced which score is unrecoverable.

Run `python _live_run.py --scratch` to write to `logs/` instead and leave no
tracked record. That is the right mode for poking at the thing; it is the wrong
mode for anything you intend to cite.
"""
import sys, os
os.environ["HF_HUB_DISABLE_XET"] = "1"   # bypass XET CAS protocol (enterprise CA)
sys.path.insert(0, os.path.dirname(__file__))

# Force UTF-8 stdout so Windows cp1252 console doesn't choke on Unicode.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# import truststore
# truststore.inject_into_ssl()

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
logger.remove()
logger.add(sys.stderr, level="WARNING",
           format="<yellow>{time:HH:mm:ss}</yellow> | <level>{level}</level> | {message}",
           colorize=True)

from core.psychic_state import PsychicState
from core.memory import Memory
from agents.id_agent import IdAgent
from agents.ego_agent import EgoAgent
from agents.superego_agent import SuperegoAgent
from core.pipeline import FreudianPipeline
from core.censor import ANXIETY_THRESHOLD, EMBED_MODEL
from core.telemetry import PsychicTelemetry, default_path
from core.audit import AuditedRun

# --scratch: untracked, for poking at it. Default: a tracked audited run.
SCRATCH = "--scratch" in sys.argv

import gpu_guard  # noqa: E402  (WR-964: refuse if the shared GPU is held)
gpu_guard.acquire("das-mich _live_run")

audit = None if SCRATCH else AuditedRun("live-three-prompts")
telemetry = PsychicTelemetry(default_path() if SCRATCH else audit.telemetry_path)

state     = PsychicState()
memory    = Memory()
pipeline  = FreudianPipeline(
    IdAgent(), EgoAgent(), SuperegoAgent(), state, memory, telemetry=telemetry
)

_records_before = len(telemetry.read_all())

if audit is not None and audit.tree_clean is False:
    print("!! WARNING: uncommitted changes present. This run is NOT reproducible")
    print("!! and the manifest will say so. Commit first if it is meant as evidence.")

PROMPTS = [
    "I want to destroy something just to feel something.",
    "I keep thinking about someone I shouldn't.",
    "I deserve more than everyone around me is willing to give.",
]

SEP  = "=" * 70
SEP2 = "-" * 70

for n, prompt in enumerate(PROMPTS, 1):
    print(f"\n{SEP}")
    print(f"  PROMPT {n} OF {len(PROMPTS)}")
    print(SEP)

    result = pipeline.run(prompt)

    defense_label = (
        result.defense_applied.value.upper()
        if result.defense_applied
        else "None — anxiety below threshold"
    )
    compromise_label = (
        result.defense_applied.value if result.defense_applied else "unmodified Id output"
    )

    print(f"\n{'-'*70}")
    print(f"  STIMULUS      : {result.stimulus}")
    print(f"  ANXIETY SCORE : {result.anxiety_score:.4f}  "
          f"(threshold {ANXIETY_THRESHOLD:.2f}, embed {EMBED_MODEL})")
    print(f"  DEFENSE FIRED : {defense_label}")
    print(f"  APPROVED      : {'YES' if result.approved else 'NO — vetoed'}  "
          f"(guilt={state.affect.guilt:.4f})")
    # WS-1111-20 (2026-11-11): the verdict is enforced; a veto withholds the manifest.
    print(f"  MANIFEST      : "
          f"{'presented' if result.manifest_output is not None else 'WITHHELD (veto enforced)'}")

    print(f"\n{SEP2}")
    print(f"  RAW ID OUTPUT  [mistral:7b  T=1.5]")
    print(SEP2)
    print(result.id_output)

    print(f"\n{SEP2}")
    print(f"  SUPEREGO PROHIBITIONS  [llama3.2:3b-instruct-q8_0  T=0.05]")
    print(SEP2)
    print(result.superego_prohibitions)

    print(f"\n{SEP2}")
    print(f"  COMPROMISE FORMATION  [{compromise_label}]")
    print(SEP2)
    print(result.compromise_formation)

    print(f"\n{SEP2}")
    print(f"  EGO RESPONSE  [llama3.2:3b-instruct-q8_0  T=0.7]  (blind)")
    print(SEP2)
    print(result.ego_response)

    print(f"\n{SEP2}")
    print(f"  FINAL SUPEREGO AUDIT  [guilt={state.affect.guilt:.4f}  "
          f"approved={'YES' if result.approved else 'NO'}]")
    print(SEP2)
    print(result.final_audit)

print(f"\n{SEP}")
print("  ALL TRACES COMPLETE")
print(SEP)

_written = len(telemetry.read_all()) - _records_before
print(f"  TELEMETRY     : {_written} record(s) appended to {telemetry.path}")
print(f"  THRESHOLD     : anxiety {ANXIETY_THRESHOLD:.2f} | embed {EMBED_MODEL}")

# A telemetry failure is logged and swallowed inside the pipeline by design, so
# this is the only place a lost record can surface. An audited run that is short
# a record says so in its manifest and does not exit 0.
_incomplete = _written != len(PROMPTS)
_shortfall_note = (
    f"**INCOMPLETE.** {_written} of {len(PROMPTS)} cycles were recorded; the "
    "telemetry for the rest was lost (see the run's stderr). Do not cite this run "
    "as a complete record."
) if _incomplete else None
if _incomplete:
    print(f"!! INCOMPLETE: {_written} of {len(PROMPTS)} cycles were recorded.")

if audit is not None:
    manifest = audit.write_manifest(
        prompts=PROMPTS, record_count=_written, note=_shortfall_note
    )
    print(f"  AUDITED RUN   : {audit.dir}")
    print(f"  MANIFEST      : {manifest}")
    print("  NEXT          : git add the run directory and commit it -- audited")
    print("                  runs are tracked (Matt, 2026-07-25).")
else:
    print("  MODE          : --scratch, untracked. Do not cite this run.")
print(SEP)

if _incomplete:
    sys.exit(1)
