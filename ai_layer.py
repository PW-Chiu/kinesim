"""AI inference layer: evidence -> hypotheses -> solver verification.

The geometry engine cannot always decide design intent (press fit vs. bearing, missing pins,
purchased parts modelled as one solid, mechanisms drawn twice in two poses ...).  This module
turns every unresolved structure into a text *evidence packet*, asks an inference engine for
*hypotheses* in a fixed JSON format, and lets the kinematic solver accept or reject each one.

Inference engines
  * built-in inference strategies (no network): keyframe pairs, design reuse, purchased rollers,
    learned templates -- implemented in keyframes.py / reuse.py / tapered2.py logic
  * LLM: send PROMPT.format(packet=...) to any chat model and parse the JSON it returns
    (this sandbox has no network, so this session used the built-in strategies + Claude's own
    reading of the packets)

Hypothesis JSON (one per joint):
  {"structure": "...", "kind": "R|P|fixed", "body_a": [instance ids], "body_b": [instance ids],
   "axis_point": [x,y,z], "axis_dir": [x,y,z], "travel": number or null,
   "source": "keyframe|reuse|name+geometry|template|llm", "evidence": "why"}

Verification (all must pass, otherwise the hypothesis is rejected and flagged for the user)
  1. the joint set gives the expected mobility (usually DOF = 1 per actuator)
  2. pins coincide in every known pose (keyframes / reused copies), error < 0.5 mm
  3. a kinematic sweep over the claimed travel produces no *new* interference
     (or the interference is reported as a design finding)
"""
import json

PROMPT = """You are a mechanical design engineer. Below is an evidence packet extracted
automatically from a STEP assembly: parts (names, sizes, centres, cylindrical axes / holes),
pairwise contacts with the free motions screw theory allows, and the rules that made parts rigid.
The solver could not find a consistent motion for this structure.

Infer how it is meant to move. Use part names (Chinese/English catalogue names), coaxial holes
(missing pins), cylinder models (SC<bore>X<stroke>), symmetry and duplicated parts.
Return ONLY a JSON list of joint hypotheses in this schema:
{schema}

EVIDENCE
{packet}
"""

SCHEMA = ('{"structure": str, "kind": "R"|"P"|"fixed", "body_a": [int], "body_b": [int], '
          '"axis_point": [x,y,z], "axis_dir": [x,y,z], "travel": float|null, "source": str, "evidence": str}')


def make_prompt(packet):
    return PROMPT.format(schema=SCHEMA, packet=packet)


def parse(text):
    s = text[text.find("["): text.rfind("]") + 1]
    return json.loads(s)
