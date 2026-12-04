"""surfaces — multi-surface question forms (bundle v4 law, 2026-12-04).

The transfer twin (KB-LANE 14) measured WHAT phrasing does: template
wording 45/227, natural English 27/227 (60%), qa/cf the brittle
families. Diagnosis: the bundle mints each fact in ONE surface form,
so the model learns question-SHAPE->answer-IR associations beside the
facts. This module is the cure as machinery: the tables that built the
diagnostic twin (extracted VERBATIM from the shipped
tools/reword_bench.py at its commit — test_surfaces pins every twin
prompt byte-reproducible) now generate additional SURFACE FORMS per
training row: same ctx, same gold, same template bucket, different
English.

Why this is safe by construction, not by argument:

- HOLDOUT: the split laws key on bytes variants never touch (template
  law -> first message / seam ctx part; gold law -> gold) — every
  surface form of a fact lands on the same side of the split. This is
  the c3d7027 packaging law re-used: surface is packaging too.
  Degenerate whole-line-fallback keys REFUSE augmentation.
- GRADING: gold/ctx/check bytes identical, so the base row's oracle
  verdicts transfer verbatim; bundle --forms passes the per-row recheck
  on every variant anyway (verified or absent).
- SLICING: variant stamps (`.s<k>`) ride with their base through the
  cluster-affine _stratified_subset — a slice scatters forms or keeps
  families, never half-forms a fact.
- DETERMINISM: variant k = table[(sha256(id)+k) % n]. No LLM touches a
  question; outputs rebuild from this module alone.
- COVERAGE: only frame-matched requests get forms; the verbs report
  covered/added/remainder LOUD — partial coverage must be visible, or
  it launders the shape-lock back in.
"""
from __future__ import annotations

import hashlib
import re

PREDS = ["ismemberpartof", "hasmemberpart", "islocatedin", "hasparticipant",
         "categorises", "classifiedby", "comment", "evidence", "isabout",
         "label", "type", "hasequipment"]   # +2026-12-04 v2-widen draws
PRX = "(?P<p>" + "|".join(sorted(PREDS, key=len, reverse=True)) + ")"
# entities: single or spaced tokens, anchored by the literal frame around
# them (fullmatch keeps the tail literal from being swallowed)
ERX = r"(?P<E>[A-Za-z0-9][A-Za-z0-9._-]*(?: [A-Za-z0-9][A-Za-z0-9._-]*)*)"

Q = {
    "label": ["What name is {E} listed under?", "What's {E} called?",
              "What title does {E} carry?"],
    "type": ["What kind of thing is {E}?", "How would {E} be categorised?",
             "What category does {E} fall into?"],
    "evidence": ["What evidence backs {E} up?",
                 "Are there supporting references for {E}? Which ones?",
                 "Where is {E} evidenced?"],
    "ismemberpartof": ["What larger item is {E} part of?",
                       "Which bigger division does {E} belong to?",
                       "{E} sits inside what?"],
    "hasmemberpart": ["What are {E}'s member parts?",
                      "Into what parts does {E} divide?",
                      "What items sit under {E} as parts?"],
    "isabout": ["What is {E} about?", "What topic does {E} deal with?",
                "What subject does {E} cover?"],
    "islocatedin": ["Where is {E} located?", "What place is {E} found in?",
                    "{E} sits in what location?"],
    "hasparticipant": ["Who or what takes part in {E}?",
                       "Which participants does {E} involve?",
                       "Who's involved with {E}?"],
    "comment": ["What comment is attached to {E}?",
                "Is there a note on {E}? What does it read?",
                "What remark accompanies {E}?"],
    "categorises": ["What does {E} classify?",
                    "Which items are sorted by {E}?",
                    "What falls under {E}'s categorisation?"],
    "classifiedby": ["What is {E} classified under?",
                     "Which classification covers {E}?"],
    "hasequipment": ["What equipment does {E} involve?",
                     "What's {E} equipped with?",
                     "Which equipment items link to {E}?"],
}
IMP = {
    "label": ["Look up the name for {E}.", "Report what {E} is labelled."],
    "type": ["Check what kind of item {E} is.", "Report the category of {E}."],
    "evidence": ["Pull the evidence tied to {E}.",
                 "Note down the references supporting {E}."],
    "ismemberpartof": ["Trace which larger item {E} belongs to.",
                       "Identify the parent of {E}."],
    "hasmemberpart": ["Identify the child parts of {E}.",
                      "List what sits under {E}."],
    "isabout": ["State the topic {E} deals with.",
                "Write down what {E} is about."],
    "islocatedin": ["Determine where {E} sits.", "Find {E}'s location."],
    "hasparticipant": ["List who takes part in {E}.",
                       "Record the participants of {E}."],
    "comment": ["Quote the comment recorded on {E}.",
                "Write out the note on {E}."],
    "categorises": ["Report what {E} classifies."],
    "classifiedby": ["Report under what {E} is classified."],
    "hasequipment": ["Note down the equipment tied to {E}.",
                     "Look up what equipment {E} lists."],
}
EACH = {
    "evidence": ["Name every piece of evidence tied to {E}.",
                 "I want the complete evidence list for {E}.",
                 "What evidence entries connect to {E}? All of them.",
                 "Give the full evidence trail for {E}.",
                 "List all evidence connected to {E}."],
    "hasmemberpart": ["List all of {E}'s parts.",
                      "Name every subdivision under {E}.",
                      "What pieces make up {E}? Give them all.",
                      "What's the complete breakdown of {E}? Every part."],
    "isabout": ["Every topic {E} touches on — name them all.",
                "What subjects is {E} linked to? List each one.",
                "Give the complete set of topics linked to {E}."],
    "hasparticipant": ["Everyone and everything involved in {E} — list them.",
                       "List every participant attached to {E}."],
    "classifiedby": ["List every classification that applies to {E}.",
                     "Which categories cover {E}? All of them."],
    "comment": ["Collect every comment on {E}.",
                "List all notes recorded against {E}."],
    "label": ["List every label {E} carries.", "What names is {E} filed under?"],
    "type": ["List every category {E} belongs to."],
    "islocatedin": ["Where is {E} placed? List every location."],
    "ismemberpartof": ["Name every larger item {E} belongs to."],
    "categorises": ["Name everything {E} classifies."],
    "hasequipment": ["Name every piece of equipment linked to {E}.",
                     "What's the complete equipment list for {E}? "
                     "Every item.",
                     "List all equipment associated with {E}."],
}
# hop composition
HP1 = {"ismemberpartof": "name whatever contains it",
       "hasmemberpart": "name what it holds inside",
       "islocatedin": "say where it sits", "isabout": "say what it covers",
       "label": "give its name", "type": "say what kind it is",
       "comment": "quote its comment",
       "hasparticipant": "name who takes part in it",
       "evidence": "give its supporting references",
       "categorises": "say what it classifies",
       "classifiedby": "say what it falls under",
       "hasequipment": "name the equipment it lists"}
HP2 = {"label": "what that answer is called",
       "type": "what kind that answer is",
       "isabout": "what that answer covers",
       "comment": "the comment on that answer",
       "hasparticipant": "who takes part in that answer",
       "ismemberpartof": "what that answer itself belongs to",
       "hasmemberpart": "what parts that answer has",
       "evidence": "the evidence behind that answer",
       "islocatedin": "where that answer sits",
       "categorises": "what that answer classifies",
       "classifiedby": "what that answer falls under"}
XR2 = {"label": "name", "type": "category", "isabout": "subject it covers",
       "comment": "note", "hasparticipant": "participants",
       "ismemberpartof": "parent item", "hasmemberpart": "child parts",
       "evidence": "supporting references", "islocatedin": "location",
       "categorises": "classified items", "classifiedby": "classifying item"}
# noun phrases for "find/identify {FN}" frames (Follow-chain rewordings)
FN = {"ismemberpartof": "the item it's part of",
      "hasmemberpart": "its member parts",
      "islocatedin": "the place it sits in", "isabout": "the topic it's about",
      "label": "its name", "type": "its category", "comment": "its note",
      "evidence": "its supporting references",
      "hasparticipant": "its participants",
      "categorises": "what it classifies",
      "classifiedby": "the item it falls under"}
NN = {"ismemberpartof": "the item it belongs to",
      "hasmemberpart": "its parts", "islocatedin": "where it sits",
      "isabout": "what it covers", "label": "its name", "type": "its kind",
      "comment": "its comment", "hasparticipant": "its participants",
      "evidence": "its supporting references",
      "categorises": "what it classifies",
      "classifiedby": "what it falls under"}


def _frames():
    fr = []
    add = fr.append
    add((re.compile(rf"What is the {PRX} of (?:the )?{ERX}\?"),
         lambda m: Q[m["p"]]))
    add((re.compile(rf"Find the {ERX}'s {PRX}\.?"), lambda m: IMP[m["p"]]))
    add((re.compile(rf"Read the {PRX} for {ERX}\.?"), lambda m: IMP[m["p"]]))
    add((re.compile(rf"What are all the {PRX} linked to (?:the )?{ERX}\??"),
         lambda m: EACH[m["p"]]))
    add((re.compile(rf"Give the complete set of {PRX} for {ERX}\.?"),
         lambda m: EACH[m["p"]]))
    add((re.compile(rf"List every {PRX} of (?:the )?{ERX}\.?"),
         lambda m: EACH[m["p"]]))
    add((re.compile(rf"From {ERX}: give its {PRX} and that value's "
                    rf"(?P<p2>\w+), in that order\."),
         lambda m: [
             "Start at {E}: {h1}; then take that answer and note {h2} — "
             "give both in that order.",
             "Two steps from {E} — {h1}, then {h2}, keeping that order."]))
    add((re.compile(rf"Follow the {PRX} of (?:the )?{ERX}, then its "
                    rf"(?P<p2>\w+); return both\."),
         lambda m: [
             "Begin with {E} and find {fn}; then {h2}. Both values, in order.",
             "For {E}, identify {fn}; then {h2}. Return both."]))
    add((re.compile(rf"Follow three links from (?:the )?{ERX}: its {PRX}, "
                    rf"that one's (?P<p2>\w+), and finally its (?P<p3>\w+); "
                    rf"return all three targets in order\."),
         lambda m: [
             "Starting at {E}: step 1 — {nn1}; step 2 — the {nn2b} of that "
             "answer; step 3 — the {nn3b} of the last one. Return the three "
             "values in order."]))
    add((re.compile(rf"From {ERX}, chain through the {PRX} and the "
                    rf"(?P<p2>\w+) to the (?P<p3>\w+); return each hop's "
                    rf"value\."),
         lambda m: [
             "From {E}, go to {nn1}; from that answer to its {xr2}; from "
             "the next answer to its {xr3} — report each hop's value."]))
    add((re.compile(rf"Which documents define {ERX}\?"), lambda m: [
        "Which of the standards set out {E}?",
        "{E} — which document defines it?",
        "In which source document can you find {E} defined?"]))
    add((re.compile(rf"For {ERX}, which documents carry it\?"), lambda m: [
        "Which docs contain {E}?",
        "Where is {E} carried — name the document(s).",
        "Does more than one document state {E}? List them."]))
    add((re.compile(rf"Search the merged corpus: list every source "
                    rf"stating {ERX}\."), lambda m: [
        "Which sources in the corpus state {E}? All of them.",
        "Across the merged documents, list every one mentioning {E}."]))
    add((re.compile(rf"Follow the cross-document match of {ERX} and name "
                    rf"the document it leads to\."), lambda m: [
        "{E} matches text in another document — which document does that "
        "link land in?",
        "Follow {E}'s cross-document counterpart: name the document it "
        "points to."]))
    # xabst (v2-widen, 2026-12-04): "What is the source document of the
    # clause 1.1 [part-1-1]?" — the bracketed qualifier rides INSIDE E so
    # the entity law keeps the token verbatim without a new fill token.
    add((re.compile(r"What is the source document of (?:the )?"
                    rf"(?P<E>clause [^\[]+\[[^\]]+\])\?"), lambda m: [
        "Where does {E} come from — which source document?",
        "Which document is {E} drawn from?",
        "Can you name the source document for {E}?"]))
    # xhop: "Which document states the clause that 1.3 links to?" —
    # two-hop cross-document question, entity is the link origin.
    add((re.compile(r"Which document states the clause that "
                    rf"(?P<E>[\w.-]+) links to\?"), lambda m: [
        "Which document covers the clause linked from {E}?",
        "Follow {E}'s link: which document states the clause it reaches?",
        "Where is the clause that {E} points to written down? "
        "Name the document."]))
    return fr


FRAMES = _frames()


def fill(tmpl, m):
    d = m.groupdict()
    p, p2, p3 = d.get("p"), d.get("p2"), d.get("p3")
    return tmpl.format(
        E=d["E"].rstrip(".,?"),                      # trailing punctuation is
        h1=HP1.get(p or "", ""), h2=HP2.get(p2 or "", ""),   # frame-owned
        fn=FN.get(p or "", ""),
        nn1=NN.get(p or "", ""), nn2=NN.get(p2 or "", ""),
        nn3=NN.get(p3 or "", ""),
        nn2b=XR2.get(p2 or "", ""), nn3b=XR2.get(p3 or "", ""),
        xr2=XR2.get(p2 or "", ""), xr3=XR2.get(p3 or "", ""))


def match(prompt: str):
    """(match, variants-builder) for the first frame covering the prompt
    — or (None, None). Shared by the twin, the coverage reports, and the
    augmenter: one matcher, no drift classes."""
    for rx, mk in FRAMES:
        m = rx.fullmatch((prompt or "").strip())
        if m:
            return m, mk
    return None, None


def reword(qid: str, prompt: str, offset: int = 0):
    """Variant text for `prompt`, table entry rotated by
    sha256(qid)+offset (offset=0 reproduces the shipped twin byte-for-
    byte; offset=k yields k-th next form). None when no frame covers."""
    m, mk = match(prompt)
    if m is None:
        return None
    variants = mk(m)
    h = int(hashlib.sha256(qid.encode()).hexdigest(), 16) + offset
    out = fill(variants[h % len(variants)], m)
    return out[0].upper() + out[1:] if out[0].islower() else out


def covers(prompt: str) -> bool:
    return match(prompt)[0] is not None


def request_of(row: dict) -> str:
    """The request text of a stamped row — the part surfaces can move.
    User-shape rows (roles [user, assistant] with the \n\n seam)
    report the request AFTER the ctx head; canonical rows report the
    last user message whole."""
    msgs = row.get("messages") or []
    idx = None
    for i, m in enumerate(msgs):
        if m.get("role") == "user":
            idx = i
    if idx is None:
        return ""
    content = msgs[idx].get("content") or ""
    if len(msgs) == 2 and msgs[0].get("role") == "user" and "\n\n" in content:
        return content.rpartition("\n\n")[2]
    return content


def augment_row(row: dict, forms: int, recheck=None) -> list:
    """Variant clones of a stamped bundle row ({id, bucket, messages}).
    Invariants (every one test-pinned):

      - ctx and gold turns are BYTE-IDENTICAL (holdout keys on them
        under BOTH laws: template law hashes messages[0] — and the
        user-shape rpartition seam — gold law hashes the last
        assistant turn, c3d7027);
      - only the request text changes, and only when a frame covers
        it; uncovered rows emit nothing;
      - variant id rides the `#<seq>` slot: `x--qa#497` ->
        `x--qa#497s1` — split("#")[0] and rsplit("--", 1) parse it
        exactly like the base (the twin-era `.s<k>` files keep their
        own bytes; _surface_key accepts both);
      - when a recheck callable is given, a variant that fails it
        dies — verified or absent, never assumed;
      - the base row is NEVER returned or mutated;
      - degenerate bucket keys (empty ctx / empty gold: the
        whole-line fallback) REFUSE augmentation — line bytes would
        then decide the split side, and variants move bytes.
    """
    if forms <= 1:
        return []
    msgs = row.get("messages") or []
    idx = None
    for i, m in enumerate(msgs):
        if m.get("role") == "user":
            idx = i
    if idx is None:
        return []
    content = msgs[idx].get("content") or ""
    if len(msgs) == 2 and msgs[0].get("role") == "user" and "\n\n" in content:
        head, sep, request = content.rpartition("\n\n")
    else:
        head, sep, request = "", "", content
    norm = lambda t: " ".join((t or "").split())
    gold = ""
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            gold = norm(m.get("content") or "")
            break
    ctx_key = norm(head) if head else norm(msgs[0].get("content") or "")
    import os as _os
    law = (_os.environ.get("QTRAIN_HOLDOUT_LAW") or "template").strip().lower()
    if not (gold if law == "gold" else ctx_key):
        return []                       # whole-line fallback active
    rid = row.get("id", "")
    out = []
    for k in range(1, forms):
        new = reword(rid, request, offset=k)
        if not new or new.strip() == request.strip():
            continue
        vm = [dict(m) for m in msgs]
        vm[idx]["content"] = head + sep + new
        if recheck is not None and not recheck(vm):
            continue
        vr = dict(row)
        vr["id"] = (f"{rid}s{k}" if "#" in rid else f"{rid}.s{k}")
        vr["messages"] = vm
        out.append(vr)
    return out
