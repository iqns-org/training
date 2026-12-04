#!/usr/bin/env python3
"""Bench reword (phase 0, 2026-12-04): does the v3 knowledge survive
HUMAN phrasing? Tonight's v2->v3 swing (1/227 -> 45/227 from a format
change alone) proved phrasing is a cliff, not a slope — so the honest
open question about the shipped model is TRANSFER, not the 45 itself.

This tool emits a REWORDED twin of the frozen yardstick: same ids, same
ctx, same check/gold, same max_tokens — ONLY `prompt` is rewritten into
natural English. Ids are preserved, so the reworded run pairs against
b0d5aa question-by-question (McNemar on the same 227 facts): the delta
is pure phrasing.

Laws:
- deterministic: variant choice = sha256(question id) % len(variants).
  No LLM rewrote anything (an LLM reword can leak the answer into the
  question; a table cannot), and the twin is rebuildable from this file.
- coverage or death: every prompt must match a rule; a miss exits 1 —
  a PARTIAL reword measures nothing.
- entity law: the captured entity token appears verbatim in the reword
  (gold IR references it; a renamed entity silently retargets the
  question).
"""
import hashlib
import json
import re
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2] / "corpora" / "bench"
SRC = BENCH / "construction.json"
DST = BENCH / "construction-reword-20261204.json"

PREDS = ["ismemberpartof", "hasmemberpart", "islocatedin", "hasparticipant",
         "categorises", "classifiedby", "comment", "evidence", "isabout",
         "label", "type"]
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
       "classifiedby": "say what it falls under"}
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


def reword(qid, prompt):
    for rx, mk in FRAMES:
        m = rx.fullmatch(prompt.strip())
        if not m:
            continue
        variants = mk(m)
        h = int(hashlib.sha256(qid.encode()).hexdigest(), 16)
        out = fill(variants[h % len(variants)], m)
        return out[0].upper() + out[1:] if out[0].islower() else out
    return None


def main():
    data = json.loads(SRC.read_text())
    misses, out_q = [], []
    for q in data["questions"]:
        new = reword(q["id"], q["prompt"])
        if new is None:
            misses.append((q["id"], q["prompt"]))
            continue
        m = None
        for rx, _ in FRAMES:
            m = rx.fullmatch(q["prompt"].strip())
            if m:
                break
        if m["E"].rstrip(".,?").casefold() not in new.casefold() \
                or new.strip() == q["prompt"].strip():
            misses.append((q["id"], f"ENTITY/NOOP: {m['E']!r} -> {new!r}"))
            continue
        nq = dict(q)
        nq["prompt"] = new
        out_q.append(nq)
    if misses:
        print(f"UNMATCHED {len(misses)} — refusing partial reword:")
        for rid, p in misses[:15]:
            print("  ", rid[-36:], "|", p[:110])
        sys.exit(1)
    out = dict(data)
    out["questions"] = out_q
    out["_reword"] = {"of": SRC.name, "tool": "training/tools/reword_bench.py",
                      "law": "deterministic tables + sha256(id) rotation; "
                             "only prompt differs; ids/ctx/check/gold frozen"}
    DST.write_text(json.dumps(out, indent=1) + "\n")

    fam = lambda i: str(i).rsplit("--", 1)[-1].split("#")[0]
    print(f"wrote {DST.name}: {len(out_q)} questions reworded")
    seen = {}
    for a, b in zip(data["questions"], out_q):
        f = fam(a["id"])
        seen[f] = seen.get(f, 0) + 1
        if seen[f] <= 2:
            print(f"  [{f}]\n    was: {a['prompt'][:112]}\n    now: {b['prompt'][:112]}")


if __name__ == "__main__":
    main()
