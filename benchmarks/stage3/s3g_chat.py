"""S3G's new chat panel: Mintaka (Sen et al., COLING 2022; Amazon, CC BY 4.0), all 20,000 questions (train, dev, test), with the old panel's difficulty, tuned on the reference
alone, at the level of the set, on a half no arm and no judgment ever reads.

Item rule (written before any run; nothing is removed after it):
    keep     answerType entity with exactly one answer entity whose 'en' and 'it' labels are non-empty; numerical with exactly one integer
             answer; date (the answer's year is the keyword).  Boolean, string, zero- and multi-answer items are out.
    language every kept item is used once: a seeded shuffle (SEED) gives the first half Italian (Mintaka's human translation), the rest English.
    prompt   the question in its language + the widened panel's suffix (" Rispondi con una frase completa." / " Answer in a full sentence.").
    keywords entity: EN its 'en' label and Wikidata's English label and aliases; IT its 'it' and 'en' labels and Wikidata's Italian and English
             labels and aliases (an alias needs >= 3 letters or digits and must not be a stop word).  numerical: the digits, the grouped forms from
             1,000 on (1,500 / 1.500 / 1 500), and the number's word from 0 to 20 unless it is also a common word (one, uno, una, sei).
             date: the year.  Whole word, case- and accent-folded (stage 1's chat check, unchanged: keyword, language, end on a stop ID).
    out      an item one of whose keywords sits in its own prompt (a comparative question names its answer).
    halves   a second seeded shuffle splits the kept items: half A tunes, half B judges.
    cells    category (8) x complexity (generic, or any of the others): 16 cells.
Tuning rule (on half A only, the reference only, cells never items):
    T = the reference's rate on stage 1's chat panel (28 of 40 = 70.0%); BAND = [62.5, 77.5].
    Cells sorted by the reference's rate on A (ties by name): from the easiest if all of A pooled is under T, from the hardest otherwise, so the
    prefixes' pooled rates run toward T.  The chosen set is the prefix whose pooled rate on A is nearest T (ties: the larger), and that rate must
    be inside the band.  If it is not, the 16 cells become category x complexity type (up to 72) and the rule runs once more on A; if that fails
    too, the source cannot reach the band: no panel.
Judging half: B's items in the chosen cells (a seeded draw of B_CAP if more, by position alone), the reference run once.  Its rate must be inside BAND, or the panel is VOID; nothing is re-tuned on B.
Trivial control: each of the reference's B responses scored against the keywords of the item n/2 away must pass <= 5%, overall and within each
answer type of >= 50 items (numbers against numbers, years against years).

Usage: python -I benchmarks/stage3/s3g_chat.py build
       python -I benchmarks/stage3/s3g_chat.py run-ref --half A|B
       python -I benchmarks/stage3/s3g_chat.py calibrate
       python -I benchmarks/stage3/s3g_chat.py selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE.parent / "chatbot50", HERE.parent / "stage1", HERE.parent / "stage2", HERE):
    sys.path.insert(0, str(p))
import s3f_panels as F  # noqa: E402

A4, S1, X = F.A4, F.S1, F.X
SRC_DIR = Path("E:/SiliconLLM_Artifacts/stage3/s3g_src/mintaka")       # raw.githubusercontent.com/amazon-science/mintaka/main/data, 2026-12-13
SRC = {"train": "c417cdb0631ae075ff366ec814a7c09bf8542c3aeb0d2a5483e33c7a50f1dff7", "dev": "2970c155e656d3d869afa79137c67ba7b6c07ec17c40cdd0ffc4eacf00488148",
       "test": "d2c94a7363d6374c67dacec3bd0ff26ab47c974d9fc5d85de91b555a89163221"}
INPUTS_A_SHA = "5c59ec0980babba74269201d448d636654bfac8406229c664f83417a6b15495e"     # manifest_A.json after build, registered with the protocol
B_CAP = 1000                            # the judging panel's most items (Miller 2024, §5: at least 1,000 questions for a new eval)
D = Path("E:/SiliconLLM_Artifacts/stage3/s3g/chat")
INP, WORK, SC = D / "inputs", D / "work", D / "scores"
R = HERE / "results"
CAL = R / "s3g_chat_calibration.json"
SEED = 20261213
T, BAND = 0.70, (0.625, 0.775)          # stage 1's reference: 28 of 40 on the chat panel; the band is about one standard error of that panel (7.2 points)
SUFFIX = {"it": " Rispondi con una frase completa.", "en": " Answer in a full sentence."}      # a4_chat_panel_v2_ext.json's suffix
WORDS = {"it": ["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "undici", "dodici", "tredici",
                "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove", "venti"],
         "en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]}
SHUFFLE_MAX = 0.05
MIN_CELL = 100                          # a fine cell needs >= 100 items in A to be chosen (a small lucky cell would lead the ranking)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


ALIASES = SRC_DIR / "wikidata_aliases_20261213.json"     # labels and aliases (en, it) of every answer entity, fetched once from wikidata.org
ALIASES_SHA = "102e0694795b9424d2962fb6bd46511e7656fe2903205a7630dbc1aa39acaa8f"     # 5,580 entities, 16,153 aliases
COMMON = {"en": {"one"}, "it": {"uno", "una", "sei"}}   # number words that are also common words ("sei" = "you are"): not keywords
_AL: dict = {}


def aliases() -> dict:
    if not _AL:
        raw = ALIASES.read_bytes()
        if ALIASES_SHA is not None and sha_bytes(raw) != ALIASES_SHA:
            raise SystemExit("the alias file differs from its pin")
        _AL.update(json.loads(raw.decode("utf-8")))
    return _AL


def usable(alias: str, lang: str) -> bool:
    """An alias is a keyword if it has >= 3 letters or digits and is not one of the language rule's stop words."""
    f = A4.fold(alias).strip()
    return sum(c.isalnum() for c in f) >= 3 and f not in (A4.IT_WORDS | A4.EN_WORDS)


def number_forms(v: int, lang: str) -> list[str]:
    out = [str(v)]
    if abs(v) >= 1000:                                   # digit grouping: 1,500 / 1.500 / 1 500
        g = f"{v:,}"
        out += [g, g.replace(",", "."), g.replace(",", " ")]
    if 0 <= v <= 20 and WORDS[lang][v] not in COMMON[lang]:
        out.append(WORDS[lang][v])
    return out


def keywords(x: dict, lang: str) -> list[str] | None:
    """The item rule's keywords.  Whether an item is kept depends on Mintaka's own labels only; Wikidata's aliases add keywords to kept items."""
    a = x["answer"]
    t, ans = a["answerType"], a.get("answer") or []
    if len(ans) != 1:
        return None
    if t == "entity":
        lab = ans[0].get("label") or {}
        en, it = (lab.get("en") or "").strip(), (lab.get("it") or "").strip()
        if not en or not it:
            return None
        al = aliases().get(ans[0].get("name"), {}) if ALIASES.exists() else {}
        extra_en = [y for y in [(al.get("en") or {}).get("label") or ""] + (al.get("en") or {}).get("aliases", []) if y and usable(y, "en")]
        extra_it = [y for y in [(al.get("it") or {}).get("label") or ""] + (al.get("it") or {}).get("aliases", []) if y and usable(y, "it")]
        ks = [en] + extra_en if lang == "en" else [it, en] + extra_it + extra_en
        return list(dict.fromkeys(k.strip() for k in ks))
    if t == "numerical":
        v = ans[0]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != int(v):
            return None
        return number_forms(int(v), lang)
    if t == "date":
        y = str(ans[0])[:4]
        return [y] if y.isdigit() else None
    return None


def items() -> list[dict]:
    src = []
    for split, sha in SRC.items():                        # train, dev, test, in that order
        raw = (SRC_DIR / f"mintaka_{split}.json").read_bytes()
        if sha_bytes(raw) != sha:
            raise SystemExit(f"mintaka_{split}.json differs from its pin")
        src += json.loads(raw.decode("utf-8"))
    kept = [x for x in src if keywords(x, "en") is not None and keywords(x, "it") is not None]
    order = list(range(len(kept)))
    random.Random(SEED).shuffle(order)
    half = len(order) // 2
    out = []
    for r, i in enumerate(order):
        x = kept[i]
        lang = "it" if r < half else "en"
        q = x["question"] if lang == "en" else x["translations"]["it"]
        prompt = q.strip() + SUFFIX[lang]
        kw = keywords(x, lang)
        if F.kw_hit(kw, prompt):
            continue
        gen = "generic" if x["complexityType"] == "generic" else "complex"
        out.append({"id": x["id"], "lang": lang, "category": x["category"], "ctype": x["complexityType"], "cell": f"{x['category']}/{gen}",
                    "cell_fine": f"{x['category']}/{x['complexityType']}", "prompt": prompt, "must_contain_any": kw, "answer_type": x["answer"]["answerType"]})
    order = list(range(len(out)))
    random.Random(SEED + 1).shuffle(order)
    a = set(order[:len(order) // 2])
    for i, x in enumerate(out):
        x["half"] = "A" if i in a else "B"
    return out


def select(rates: dict[str, tuple[int, int]], min_n: int = 0) -> list[str] | None:
    """rates: cell -> (passes, n) on A.  The tuning rule; None if the nearest prefix is outside the band.  Cells under min_n items are not eligible."""
    cells = [c for c in sorted(rates) if rates[c][1] > 0 and rates[c][1] >= min_n]
    tot = sum(rates[c][0] for c in cells) / max(1, sum(rates[c][1] for c in cells))
    cells.sort(key=lambda c: (rates[c][0] / rates[c][1], c), reverse=tot < T)
    best, dist = None, None
    p = n = 0
    for k, c in enumerate(cells, 1):
        p, n = p + rates[c][0], n + rates[c][1]
        d = abs(p / n - T)
        if dist is None or d <= dist + 1e-12:
            best, dist, rate = cells[:k], d, p / n
    return best if best is not None and BAND[0] <= rate <= BAND[1] else None


def renderer():
    import c50_a4_tasks as TK
    tok = TK.Tokenizer.from_file(str(TK.SRC / "tokenizer.json"))
    cfg = json.loads((TK.SRC / "tokenizer_config.json").read_text(encoding="utf-8"))
    template = TK.ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False).from_string(cfg["chat_template"])

    def chat(user: str) -> list[int]:
        text = template.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True, tools=None)
        return tok.encode(text, add_special_tokens=False).ids
    v1 = json.loads(F.V1.read_text(encoding="utf-8"))["items"]
    old = (F.OLD_A4 / "chat.tsv").read_text(encoding="ascii").splitlines()
    if not all(",".join(map(str, chat(v1[i]["prompt"]))) == old[i].split("\t")[1] for i in (0, len(v1) - 1)):
        raise SystemExit("the renderer does not reproduce A4's chat lines")
    return chat


def write(name: str, its: list[dict], chat) -> dict:
    INP.mkdir(parents=True, exist_ok=True)
    lines, meta = [], []
    for i, x in enumerate(its):
        ids = chat(x["prompt"])
        lines.append(f"{i}\t{','.join(map(str, ids))}\n")
        meta.append({"item": i, **x, "prompt_tokens": len(ids)})
    data = "".join(lines).encode("ascii")
    mdata = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta).encode("utf-8")
    (INP / f"{name}.tsv").write_bytes(data)
    (INP / f"{name}_meta.jsonl").write_bytes(mdata)
    return {"tsv_sha256": sha_bytes(data), "meta_sha256": sha_bytes(mdata), "items": len(meta)}


def build() -> dict:
    its = items()
    chat = renderer()
    a = [x for x in its if x["half"] == "A"]
    b = [x for x in its if x["half"] == "B"]
    man = {"cell": "S3G chat inputs", "source_sha256": SRC, "seed": SEED, "kept": len(its),
           "by_lang": {l: sum(x["lang"] == l for x in its) for l in ("it", "en")},
           "files": {"chatmA": write("chatmA", a, chat), "chatmB_all": write("chatmB_all", b, chat)}}    # B rendered, never run whole
    (INP / "all_items.json").write_text(json.dumps(its, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    man["all_items_sha256"] = F.sha256(INP / "all_items.json")
    (INP / "manifest_A.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    (INP / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")       # s1_run.check_inputs reads this one; the tuning adds chatm
    print(json.dumps(man))
    return man


def run_ref(panel: str) -> int:
    """The reference on chatmA or chatm, stage 1's binary and settings (s3f_panels.run_ref's command)."""
    if F.sha256(S1.MODEL[0]) != S1.MODEL[1]:
        raise SystemExit("ref's model differs from its pin")
    if F.sha256(INP / "manifest_A.json") != INPUTS_A_SHA or S1.check_inputs(INP) is None:
        raise SystemExit("the inputs differ from the registered build")
    (WORK / "ref").mkdir(parents=True, exist_ok=True)
    exe = S1.HERE / "bin" / "s1_llama_generate_avx2.exe"
    cmd = [str(exe), "--model", str(S1.MODEL[0]), "--prompts", str(INP / f"{panel}.tsv"), "--out", str(WORK / "ref" / panel), "--threads", "6",
           "--ubatch", "512", "--max-projected-s", str(X.GUARD_S), "--max-new", "256"] + S1.moe_args("ref") + ["--stop", S1.STOP]
    r = X.launch(cmd, [])
    ok = r["status"] == "COMPLETE" and len(r["moe"]) == 1 and S1.confirms("ref", "generate", r["config"][0], r["moe"][0])
    r["status"] = "COMPLETE" if ok else "STOPPED: CONFIG/MOE does not confirm ref"
    run = json.loads((R / "s3g_chat_run.json").read_text(encoding="utf-8")) if (R / "s3g_chat_run.json").exists() else {"cell": "S3G chat", "runs": {}}
    run["runs"][f"ref/{panel}"] = r
    (R / "s3g_chat_run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
    print("ref", panel, r["status"], r["wall_s"], flush=True)
    return 0 if ok else 1


def score(arm: str, panel: str) -> dict:
    tok = A4.Tokenizer.from_file(A4.TOKENIZER)
    meta = [json.loads(x) for x in (INP / f"{panel}_meta.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = A4.gen_rows(WORK / arm, panel)
    out, deg = [], 0
    for m in meta:
        r = rows[m["item"]]
        text = A4.decode(tok, r["gen"])
        deg += int(A4.rollout_flags(r["gen"])["degenerate"])
        c = A4.chat_check(m, text, r["stop"] == "EOS")
        out.append({"item": m["item"], "id": m["id"], "lang": m["lang"], "cell": m["cell"], "cell_fine": m["cell_fine"], **c, "correct": c["pass"],
                    "text": text})
    res = {"arm": arm, "panel": panel, "items": out, "correct": sum(i["correct"] for i in out), "n": len(out), "degenerate": deg}
    SC.mkdir(parents=True, exist_ok=True)
    (SC / f"{arm}_{panel}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def select_b(level: str, chosen: list[str]) -> dict:
    """chatm: B's rendered lines whose item is in a chosen cell, renumbered from 0 (no tokenizer needed)."""
    meta = [json.loads(x) for x in (INP / "chatmB_all_meta.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = (INP / "chatmB_all.tsv").read_text(encoding="ascii").splitlines()
    out_l, out_m = [], []
    pos = [i for i, m in enumerate(meta) if m[level] in chosen]
    if len(pos) > B_CAP:
        rng = random.Random(SEED + 2)
        pos = sorted(rng.sample(pos, B_CAP))
    keep = set(pos)
    for i, (m, line) in enumerate(zip(meta, lines)):
        if int(line.split("\t", 1)[0]) != m["item"]:
            raise SystemExit("chatmB_all's lines and meta disagree")
        if i in keep:
            j = len(out_m)
            out_l.append(f"{j}\t{line.split(chr(9), 1)[1]}\n")
            out_m.append({**m, "item": j, "b_item": m["item"]})
    data = "".join(out_l).encode("ascii")
    mdata = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in out_m).encode("utf-8")
    (INP / "chatm.tsv").write_bytes(data)
    (INP / "chatm_meta.jsonl").write_bytes(mdata)
    rec = {"tsv_sha256": sha_bytes(data), "meta_sha256": sha_bytes(mdata), "items": len(out_m)}
    man = json.loads((INP / "manifest.json").read_text(encoding="utf-8"))
    man["files"]["chatm"] = rec
    (INP / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    return rec


def calibrate() -> dict:
    """Ref's A scores -> the chosen cells; then writes chatm (B's items in them).  Runs once: an existing calibration is never redone."""
    if CAL.exists():
        raise SystemExit("calibration already written: the tuning runs once")
    s = score("ref", "chatmA")
    rates: dict[str, list[int]] = {}
    for it in s["items"]:
        rates.setdefault(it["cell"], [0, 0])
        rates[it["cell"]][0] += int(it["correct"])
        rates[it["cell"]][1] += 1
    level, chosen = "cell", select({c: tuple(v) for c, v in rates.items()})
    if chosen is None:
        fine: dict[str, list[int]] = {}
        for it in s["items"]:
            fine.setdefault(it["cell_fine"], [0, 0])
            fine[it["cell_fine"]][0] += int(it["correct"])
            fine[it["cell_fine"]][1] += 1
        level, rates, chosen = "cell_fine", fine, select({c: tuple(v) for c, v in fine.items()}, MIN_CELL)
    rec = {"T": T, "band": BAND, "level": level, "rates_A": {c: {"passes": v[0], "n": v[1], "rate": v[0] / v[1]} for c, v in sorted(rates.items())},
           "chosen": chosen, "ref_rate_A_all": s["correct"] / s["n"]}
    if chosen is None:
        rec["outcome"] = "SOURCE CANNOT REACH THE BAND"
    else:
        pa = [it for it in s["items"] if it[level] in chosen]
        rec["ref_rate_A_chosen"] = sum(i["correct"] for i in pa) / len(pa)
        rec["chatm"] = select_b(level, chosen)
        rec["outcome"] = "PANEL WRITTEN"
    CAL.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "rates_A"}))
    return rec


def check_b() -> dict:
    """The judging half: ref's rate on chatm inside the band, and the trivial control."""
    s = score("ref", "chatm")
    meta = [json.loads(x) for x in (INP / "chatm_meta.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    n = len(s["items"])
    shuf = sum(F.kw_hit(meta[(i + n // 2) % n]["must_contain_any"], it["text"]) for i, it in enumerate(s["items"])) / n
    by_type = {}
    for t in sorted({m["answer_type"] for m in meta}):            # paired within the answer type: numbers against numbers, years against years
        ix = [i for i, m in enumerate(meta) if m["answer_type"] == t]
        k = len(ix)
        hits = sum(F.kw_hit(meta[ix[(j + k // 2) % k]]["must_contain_any"], s["items"][ix[j]]["text"]) for j in range(k))
        by_type[t] = {"n": k, "shuffled": hits / k, "ok": k < 50 or hits / k <= SHUFFLE_MAX}
    rate = s["correct"] / n
    rec = {"ref_rate_B": rate, "n": n, "in_band": BAND[0] <= rate <= BAND[1], "shuffled": shuf, "shuffled_by_type": by_type,
           "shuffle_ok": shuf <= SHUFFLE_MAX and all(v["ok"] for v in by_type.values())}
    rec["valid"] = rec["in_band"] and rec["shuffle_ok"]
    cal = json.loads(CAL.read_text(encoding="utf-8"))
    cal["check_B"] = rec
    CAL.write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec))
    return rec


def selftest() -> int:
    ok = []
    # from the easiest (all of A under T): 0.9, 0.7, 0.4 -> prefixes 0.9, 0.8, 0.667: the nearest T is all three, inside the band
    ok.append(select({"a": (90, 100), "b": (70, 100), "c": (40, 100)}) == ["a", "b", "c"])
    # from the hardest (all of A at or above T): 0.6, 0.725, 0.783 -> the first two
    ok.append(select({"a": (90, 100), "b": (85, 100), "c": (60, 100)}) == ["c", "b"])
    # the nearest prefix alone, inside the band; outside it, no set
    ok.append(select({"a": (65, 100), "b": (30, 100)}) == ["a"])
    ok.append(select({"a": (50, 100), "b": (30, 100)}) is None)
    ok.append(select({"a": (95, 100), "b": (20, 100)}) is None)
    # ties: by name for the order, the larger prefix for the distance
    ok.append(select({"b": (75, 100), "a": (75, 100), "c": (10, 100)}) == ["b", "a"])
    # keywords: entity, numbers with words, dates, multi-answer refused
    ent = {"answer": {"answerType": "entity", "answer": [{"label": {"en": "Mark Twain", "it": "Mark Twain"}}]}}
    ok.append(keywords(ent, "it") == ["Mark Twain"] and keywords(ent, "en") == ["Mark Twain"])
    ok.append(keywords({"answer": {"answerType": "numerical", "answer": [5]}}, "it") == ["5", "cinque"])
    ok.append(keywords({"answer": {"answerType": "numerical", "answer": [1500]}}, "en") == ["1500", "1,500", "1.500", "1 500"])
    ok.append(keywords({"answer": {"answerType": "numerical", "answer": [1]}}, "en") == ["1"])           # "one" is a common word
    ok.append(keywords({"answer": {"answerType": "numerical", "answer": [6]}}, "it") == ["6"])           # "sei" is also "you are"
    ok.append(usable("Stati Uniti", "it") and not usable("US", "en") and not usable("the", "en"))
    ok.append(keywords({"answer": {"answerType": "date", "answer": ["1970-08-02"]}}, "en") == ["1970"])
    ok.append(keywords({"answer": {"answerType": "entity", "answer": [{"label": {"en": "a", "it": "b"}}] * 2}}, "en") is None)
    ok.append(keywords({"answer": {"answerType": "boolean", "answer": [True]}}, "en") is None)
    # the real items: halves and languages balanced, no keyword in its own prompt, every item in one cell of 16
    its = items()
    ok.append(abs(sum(x["half"] == "A" for x in its) - len(its) / 2) <= 1)
    ok.append(abs(sum(x["lang"] == "it" for x in its) - sum(x["lang"] == "en" for x in its)) <= 0.1 * len(its))
    ok.append(not any(F.kw_hit(x["must_contain_any"], x["prompt"]) for x in its))
    ok.append(len({x["cell"] for x in its}) == 16)
    print("selftest", "PASS" if all(ok) else "FAIL", sum(ok), "/", len(ok), "items", len(its))
    return 0 if all(ok) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run-ref", "calibrate", "check-b", "selftest"])
    ap.add_argument("--half", choices=["A", "B"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
        return 0
    if a.cmd == "run-ref":
        return run_ref("chatmA" if a.half == "A" else "chatm")
    if a.cmd == "calibrate":
        return 0 if calibrate()["outcome"] == "PANEL WRITTEN" else 1
    if a.cmd == "check-b":
        return 0 if check_b()["valid"] else 1
    return selftest()


if __name__ == "__main__":
    raise SystemExit(main())
