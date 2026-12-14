"""S3G amendment 1: the new chat panel generated in stage 1's form (chatw), after Mintaka's panel came out VOID (ref 60.4% on B, band [62.5, 77.5]).
Last attempt: if this panel's B falls outside the band too, stage 1's label stays NOT DECLARED and the cell reads the wide panel only.

Form (stage 1's chat panel as widened by S3F): 7 categories in a4_chat_panel_v2_ext.json's proportions (per language capitals 30, science 30,
arithmetic 25, culture 25, history 25, words 25, geography 20 of 180), half Italian and half English, the same suffix (" Rispondi con una frase
completa." / " Answer in a full sentence.") and the same pass rule (keyword, language by the stop-word rule, end on a stop ID within 256 tokens).

Items (written before any run; nothing is removed after it):
    knowledge  five categories from Wikidata (s3g_chatw_fetch.py, pinned): 17 templates, one question form each per language (TEMPLATES below).
               A subject needs Italian and English labels and >= 5 sitelinks; answers need labels in the item's language.  Keywords: the answer's
               label and aliases in the item's language (an alias needs >= 4 letters or digits and must not be a stop word), people's family
               names; numbers as S3G (digits, number words 0-20 unless common); years: the year (CE only, precision a year or finer, one year).
    arithmetic generated at the original panel's level: a + b (10-99), a x b (2-12), the square root of n^2 (n 2-12), unit conversions (2-9 hours,
               minutes, days, weeks).
    words      translations of single nouns (Italian noun lexemes linked to an item, P5137), no rarer than stage 1's own words (library, window:
               the least sitelinked of the two is the floor).
    out        an item whose subject's label sits in a widened-panel prompt (the panels stay disjoint), a keyword inside its own prompt, a repeated
               prompt, a subject used by another template (a seeded draw keeps one).
    split      per template, a seeded shuffle gives each subject one language and one half (A tunes, B judges).
Knob (the only one): popularity = the subject's sitelinks, as a percentile within its template (Mallen et al. 2023 use page views; sitelinks
    are the Wikidata analogue).  At knob q the knowledge items are those with percentile >= q; arithmetic and words do not move.
Tuning (half A, the reference only, the set never items): ref runs once on A (knowledge: up to 6 items per template, language and percentile
    decile; arithmetic 15 per template and language; words 50 per language).  For each q in 0, 0.05, ..., 0.95 the panel's rate is predicted
    from A, each category weighted by its quota and each template by its share of B's draw at q.  The chosen q is the feasible one nearest
    T (ties: the lower q); its predicted rate must be inside BAND, or the source cannot reach it.
Judging half: B's draw at q, 360 per language in the quotas (template shares equal, a shortfall moved to the category's other templates), the
    reference run once; its rate must be inside BAND, and the trivial control (keywords of the item n/2 away, within the answer type) <= 5%.

Usage: python -I benchmarks/stage3/s3g_chatw.py build | run-ref --half A|B | calibrate | check-b | selftest
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE.parent / "chatbot50", HERE.parent / "stage1", HERE.parent / "stage2", HERE):
    sys.path.insert(0, str(p))
import s3f_panels as F  # noqa: E402
import s3g_chat as MK  # noqa: E402

A4, S1, X = F.A4, F.S1, F.X
FACTS = Path("E:/SiliconLLM_Artifacts/stage3/s3g_src/wikidata_chatw/facts_20261214.json")
FACTS_SHA = "5e0fcbd011769e598c5989eb3c8f6547e44e343d68187f3593445b1f81b0c422"  # facts_20261214.json
INPUTS_A_SHA = "5e3239badd3a5e3d74fcbdcf4b932bb6edecb241e1c8ac8b09d54c7007239b17"  # manifest_A.json, registered with the protocol
D = Path("E:/SiliconLLM_Artifacts/stage3/s3g/chatw")
INP, WORK, SC = D / "inputs", D / "work", D / "scores"
R = HERE / "results"
CAL = R / "s3g_chatw_calibration.json"
PANEL = "chatw"
SEED = 20261214
T, BAND = MK.T, MK.BAND
SUFFIX = MK.SUFFIX
QUOTA = {"capitals": 60, "science": 60, "arithmetic": 50, "culture": 50, "history": 50, "words": 50, "geography": 40}   # per language: 2 x v2_ext
GRID = [round(0.05 * k, 2) for k in range(20)]
A_PER_DECILE = 6
A_ARITH, A_WORDS = 15, 50
SHUFFLE_MAX = 0.05
WIDE = [ROOT / "benchmarks" / "chatbot50" / "a4_chat_panel_v1.json", ROOT / "benchmarks" / "chatbot50" / "a4_chat_panel_v2_ext.json"]

TEMPLATES = {      # name: (it, en); {x} is the subject's label in the item's language
    "cap_country": ("Qual è la capitale dello Stato «{x}»?", 'What is the capital of the country "{x}"?'),
    "cap_subdiv": ("Qual è il capoluogo di «{x}»?", 'What is the capital of "{x}"?'),
    "geo_city": ("In quale Stato si trova la città di «{x}»?", 'In which country is the city of "{x}"?'),
    "geo_mountain": ("In quale Stato si trova la montagna «{x}»?", 'In which country is the mountain "{x}"?'),
    "geo_lake": ("In quale Stato si trova il lago «{x}»?", 'In which country is the lake "{x}"?'),
    "geo_island": ("A quale Stato appartiene l'isola «{x}»?", 'Which country does the island "{x}" belong to?'),
    "sci_symbol": ("Quale elemento chimico ha il simbolo «{x}»?", 'Which chemical element has the symbol "{x}"?'),
    "sci_atomic": ("Qual è il numero atomico dell'elemento «{x}»?", 'What is the atomic number of the element "{x}"?'),
    "sci_moon": ("Attorno a quale pianeta orbita il satellite «{x}»?", 'Which planet does the moon "{x}" orbit?'),
    "sci_star": ("In quale costellazione si trova la stella «{x}»?", 'In which constellation is the star "{x}"?'),
    "his_battle": ("In che anno si è svolta la battaglia nota come «{x}»?", 'In what year was the battle known as "{x}" fought?'),
    "his_war": ("In che anno è iniziata la guerra nota come «{x}»?", 'In what year did the war known as "{x}" begin?'),
    "his_treaty": ("In che anno è stato firmato il trattato noto come «{x}»?", 'In what year was the treaty known as "{x}" signed?'),
    "cul_book": ("Chi ha scritto l'opera letteraria «{x}»?", 'Who wrote the literary work "{x}"?'),
    "cul_painting": ("Chi ha dipinto il quadro «{x}»?", 'Who painted the painting "{x}"?'),
    "cul_film": ("Chi ha diretto il film «{x}»?", 'Who directed the film "{x}"?'),
    "cul_opera": ("Chi ha composto l'opera lirica «{x}»?", 'Who composed the opera "{x}"?'),
}
ARITH = {
    "add": ("Quanto fa {a} più {b}?", "What is {a} plus {b}?"),
    "mul": ("Quanto fa {a} per {b}?", "What is {a} times {b}?"),
    "sqrt": ("Qual è la radice quadrata di {a}?", "What is the square root of {a}?"),
    "conv": ("Quanti {u2} ci sono in {a} {u1}?", "How many {u2} are there in {a} {u1}?"),
}
UNITS = [(("ore", "minuti"), ("hours", "minutes"), 60), (("minuti", "secondi"), ("minutes", "seconds"), 60), (("giorni", "ore"), ("days", "hours"), 24),
         (("settimane", "giorni"), ("weeks", "days"), 7)]
WORDS_T = ("Traduci in italiano la parola inglese «{x}».", 'Translate the Italian word "{x}" into English.')
QID = re.compile(r"^Q\d+$")
FIXED = {"cap_country", "sci_symbol", "sci_atomic"}        # small templates of popular subjects: off the knob, like arithmetic and words
B_N = 2 * sum(QUOTA.values())
MODE_MAX = 0.10                                            # the most-common-answer control on B's draw (model-free)
GENITIVES = """Andromedae Antliae Apodis Aquarii Aquilae Arae Arietis Aurigae Bootis Caeli Camelopardalis Cancri Canum Canis Capricorni
Carinae Cassiopeiae Centauri Cephei Ceti Chamaeleontis Circini Columbae Comae Coronae Corvi Crateris Crucis Cygni Delphini Doradus Draconis
Equulei Eridani Fornacis Geminorum Gruis Herculis Horologii Hydrae Hydri Indi Lacertae Leonis Leporis Librae Lupi Lyncis Lyrae Mensae
Microscopii Monocerotis Muscae Normae Octantis Ophiuchi Orionis Pavonis Pegasi Persei Phoenicis Pictoris Piscium Piscis Puppis Pyxidis
Reticuli Sagittae Sagittarii Scorpii Sculptoris Scuti Serpentis Sextantis Tauri Telescopii Trianguli Tucanae Ursae Velorum Virginis Volantis
Vulpeculae""".split()
IAU = """And Ant Aps Aqr Aql Ara Ari Aur Boo Cae Cam Cnc CVn CMa CMi Cap Car Cas Cen Cep Cet Cha Cir Col Com CrA CrB Crv Crt Cru Cyg Del Dor
Dra Equ Eri For Gem Gru Her Hor Hya Hyi Ind Lac Leo LMi Lep Lib Lup Lyn Lyr Men Mic Mon Mus Nor Oct Oph Ori Pav Peg Per Phe Pic Psc PsA Pup
Pyx Ret Sge Sgr Sco Scl Sct Ser Sex Tau Tel Tri TrA Tuc UMa UMi Vel Vir Vol Vul""".split()
_FACTS: dict = {}


def facts() -> dict:
    if not _FACTS:
        raw = FACTS.read_bytes()
        if FACTS_SHA is not None and MK.sha_bytes(raw) != FACTS_SHA:
            raise SystemExit("the facts file differs from its pin")
        _FACTS.update(json.loads(raw.decode("utf-8")))
    return _FACTS


def usable(alias: str, lang: str) -> bool:
    """S3G's rule plus >= 4 letters or digits: 3-letter aliases here are mostly codes that are words too (Her, Del, Per, CHI)."""
    return MK.usable(alias, lang) and sum(c.isalnum() for c in A4.fold(alias)) >= 4


def ent_keywords(e: dict, lang: str, fam_ok=lambda y: True) -> list[str]:
    lab = e.get(lang, {}).get("label", "")
    if not lab or QID.match(lab):
        return []
    ks = [lab] + [y for y in e[lang].get("aliases", []) if usable(y, lang)]
    fam = e.get("it", {}).get("family", []) + e.get("en", {}).get("family", [])
    ks += [y for y in fam if usable(y, lang) and fam_ok(y)]
    return list(dict.fromkeys(k.strip() for k in ks if k.strip()))


def year_of(r: dict, name: str) -> int | None:
    """One CE year with precision >= a year: battles P585, else P580 when P582 is absent or in the same year; wars P580; treaties P585, else P571."""
    def years(k):
        return {int(d[:4]) for d, p in r["dates"].get(k, []) if p >= 9 and not d.startswith("-") and d[:4].isdigit()}
    if name == "his_battle":
        y = years("d1") or (years("d2") if not years("d3") or years("d3") == years("d2") else set())
    elif name == "his_war":
        y = years("d2")
    else:
        y = years("d1") or years("d2")
    return next(iter(y)) if len(y) == 1 and 0 < next(iter(y)) <= 2025 else None


def wide_text() -> str:
    ps = []
    for p in WIDE:
        ps += [x["prompt"] for x in json.loads(p.read_text(encoding="utf-8"))["items"]]
    return " | ".join(A4.fold(x) for x in ps)


def in_wide(label: str, wt: str) -> bool:
    f = A4.fold(label).strip()
    return bool(f) and re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", wt) is not None


def star_leaks(r: dict, ents: dict) -> bool:
    """A star named after its constellation (Bayer/Flamsteed: "56 Orionis", "Xi Piscium", "Alpha Cen") carries its answer."""
    gen = {A4.fold(g) for g in GENITIVES}
    for lang in ("it", "en"):
        toks = re.findall(r"\w+", r[lang])
        if any(A4.fold(x) in gen for x in toks) or any(x in IAU for x in toks):
            return True
        for o in r["o"]:
            for l2 in ("it", "en"):
                lab = A4.fold(ents.get(o, {}).get(l2, {}).get("label", "")).strip()
                if len(lab) >= 3 and re.search(r"(?<!\w)" + re.escape(lab) + r"(?!\w)", A4.fold(r[lang])):
                    return True
    return False


def shared_labels(rows: list[dict]) -> set[str]:
    """Subjects whose label, in either language, another subject of the same template shares: the question cannot say which is meant."""
    from collections import Counter
    c = {lang: Counter(A4.fold(r[lang]).strip() for r in rows) for lang in ("it", "en")}
    return {r["s"] for r in rows if c["it"][A4.fold(r["it"]).strip()] > 1 or c["en"][A4.fold(r["en"]).strip()] > 1}


def unique_families(rows: list[dict], ents: dict) -> set[str]:
    """Family names that belong to one answer person only in the template (not Bellini, Strauss, Smith)."""
    who: dict[str, set[str]] = {}
    for r in rows:
        for o in r["o"]:
            if o is None:
                continue
            e = ents.get(o, {})
            for y in e.get("it", {}).get("family", []) + e.get("en", {}).get("family", []):
                who.setdefault(A4.fold(y).strip(), set()).add(o)
    return {f for f, ps in who.items() if len(ps) == 1}


def knowledge(wt: str, counts: dict | None = None) -> list[dict]:
    fx = facts()
    ents = fx["entities"]
    subj = fx.get("subject_entities", {})
    out = []
    for name, (it_t, en_t) in TEMPLATES.items():
        t = fx["templates"][name]
        amb = shared_labels(t["rows"])
        fams = unique_families(t["rows"], ents) if t["kind"] == "ent" else set()
        fam_ok = lambda y, fams=fams: A4.fold(y).strip() in fams
        if counts is not None:
            counts[name] = {"rows": len(t["rows"]), "ambiguous": len(amb), "star_leak": 0}
        for r in t["rows"]:
            if QID.match(r["it"]) or QID.match(r["en"]) or in_wide(r["it"], wt) or in_wide(r["en"], wt) or r["s"] in amb:
                continue
            if name == "sci_star" and star_leaks(r, ents):
                if counts is not None:
                    counts[name]["star_leak"] += 1
                continue
            kw, atype = {}, "entity"
            if t["kind"] == "ent":
                os_ = [ents.get(o, {}) for o in r["o"]]
                for lang in ("it", "en"):
                    kw[lang] = list(dict.fromkeys(k for e in os_ for k in ent_keywords(e, lang, fam_ok)))
                if not all(e.get("it", {}).get("label") and e.get("en", {}).get("label") for e in os_) or not os_:
                    continue
            elif name == "sci_symbol":
                if len(r["v"]) != 1 or not (r["v"][0].isalpha() and len(r["v"][0]) <= 2):     # 3 letters = a systematic, unnamed element
                    continue
                e = subj.get(r["s"], {})
                kw = {lang: ent_keywords(e, lang) for lang in ("it", "en")}
                r = dict(r, it=r["v"][0], en=r["v"][0])                  # the prompt shows the symbol; the answer is the element
            elif name == "sci_atomic":
                try:
                    fv = float(r["v"][0]) if len(r["v"]) == 1 else -1.0          # QLever gives "40.0"
                except ValueError:
                    continue
                if not 1 <= fv <= 118 or fv != int(fv):                       # beyond 118 the elements are hypothetical
                    continue
                v = int(fv)
                kw = {lang: MK.number_forms(v, lang) for lang in ("it", "en")}
                atype = "number"
            else:
                y = year_of(r, name)
                if y is None:
                    continue
                kw = {"it": [str(y)], "en": [str(y)]}
                atype = "year"
            if not kw.get("it") or not kw.get("en"):
                continue
            out.append({"template": name, "category": t["category"], "s": r["s"], "n": r["n"], "x": {"it": r["it"], "en": r["en"]},
                        "kw": kw, "answer_type": atype, "forms": (it_t, en_t)})
    return out


def arithmetic() -> list[dict]:
    out = []
    for a in range(10, 100):
        for b in range(10, 100):
            out.append({"template": "add", "x": {"a": a, "b": b}, "v": a + b})
    for a in range(2, 13):
        for b in range(2, 13):
            out.append({"template": "mul", "x": {"a": a, "b": b}, "v": a * b})
    for n in range(2, 13):
        out.append({"template": "sqrt", "x": {"a": n * n}, "v": n})
    for k, (ui, ue, f) in enumerate(UNITS):
        for a in range(2, 10):
            out.append({"template": "conv", "x": {"a": a, "u": k}, "v": a * f})
    for i, x in enumerate(out):
        x |= {"category": "arithmetic", "s": f"arith/{x['template']}/{i}", "n": 0, "answer_type": "number"}
    return out


def words(wt: str) -> list[dict]:
    fx = facts()
    floor = min(fx["word_level"].values())
    we = fx.get("word_entities", {})
    out = []
    for w in fx["words"]:
        en = w["en"]
        lem = [y for y in w["lemmas_it"] if y.isalpha() and y.islower()]
        if w["n"] < floor or not (en.isalpha() and en.islower()) or not lem:
            continue
        e = we.get(w["s"], {})
        it_lab = e.get("it", {}).get("label", "")
        it_word = it_lab if it_lab in lem else sorted(lem)[0]
        kw_it = list(dict.fromkeys(lem + ([it_lab] if it_lab and it_lab.isalpha() else []) + [y for y in e.get("it", {}).get("aliases", []) if usable(y, "it")]))
        kw_en = list(dict.fromkeys([en] + [y for y in e.get("en", {}).get("aliases", []) if usable(y, "en")]))
        if A4.fold(it_word) in {A4.fold(k) for k in kw_en} or A4.fold(en) in {A4.fold(k) for k in kw_it}:
            continue                                     # the same word in both languages: the answer would be in the prompt
        if in_wide(en, wt) or in_wide(it_word, wt):
            continue
        out.append({"template": "words", "category": "words", "s": w["s"], "n": w["n"], "x": {"it": en, "en": it_word},
                    "kw": {"it": kw_it, "en": kw_en}, "answer_type": "entity"})
    return out


def render_prompt(x: dict, lang: str) -> str:
    li = 0 if lang == "it" else 1
    if x["category"] == "arithmetic":
        f = ARITH[x["template"]][li]
        if x["template"] == "conv":
            u = UNITS[x["x"]["u"]][li]
            q = f.format(a=x["x"]["a"], u1=u[0], u2=u[1])
        else:
            q = f.format(**x["x"])
    elif x["category"] == "words":
        q = WORDS_T[li].format(x=x["x"][lang])
    else:
        q = x["forms"][li].format(x=x["x"][lang])
    return q + SUFFIX[lang]


def percentiles(its: list[dict]) -> None:
    by: dict[str, list[dict]] = {}
    for x in its:
        by.setdefault(x["template"], []).append(x)
    for xs in by.values():
        ns = sorted(x["n"] for x in xs)
        import bisect
        for x in xs:
            x["pct"] = bisect.bisect_left(ns, x["n"]) / len(ns)


def items() -> list[dict]:
    wt = wide_text()
    kn = knowledge(wt) + words(wt)                      # a word's item can be a knowledge subject too (copper, iron): one template keeps it
    rng = random.Random(SEED)
    seen: dict[str, list[int]] = {}
    for i, x in enumerate(kn):
        seen.setdefault(x["s"], []).append(i)
    keep = set()
    for s in sorted(seen):
        keep.add(seen[s][0] if len(seen[s]) == 1 else rng.choice(seen[s]))
    pool = [x for i, x in enumerate(kn) if i in keep] + arithmetic()
    percentiles(pool)
    out, prompts = [], set()
    by: dict[str, list[dict]] = {}
    for x in pool:
        by.setdefault(x["template"], []).append(x)
    for name in sorted(by):
        xs = sorted(by[name], key=lambda x: x["s"])
        random.Random(f"{SEED}/{name}").shuffle(xs)
        for k, x in enumerate(xs):
            lang = "it" if k % 2 == 0 else "en"
            half = "A" if (k // 2) % 2 == 0 else "B"
            if x["category"] == "arithmetic":
                kw = MK.number_forms(x["v"], lang)
            else:
                kw = x["kw"][lang]
            prompt = render_prompt(x, lang)
            if not kw or F.kw_hit(kw, prompt) or prompt in prompts:
                continue
            prompts.add(prompt)
            out.append({"id": x["s"], "lang": lang, "half": half, "category": x["category"], "template": x["template"], "pct": x["pct"], "sitelinks": x["n"],
                        "cell": x["category"], "cell_fine": f"{lang}/{x['template']}", "prompt": prompt, "must_contain_any": kw,
                        "answer_type": x["answer_type"]})
    return out


def a_sample(its: list[dict]) -> list[dict]:
    """Half A's run: knowledge up to A_PER_DECILE per (template, language, decile); arithmetic A_ARITH per (template, language); words A_WORDS per language."""
    rng = random.Random(SEED + 1)
    groups: dict[tuple, list[dict]] = {}
    for x in its:
        if x["half"] != "A":
            continue
        if x["category"] == "arithmetic":
            key, cap = (x["template"], x["lang"]), A_ARITH
        elif x["category"] == "words":
            key, cap = ("words", x["lang"]), A_WORDS
        else:
            key, cap = (x["template"], x["lang"], min(9, int(x["pct"] * 10))), A_PER_DECILE
        groups.setdefault(key, []).append(x)
        groups[key][0].setdefault("_cap", cap)
    out = []
    for key in sorted(groups):
        xs = groups[key]
        cap = xs[0].pop("_cap")
        out += sorted(rng.sample(xs, min(cap, len(xs))), key=lambda x: (x["template"], x["id"]))
    for x in its:
        x.pop("_cap", None)
    return out


def alloc(avail: dict[str, int], quota: int) -> dict[str, int] | None:
    """Equal shares across templates (remainder in name order), a shortfall moved to the others; None if the category cannot fill its quota."""
    if sum(avail.values()) < quota:
        return None
    got = {t: 0 for t in avail}
    left = quota
    while left:
        open_ = sorted(t for t in avail if got[t] < avail[t])
        share, rem = divmod(left, len(open_))
        for k, t in enumerate(open_):
            add = min(share + (1 if k < rem else 0), avail[t] - got[t])
            got[t] += add
            left -= add
    return got


def eligible(x: dict, q: float) -> bool:
    return x["category"] in ("arithmetic", "words") or x["template"] in FIXED or x["pct"] >= q - 1e-12


def decile(x: dict) -> int:
    return min(9, int(x.get("pct", 0.0) * 10))


def predict(a_scored: list[dict], b_all: list[dict], q: float) -> dict | None:
    """The panel's predicted rate at q from A: quota-weighted categories, B-share-weighted templates, and inside a template each A item
    weighted by B's eligible count over A's in its decile (B's draw is uniform over its eligible items).  se_a: the prediction's binomial
    standard error (Kish effective n per template)."""
    bc: dict[tuple, int] = {}
    for x in b_all:
        if eligible(x, q):
            k = (x["lang"], x["template"], decile(x))
            bc[k] = bc.get(k, 0) + 1
    ac: dict[tuple, int] = {}
    for x in a_scored:
        if eligible(x, q):
            k = (x["lang"], x["template"], decile(x))
            ac[k] = ac.get(k, 0) + 1
    tot, var, parts = 0.0, 0.0, {}
    for lang in ("it", "en"):
        for cat, quota in QUOTA.items():
            avail: dict[str, int] = {}
            for (l, t, _), n in bc.items():
                if l == lang and t in cat_templates(cat):
                    avail[t] = avail.get(t, 0) + n
            al = alloc(avail, quota)
            if al is None:
                return None
            ra = {}
            for t in al:
                xs = [x for x in a_scored if x["lang"] == lang and x["template"] == t and eligible(x, q)]
                w = [bc.get((lang, t, decile(x)), 0) / ac[(lang, t, decile(x))] for x in xs]
                if sum(w) > 0:
                    r = sum(wi * x["correct"] for wi, x in zip(w, xs)) / sum(w)
                    ra[t] = (r, sum(w) ** 2 / sum(wi * wi for wi in w))
            if not ra:
                return None
            n_all = sum(n for _, n in ra.values())
            pooled = (sum(r * n for r, n in ra.values()) / n_all, n_all)
            rate = sum(al[t] * ra.get(t, pooled)[0] for t in al) / quota
            v = sum((al[t] / quota) ** 2 * ra.get(t, pooled)[0] * (1 - ra.get(t, pooled)[0]) / ra.get(t, pooled)[1] for t in al)
            parts[f"{lang}/{cat}"] = {"rate": rate, "a_items_eff": n_all, "alloc": al}
            tot += quota * rate
            var += (quota / B_N) ** 2 * v
    return {"q": q, "rate": tot / B_N, "se_a": var ** 0.5, "parts": parts}


def cat_templates(cat: str) -> set[str]:
    if cat == "arithmetic":
        return set(ARITH)
    if cat == "words":
        return {"words"}
    return {n for n in TEMPLATES if facts_category(n) == cat}


def facts_category(name: str) -> str:
    return {"cap": "capitals", "geo": "geography", "sci": "science", "his": "history", "cul": "culture"}[name.split("_")[0]]


def margin(p: dict) -> float:
    """How far from T the prediction may sit so that B, judged once, stays inside the band at two standard errors of B minus prediction."""
    se = (p["se_a"] ** 2 + p["rate"] * (1 - p["rate"]) / B_N) ** 0.5
    return min(T - BAND[0], BAND[1] - T) - 2 * se


def choose(preds: list[dict]) -> dict | None:
    feas = [p for p in preds if p is not None]
    if not feas:
        return None
    best = min(feas, key=lambda p: (abs(p["rate"] - T), p["q"]))
    return best if abs(best["rate"] - T) <= margin(best) else None


def build() -> dict:
    its = items()
    chat = MK.renderer()
    a = a_sample(its)
    b = [x for x in its if x["half"] == "B"]
    man = {"cell": "S3G chatw inputs", "facts_sha256": MK.sha_bytes(FACTS.read_bytes()), "seed": SEED, "kept": len(its),
           "by_lang": {l: sum(x["lang"] == l for x in its) for l in ("it", "en")},
           "by_template": {t: sum(x["template"] == t for x in its) for t in sorted({x["template"] for x in its})}}
    old_inp = MK.INP
    MK.INP = INP
    try:
        man["files"] = {"chatwA": MK.write("chatwA", a, chat), "chatwB_all": MK.write("chatwB_all", b, chat)}
    finally:
        MK.INP = old_inp
    (INP / "all_items.json").write_text(json.dumps(its, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    man["all_items_sha256"] = F.sha256(INP / "all_items.json")
    (INP / "manifest_A.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    (INP / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "files"} | {"A": len(a), "B_all": len(b)}))
    return man


def run_ref(panel: str) -> int:
    """Logged in s3g_chat_run.json under ref/chatwA and ref/chatw (s3g_chat.run_ref's file).  Each half runs once."""
    if INPUTS_A_SHA is None or F.sha256(INP / "manifest_A.json") != INPUTS_A_SHA:
        raise SystemExit("the inputs differ from the registered build")
    cal = json.loads(CAL.read_text(encoding="utf-8")) if CAL.exists() else {}
    if (panel == "chatwA" and cal) or (panel == PANEL and "check_B" in cal):
        raise SystemExit(f"ref on {panel} already judged: it runs once")
    old = (MK.INP, MK.WORK, MK.R, MK.INPUTS_A_SHA)
    MK.INP, MK.WORK, MK.INPUTS_A_SHA = INP, WORK, INPUTS_A_SHA
    try:
        return MK.run_ref(panel)
    finally:
        MK.INP, MK.WORK, MK.R, MK.INPUTS_A_SHA = old


def score(arm: str, panel: str) -> dict:
    old = (MK.INP, MK.WORK, MK.SC)
    MK.INP, MK.WORK, MK.SC = INP, WORK, SC
    try:
        return MK.score(arm, panel)
    finally:
        MK.INP, MK.WORK, MK.SC = old


def meta(name: str) -> list[dict]:
    return [json.loads(x) for x in (INP / f"{name}_meta.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def select_b(q: dict) -> dict:
    """chatw: B's draw at the chosen q, renumbered from 0."""
    bm = meta("chatwB_all")
    lines = (INP / "chatwB_all.tsv").read_text(encoding="ascii").splitlines()
    rng = random.Random(SEED + 2)
    pick: list[int] = []
    for part, v in sorted(q["parts"].items()):
        lang, cat = part.split("/")
        for t, k in sorted(v["alloc"].items()):
            pos = [i for i, m in enumerate(bm) if m["lang"] == lang and m["template"] == t and eligible(m, q["q"])]
            pick += rng.sample(pos, k)
    keep = set(pick)
    out_l, out_m = [], []
    for i, (m, line) in enumerate(zip(bm, lines)):
        if int(line.split("\t", 1)[0]) != m["item"]:
            raise SystemExit("chatwB_all's lines and meta disagree")
        if i in keep:
            j = len(out_m)
            out_l.append(f"{j}\t{line.split(chr(9), 1)[1]}\n")
            out_m.append({**m, "item": j, "b_item": m["item"]})
    data = "".join(out_l).encode("ascii")
    mdata = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in out_m).encode("utf-8")
    (INP / f"{PANEL}.tsv").write_bytes(data)
    (INP / f"{PANEL}_meta.jsonl").write_bytes(mdata)
    rec = {"tsv_sha256": MK.sha_bytes(data), "meta_sha256": MK.sha_bytes(mdata), "items": len(out_m)}
    man = json.loads((INP / "manifest.json").read_text(encoding="utf-8"))
    man["files"][PANEL] = rec
    (INP / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    return rec


def mode_share(ms: list[dict]) -> dict:
    """The most-common-answer control: the share of the whole draw that answering each (language, template)'s most common entity answer
    would pass, a mode counted only when it repeats (one item per template is not a strategy).  Numbers and years are left to the shuffle."""
    from collections import Counter
    g: dict[tuple, Counter] = {}
    for m in ms:
        if m["answer_type"] == "entity" and m["category"] != "words":
            g.setdefault((m["lang"], m["template"]), Counter())[A4.fold(m["must_contain_any"][0]).strip()] += 1
    top = {f"{l}/{t}": c.most_common(1)[0][1] for (l, t), c in sorted(g.items())}
    per = {k: v / sum(g[tuple(k.split("/"))].values()) for k, v in top.items()}
    return {"panel": sum(v for v in top.values() if v > 1) / len(ms), "by_template": per}


def calibrate() -> dict:
    if CAL.exists():
        raise SystemExit("calibration already written: the tuning runs once")
    s = score("ref", "chatwA")
    am = meta("chatwA")
    a_sc = [dict(m, correct=bool(it["correct"])) for m, it in zip(am, sorted(s["items"], key=lambda i: i["item"]))]
    b_all = meta("chatwB_all")
    preds = [predict(a_sc, b_all, q) for q in GRID]
    ch = choose(preds)
    rec = {"T": T, "band": BAND, "knob": "sitelinks percentile within template", "ref_rate_A_all": s["correct"] / s["n"],
           "by_q": [{"q": q, "rate": p["rate"] if p else None, "se_a": p["se_a"] if p else None, "margin": margin(p) if p else None}
                    for q, p in zip(GRID, preds)],
           "by_category_A": {f"{l}/{c}": sum(x["correct"] for x in a_sc if x["lang"] == l and x["category"] == c) /
                             max(1, sum(1 for x in a_sc if x["lang"] == l and x["category"] == c)) for l in ("it", "en") for c in QUOTA}}
    if ch is None:
        rec["outcome"] = "SOURCE CANNOT REACH THE BAND"
    else:
        rec |= {"q": ch["q"], "predicted_rate": ch["rate"], "se_a": ch["se_a"], "margin": margin(ch), "parts": ch["parts"],
                PANEL: select_b(ch)}
        rec["mode_control"] = mode_share(meta(PANEL))
        rec["outcome"] = "PANEL WRITTEN" if rec["mode_control"]["panel"] <= MODE_MAX else "VOID: the most common answers pass too much"
    CAL.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("parts", "by_category_A", "mode_control")} |
                     {"mode_control": rec.get("mode_control", {}).get("panel")}))
    return rec


def shuffled_hit(other: dict, own_prompt: str, text: str) -> bool:
    """The other item's keywords in this response, leaving out those the response's own prompt holds ("12 per 7 fa 84")."""
    ks = [k for k in other["must_contain_any"] if not F.kw_hit([k], own_prompt)]
    return bool(ks) and F.kw_hit(ks, text)


def check_b() -> dict:
    cal0 = json.loads(CAL.read_text(encoding="utf-8"))
    if "check_B" in cal0:
        raise SystemExit("B already judged: it judges once")
    s = score("ref", PANEL)
    m_ = meta(PANEL)
    its = sorted(s["items"], key=lambda i: i["item"])
    n = len(its)
    shuf = sum(shuffled_hit(m_[(i + n // 2) % n], m_[i]["prompt"], it["text"]) for i, it in enumerate(its)) / n
    by_type = {}
    for t in sorted({m["answer_type"] for m in m_}):
        ix = [i for i, m in enumerate(m_) if m["answer_type"] == t]
        k = len(ix)
        hits = sum(shuffled_hit(m_[ix[(j + k // 2) % k]], m_[ix[j]]["prompt"], its[ix[j]]["text"]) for j in range(k))
        by_type[t] = {"n": k, "shuffled": hits / k, "ok": k < 50 or hits / k <= SHUFFLE_MAX}
    rate = s["correct"] / n
    rec = {"ref_rate_B": rate, "n": n, "in_band": BAND[0] <= rate <= BAND[1], "shuffled": shuf, "shuffled_by_type": by_type,
           "shuffle_ok": shuf <= SHUFFLE_MAX and all(v["ok"] for v in by_type.values()),
           "by_category_B": {f"{l}/{c}": sum(it["correct"] for it, m in zip(its, m_) if m["lang"] == l and m["category"] == c) /
                             max(1, sum(1 for m in m_ if m["lang"] == l and m["category"] == c)) for l in ("it", "en") for c in QUOTA}}
    rec["valid"] = rec["in_band"] and rec["shuffle_ok"]
    cal = cal0
    cal["check_B"] = rec
    CAL.write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "by_category_B"}))
    return rec


def selftest() -> int:
    ok = []
    ok.append(alloc({"a": 10, "b": 10}, 10) == {"a": 5, "b": 5})
    ok.append(alloc({"a": 2, "b": 10, "c": 10}, 12) == {"a": 2, "b": 5, "c": 5})
    ok.append(alloc({"a": 3, "b": 4}, 12) is None)
    ok.append(alloc({"a": 7, "b": 7, "c": 7}, 10) == {"a": 4, "b": 3, "c": 3})
    # choose: the nearest T, ties to the lower q, outside the band nothing
    ok.append(choose([{"q": 0.0, "rate": 0.5, "se_a": 0.01}, {"q": 0.5, "rate": 0.69, "se_a": 0.01}, {"q": 0.6, "rate": 0.71, "se_a": 0.01}])["q"] == 0.5)
    ok.append(choose([{"q": 0.0, "rate": 0.5, "se_a": 0.0}, None, {"q": 0.9, "rate": 0.6, "se_a": 0.0}]) is None)
    ok.append(choose([{"q": 0.0, "rate": 0.85, "se_a": 0.0}, {"q": 0.5, "rate": 0.95, "se_a": 0.0}]) is None)
    ok.append(choose([{"q": 0.3, "rate": 0.65, "se_a": 0.005}]) is None)          # inside the band but past the margin: B would miss too often
    ok.append(choose([{"q": 0.3, "rate": 0.70, "se_a": 0.06}]) is None)           # A too noisy to promise B
    # the shuffle leaves out keywords the response's own prompt holds
    ok.append(not shuffled_hit({"must_contain_any": ["12"]}, "Quanto fa 12 per 7?", "12 per 7 fa 84."))
    ok.append(shuffled_hit({"must_contain_any": ["84"]}, "Quanto fa 12 per 7?", "12 per 7 fa 84."))
    # predict on a toy: one category per language at a fixed rate gives that rate
    toy_b = [{"lang": l, "category": c, "template": sorted(cat_templates(c))[0], "pct": 0.5} for l in ("it", "en") for c in QUOTA
             for _ in range(QUOTA[c] + 5)]
    toy_a = [dict(x, correct=(k % 10) < 7) for k, x in enumerate(toy_b)]
    p = predict(toy_a, toy_b, 0.0)
    ok.append(p is not None and abs(p["rate"] - 0.7) < 0.02)
    ok.append(predict(toy_a, toy_b, 0.6) is None)                       # knowledge at pct 0.5 runs out at 0.6 (capitals' first template is
                                                                        # cap_country, off the knob; geography's is not)
    # weighting: A's decile with more B items counts more
    wb = [{"lang": l, "category": c, "template": sorted(cat_templates(c))[0], "pct": 0.05 if k < 90 else 0.95} for l in ("it", "en")
          for c in QUOTA for k in range(100)]
    wa = []
    for l in ("it", "en"):
        for c in QUOTA:
            t = sorted(cat_templates(c))[0]
            wa += [{"lang": l, "category": c, "template": t, "pct": 0.05, "correct": True}] * 5
            wa += [{"lang": l, "category": c, "template": t, "pct": 0.95, "correct": False}] * 5
    pw = predict(wa, wb, 0.0)
    ok.append(pw is not None and abs(pw["rate"] - 0.9) < 1e-9)
    # year rule
    ok.append(year_of({"dates": {"d1": [["1815-06-18T00:00:00Z", 11]]}}, "his_battle") == 1815)
    ok.append(year_of({"dates": {"d2": [["1914-07-28T00:00:00Z", 11]], "d3": [["1918-11-11T00:00:00Z", 11]]}}, "his_battle") is None)
    ok.append(year_of({"dates": {"d2": [["1914-07-28T00:00:00Z", 11]], "d3": [["1918-11-11T00:00:00Z", 11]]}}, "his_war") == 1914)
    ok.append(year_of({"dates": {"d1": [["1500-01-01T00:00:00Z", 7]]}}, "his_treaty") is None)          # a century is not a year
    ok.append(year_of({"dates": {"d1": [["-0479-01-01T00:00:00Z", 9]]}}, "his_battle") is None)
    # the real items
    its = items()
    ok.append(not any(F.kw_hit(x["must_contain_any"], x["prompt"]) for x in its))
    ok.append(len({x["prompt"] for x in its}) == len(its))
    ids = {}
    for x in its:
        if not x["id"].startswith("arith/"):
            ids.setdefault(x["id"], set()).add(x["template"])
    ok.append(all(len(v) == 1 for v in ids.values()))                                           # a subject in one template only
    wt = wide_text()
    ok.append(not any(in_wide(x["prompt"].split("«")[1].split("»")[0], wt) for x in its       # sci_symbol shows the symbol; its element's
                      if x["lang"] == "it" and "«" in x["prompt"] and x["template"] != "sci_symbol"))   # names are checked in knowledge()
    ok.append(abs(sum(x["lang"] == "it" for x in its) - sum(x["lang"] == "en" for x in its)) <= 0.05 * len(its))
    ok.append(not any(x["template"] == "sci_atomic" and int(x["must_contain_any"][0]) > 118 for x in its))
    ok.append(not any(x["template"] == "sci_star" and any(A4.fold(g) in A4.fold(x["prompt"]).split() for g in GENITIVES) for x in its))
    amb = {n: shared_labels(facts()["templates"][n]["rows"]) for n in TEMPLATES}
    ok.append(not any(x["id"] in amb[x["template"]] for x in its if x["template"] in TEMPLATES))   # no subject whose label another shares
    ok.append(all(sum(x["template"] == t for x in its) >= 20 for t in list(TEMPLATES) + list(ARITH)[:2] + ["words"]))   # no template emptied by a parse
    b_all = [x for x in its if x["half"] == "B"]
    ok.append(predict([dict(x, correct=True) for x in its if x["half"] == "A"], b_all, 0.0) is not None)     # quotas fill at q = 0
    print("selftest", "PASS" if all(ok) else "FAIL", sum(ok), "/", len(ok), "items", len(its), [i for i, v in enumerate(ok) if not v])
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
        return run_ref("chatwA" if a.half == "A" else PANEL)
    if a.cmd == "calibrate":
        return 0 if calibrate()["outcome"] == "PANEL WRITTEN" else 1
    if a.cmd == "check-b":
        return 0 if check_b()["valid"] else 1
    return selftest()


if __name__ == "__main__":
    raise SystemExit(main())
