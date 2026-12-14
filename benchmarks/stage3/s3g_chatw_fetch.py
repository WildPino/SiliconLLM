"""S3G amendment 1: the facts of the generated chat panel (chatw), fetched once from Wikidata through QLever's public SPARQL endpoint
(qlever.dev/api/wikidata; query.wikidata.org times out on the scans over cities, mountains and lakes), labels and aliases of the answers
through the Wikidata API (wbgetentities), and pinned by sha256 in s3g_chatw.py.

One SPARQL query per template.  A subject needs Italian and English labels and >= FLOOR sitelinks (the popularity measure: the number of
Wikipedia language editions with an article on it).  Answers: labels, aliases (it, en) and, for people, family names.  Words: Italian noun
lexemes linked to an item (P5137).  Nothing here looks at any model's answer.

Usage: python -I benchmarks/stage3/s3g_chatw_fetch.py OUT_DIR
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "research-eval-client/1.0"
ENDPOINT = "https://qlever.dev/api/wikidata"
API = "https://www.wikidata.org/w/api.php"
API_CACHE: dict[str, dict] = {}                      # wbgetentities' answers, kept across a restart
API_CACHE_PATH = Path(".")
PREFIXES = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX wikibase: <http://wikiba.se/ontology#> "
            "PREFIX p: <http://www.wikidata.org/prop/> PREFIX psv: <http://www.wikidata.org/prop/statement/value/> "
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#> "
            "PREFIX dct: <http://purl.org/dc/terms/> PREFIX ontolex: <http://www.w3.org/ns/lemon/ontolex#> ")
FLOOR = 5
CUTS = [FLOOR, 1_000_000]
PLANETS = "wd:Q308 wd:Q313 wd:Q2 wd:Q111 wd:Q319 wd:Q193 wd:Q324 wd:Q332"
YEAR = "OPTIONAL {{ ?s p:{p}/psv:{p} [wikibase:timeValue ?{v}; wikibase:timePrecision ?{v}p] }}"

# template -> (category, kind, body).  kind 'ent': ?o is the answer entity; 'val': ?v is the answer value; 'year': ?d* dates with precision
TEMPLATES = {
    "cap_country": ("capitals", "ent", "?s wdt:P31 wd:Q3624078; wdt:P36 ?o. FILTER NOT EXISTS { ?s wdt:P576 [] }"),
    "cap_subdiv": ("capitals", "ent", "?c wdt:P31 wd:Q3624078; wdt:P150 ?s. ?s wdt:P36 ?o. FILTER NOT EXISTS { ?s wdt:P576 [] }"),
    "geo_city": ("geography", "ent", "?s wdt:P31 wd:Q515; wdt:P17 ?o. ?o wdt:P31 wd:Q3624078."),
    "geo_mountain": ("geography", "ent", "?s wdt:P31 wd:Q8502; wdt:P17 ?o. ?o wdt:P31 wd:Q3624078."),
    "geo_lake": ("geography", "ent", "?s wdt:P31 wd:Q23397; wdt:P17 ?o. ?o wdt:P31 wd:Q3624078."),
    "geo_island": ("geography", "ent", "?s wdt:P31 wd:Q23442; wdt:P17 ?o. ?o wdt:P31 wd:Q3624078."),
    "sci_symbol": ("science", "val", "?s wdt:P31 wd:Q11344; wdt:P246 ?v."),
    "sci_atomic": ("science", "val", "?s wdt:P31 wd:Q11344; wdt:P1086 ?v."),
    "sci_moon": ("science", "ent", f"?s wdt:P397 ?o. VALUES ?o {{ {PLANETS} }} ?s wdt:P31/wdt:P279* wd:Q2537."),     # moons are typed by subclass
    "sci_star": ("science", "ent", "?s wdt:P31 wd:Q523; wdt:P59 ?o."),
    "his_battle": ("history", "year", "?s wdt:P31 wd:Q178561. " + " ".join(YEAR.format(p=p, v=v) for p, v in (("P585", "d1"), ("P580", "d2"), ("P582", "d3")))),
    "his_war": ("history", "year", "?s wdt:P31 wd:Q198. " + " ".join(YEAR.format(p=p, v=v) for p, v in (("P580", "d2"), ("P582", "d3")))),
    "his_treaty": ("history", "year", "?s wdt:P31 wd:Q131569. " + " ".join(YEAR.format(p=p, v=v) for p, v in (("P585", "d1"), ("P571", "d2")))),
    "cul_book": ("culture", "ent", "?s wdt:P31 wd:Q7725634; wdt:P50 ?o."),
    "cul_painting": ("culture", "ent", "?s wdt:P31 wd:Q3305213; wdt:P170 ?o."),
    "cul_film": ("culture", "ent", "?s wdt:P31 wd:Q11424; wdt:P57 ?o."),
    "cul_opera": ("culture", "ent", "?s wdt:P7937 wd:Q1344; wdt:P86 ?o."),          # an opera is a work whose form (P7937) is opera
}


def sparql(q: str) -> list[dict]:
    req = urllib.request.Request(ENDPOINT + "?" + urllib.parse.urlencode({"query": PREFIXES + q}),
                                 headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
    for t in range(20):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=300).read().decode("utf-8"), strict=False)["results"]["bindings"]
        except urllib.error.HTTPError as e:          # the endpoint throttles: wait as long as it asks
            wait = int(e.headers.get("Retry-After") or 60) + 5 if e.code == 429 else 30 * (t + 1)
            print("retry", t, e.code, "wait", wait, flush=True)
            time.sleep(wait)
        except Exception as e:                       # noqa: BLE001
            print("retry", t, str(e)[:200], flush=True)
            time.sleep(30 * (t + 1))
    raise SystemExit("query failed twenty times")


def qid(b: dict, k: str) -> str | None:
    """An item's id, or None for anything else (an "unknown value" comes back as a blank-node IRI)."""
    v = b[k]["value"].rsplit("/", 1)[1] if k in b and b[k]["type"] == "uri" else None
    return v if v and re.match(r"^Q\d+$", v) else None


def subjects(body: str, kind: str) -> list[dict]:
    sel = {"ent": "?o", "val": "?v", "year": "?d1 ?d1p ?d2 ?d2p ?d3 ?d3p"}[kind]
    rows = []
    for lo, hi in zip(CUTS, CUTS[1:]):                   # one range: QLever runs the whole scan at once
        q = (f"SELECT ?s ?n ?sit ?sen {sel} WHERE {{ {body} ?s wikibase:sitelinks ?n. FILTER(?n >= {lo} && ?n < {hi}) "
             "?s rdfs:label ?sit. FILTER(LANG(?sit) = 'it') ?s rdfs:label ?sen. FILTER(LANG(?sen) = 'en') }")
        rows += sparql(q)
        time.sleep(5)
    out: dict[str, dict] = {}
    for b in rows:
        s = qid(b, "s")
        r = out.setdefault(s, {"s": s, "n": int(b["n"]["value"]), "it": b["sit"]["value"], "en": b["sen"]["value"], "o": [], "v": [], "dates": {}})
        if kind == "ent" and qid(b, "o") is None:
            r["o"].append(None)                          # an unknown answer: the subject is dropped by the build
        elif kind == "ent" and qid(b, "o") not in r["o"]:
            r["o"].append(qid(b, "o"))
        if kind == "val" and b["v"]["value"] not in r["v"]:
            r["v"].append(b["v"]["value"])
        if kind == "year":
            for k in ("d1", "d2", "d3"):
                if k in b:
                    r["dates"].setdefault(k, [])
                    d = [b[k]["value"], int(b[k + "p"]["value"])]
                    if d not in r["dates"][k]:
                        r["dates"][k].append(d)
    return sorted(out.values(), key=lambda r: r["s"])


def wbget(ids: list[str]) -> dict:
    """Labels and aliases (it, en) from the Wikidata API (wbgetentities, 50 ids a call)."""
    out: dict[str, dict] = {i: API_CACHE[i] for i in ids if i in API_CACHE}
    ids = [i for i in ids if i not in API_CACHE]
    for k in range(0, len(ids), 50):
        url = API + "?" + urllib.parse.urlencode({"action": "wbgetentities", "ids": "|".join(ids[k:k + 50]), "props": "labels|aliases",
                                                  "languages": "it|en", "format": "json", "maxlag": "5"})
        for t in range(20):
            try:
                ents = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120).read().decode("utf-8"))["entities"]
                break
            except urllib.error.HTTPError as e:      # throttled: wait as long as it asks
                print("retry api", t, e.code, flush=True)
                time.sleep(int(e.headers.get("Retry-After") or 10 * (t + 1)) + 2)
            except Exception as e:                   # noqa: BLE001
                print("retry api", t, str(e)[:120], flush=True)
                time.sleep(10 * (t + 1))
        else:
            raise SystemExit("the API failed twenty times")
        for i, e in ents.items():
            out[i] = {lang: {"label": (e.get("labels", {}).get(lang) or {}).get("value", ""),
                             "aliases": [x["value"] for x in e.get("aliases", {}).get(lang, [])], "family": []} for lang in ("it", "en")}
        if k % 5000 == 0:
            print("entities", k, len(out), flush=True)
            API_CACHE.update(out)
            API_CACHE_PATH.write_text(json.dumps(API_CACHE, ensure_ascii=False), encoding="utf-8")
        time.sleep(1)
    API_CACHE.update(out)
    API_CACHE_PATH.write_text(json.dumps(API_CACHE, ensure_ascii=False), encoding="utf-8")
    return out


def entities(ids: list[str], people: list[str] | None = None) -> dict:
    """labels and aliases (it, en) of the answer entities; family names (P734) of the people, by QLever in batches of 400 (a GET URL)."""
    out = wbget(ids)
    fam: dict[str, set[str]] = {}
    people = people or []
    for k in range(0, len(people), 400):
        vals = " ".join("wd:" + i for i in people[k:k + 400])
        for b in sparql(f"SELECT ?o ?f WHERE {{ VALUES ?o {{ {vals} }} ?o wdt:P734 ?f. }}"):
            if qid(b, "f"):                              # an unknown family name is not a keyword
                fam.setdefault(qid(b, "o"), set()).add(qid(b, "f"))
        print("family", k + 400, len(fam), flush=True)
        time.sleep(10)
    fl = wbget(sorted({f for v in fam.values() for f in v}))
    for o, fs in fam.items():
        for lang in ("it", "en"):
            out[o][lang]["family"] = sorted({fl.get(f, {}).get(l, {}).get("label", "") for f in fs for l in ("it", "en")} - {""})
    return out


def words() -> list[dict]:
    rows = sparql("SELECT ?i ?n ?lemma ?ien WHERE { ?l dct:language wd:Q652; wikibase:lexicalCategory wd:Q1084; wikibase:lemma ?lemma; "
                  "ontolex:sense ?sn. ?sn wdt:P5137 ?i. ?i wikibase:sitelinks ?n. FILTER(?n >= 50) ?i rdfs:label ?ien. FILTER(LANG(?ien) = 'en') }")
    out: dict[str, dict] = {}
    for b in rows:
        i = qid(b, "i")
        r = out.setdefault(i, {"s": i, "n": int(b["n"]["value"]), "en": b["ien"]["value"], "lemmas_it": []})
        if b["lemma"]["value"] not in r["lemmas_it"]:
            r["lemmas_it"].append(b["lemma"]["value"])
    return sorted(out.values(), key=lambda r: r["s"])


def main() -> int:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"fetched": time.strftime("%Y-%m-%d"), "endpoint": ENDPOINT, "api": API, "floor": FLOOR, "templates": {}}
    global API_CACHE_PATH
    API_CACHE_PATH = out_dir / "api_cache.json"
    if API_CACHE_PATH.exists():
        API_CACHE.update(json.loads(API_CACHE_PATH.read_text(encoding="utf-8")))
    cache = out_dir / "subjects_cache.json"             # the subject scans, kept across a restart (the endpoint throttles)
    done = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    for name, (cat, kind, body) in TEMPLATES.items():
        if name not in done:
            done[name] = {"category": cat, "kind": kind, "body": body, "rows": subjects(body, kind)}
            cache.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            time.sleep(5)
        if done[name]["body"] != body:
            raise SystemExit(f"the cached {name} was fetched with another query")
        for r in done[name]["rows"]:                     # an "unknown value" answer (a blank node) is None: the build drops the subject
            r["o"] = [o if o and re.match(r"^Q\d+$", o) else None for o in r["o"]]
        res["templates"][name] = {k: done[name][k] for k in ("category", "kind", "rows")}
        print(name, len(done[name]["rows"]), flush=True)
    res["subject_entities"] = entities(sorted({r["s"] for r in res["templates"]["sci_symbol"]["rows"]}))    # the elements are sci_symbol's answers
    ids = sorted({o for t in res["templates"].values() for r in t["rows"] for o in r["o"] if o})
    people = sorted({o for n in ("cul_book", "cul_painting", "cul_film", "cul_opera") for r in res["templates"][n]["rows"] for o in r["o"] if o})
    res["entities"] = entities(ids, people)
    res["words"] = words()
    lvl = sparql("SELECT ?i ?n WHERE { VALUES ?i { wd:Q7075 wd:Q35473 } ?i wikibase:sitelinks ?n }")
    res["word_level"] = {qid(b, "i"): int(b["n"]["value"]) for b in lvl}       # stage 1's words: library (Q7075), window (Q35473)
    wid = sorted({w["s"] for w in res["words"]})
    res["word_entities"] = entities(wid) if wid else {}
    p = out_dir / f"facts_{time.strftime('%Y%m%d')}.json"
    p.write_text(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", p, "words", len(res["words"]), "level", res["word_level"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
