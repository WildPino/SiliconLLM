# Stage 3, S3G amendment 1: the new chat panel generated in stage 1's form, tuned on one knob. PROTOCOL

Date: 2026-12-14. Branch `research/chatbot50`. Amends the S3G protocol (`8ff1557`) in its Part 1 only; Part 2 (the organs' codes) and the
lines are unchanged. Code: `benchmarks/stage3/s3g_chatw_fetch.py`, `s3g_chatw.py`, `s3g_cell.py` (new panel = chatw).

**This is the last attempt at the panel.** If the reference's rate on this panel's judging half falls outside the band, stage 1's label stays
NOT DECLARED and S3G reads the wide panel and the codes only.

## Why: Mintaka's panel is VOID under its own rule

The registered rule (`s3g_chat.py`, unchanged) ran as written:
- ref on Mintaka half A: 40.3% (7,145 items), against 70% on stage 1's chat;
- the one cell near T was history/generic, 64.8% on A (250 items), inside [62.5, 77.5];
- on half B the same cell read **60.4% (125/207): outside the band, the panel is VOID**. Trivial control 0.0%.

A to B differs by 4.4 points, z 0.97, inside noise. But picking the best of 16 cells on A also biases A upward, and the rule did not correct
for that. The registered expected rate (64-72%) missed. Looked at on A only: entity popularity (Wikidata sitelinks) does not rescue Mintaka. Its
most popular decile reads 52%. Mintaka is hard because its questions are composite.

## What was decided (2026-12-14)

- Tuning by **a single knob, at the centre of the band on A**; B judges once.
- PopQA alone was refused: pure fact recall in place of chat would make recall 3 panels of 6 and change what the label measures.
- The new set keeps **stage 1's chat form**:
  - the same 7 categories in the same proportions;
  - half Italian, half English;
  - the same response and language rule.
- **Sources:**
  - knowledge categories are generated from Wikidata, with the entity's popularity as the only knob;
  - arithmetic and words are generated at the original panel's level;
  - PopQA may serve as a source of facts inside the categories. It is not used here: its popularity is page views, a second measure, and so a
    second knob.

## Items (`s3g_chatw.py`, written before any run; nothing removed after it)

**Form.** Seven categories with `a4_chat_panel_v2_ext.json`'s proportions. Stage 1's 40 items carry no category, and S3F's 360 do. Per
language the panel holds:

| Category | Items | Templates |
| --- | ---: | --- |
| capitals | 60 | the capital of a country; the capital of a first-level subdivision (P150 of a sovereign state) |
| science | 60 | the element with a given symbol; an element's atomic number; a moon's planet; a star's constellation |
| arithmetic | 50 | a + b (10-99); a × b (2-12); the square root of n² (n 2-12); unit conversions (2-9 hours, minutes, days, weeks) |
| culture | 50 | a literary work's author; a painting's painter; a film's director; an opera's composer |
| history | 50 | the year of a battle; the start year of a war; the year a treaty was signed |
| words | 50 | an English noun to Italian (IT items), an Italian noun to English (EN items) |
| geography | 40 | the country of a large city, a mountain, a lake, an island |

The judging panel holds 720 items: 360 IT and 360 EN. Every prompt ends in S3F's suffix (" Rispondi con una frase completa." / " Answer in a
full sentence."). The pass rule is stage 1's: a keyword (whole word, case- and accent-folded), the language by the stop-word rule, and an end on
a stop ID within 256 tokens.

**Facts.**
- Fetched once (`s3g_chatw_fetch.py`):
  - the subject scans through QLever's public Wikidata endpoint (query.wikidata.org times out on cities, mountains and lakes);
  - labels and aliases through the Wikidata API;
  - family names (P734) of the answer people, in batches over those people only.
- Pinned: `facts_20261214.json` sha256 **`5e0fcbd0…c0b422`** (full hash in `s3g_chatw.py`).
- A subject needs Italian and English labels and at least 5 sitelinks.

**Keywords.** These are in the item's language only, as in stage 1 ("lisbona"; Mintaka's IT items also took English labels):
- **entities:** the answer's label, its aliases and people's family names. An alias or family name needs at least 4 letters or digits and must
  not be a stop word. S3G's floor was 3; here the 3-letter aliases are mostly codes that are also words (Her, Del, Per for constellations,
  CHI for Chile). A family name counts only if it belongs to one answer person in the template (not Bellini, Strauss, Smith);
- **numbers:** S3G's forms (digits, plus the word for 0-20 unless it is a common word);
- **years:** a CE year with precision of a year or finer, and only one candidate. Battles use P585, else P580 when P582 is absent or in the
  same year; wars use P580; treaties use P585, else P571.

**Words.**
- Italian noun lexemes are linked to an item (P5137). Both words must be single, lowercase and alphabetic.
- The level is stage 1's own: no rarer than the less sitelinked of its two translation items, library (Q7075) and window (Q35473); the floor is
  **158** sitelinks (window; library has 208). 280 pairs pass.
- A pair whose two words match is out (the answer would be in the prompt).

**Out.**
- an item whose subject's label appears in a prompt of the wide panel (the panels stay disjoint);
- a keyword inside its own prompt;
- a repeated prompt;
- a subject that more than one template uses (a seeded draw keeps one);
- a subject whose label, in either language, another subject of its template shares ("Treaty of Madrid", "Self-portrait"). Dropped:
  6,911 films, 950 paintings, 441 battles, 266 books, 213 islands, 99 treaties, the rest under 140 each;
- a star whose name holds a constellation's Latin name or genitive, its IAU abbreviation, or its answer's label ("56 Orionis", "Xi Piscium"):
  1,186 of 1,444. Those items carry their answer.

**Split.** Per template, a seeded shuffle gives each subject one language and one half: A tunes, B judges. Kept: **69,257** items; per template
counts are in `manifest_A.json` (sha256 **`5e3239ba…07b17`**). Elements: symbols of 1-2 letters and atomic numbers 1-118 (the
rest are unnamed or hypothetical); a subject that is both an element and a word's item goes to one template.

## The knob and the tuning (half A, the reference only, the set and never an item)

**Knob:** a subject's sitelinks as a percentile within its template. Percentiles are used because templates live on different scales: countries
sit near 300, paintings near 10. At knob q the knowledge items are those at percentile ≥ q. Arithmetic, words and three small templates of
subjects that are all popular (countries' capitals, element symbols, atomic numbers: at least 56 and 128 sitelinks) do not move. On the knob,
those three would turn the mix toward the harder templates as q rose, against the knob's direction.

**Half A's run:** **1,909** items, run once by ref:
- knowledge: up to 6 per (template, language, percentile decile);
- arithmetic: 15 per (template, language);
- words: 50 per language.

**Prediction at q,** for q = 0, 0.05, …, 0.95:
- the panel's rate is predicted from A;
- each (language, category) is weighted by its quota;
- each template is weighted by its share of B's draw at q: equal shares, with a shortfall moved to the category's other templates;
- inside a template, each A item is weighted by B's eligible count over A's in its decile, since B's draw is uniform over its items;
- the prediction's standard error comes from A's binomial variance, with a Kish effective n per template;
- a template without A items at q takes its category's pooled A rate;
- a q at which a category cannot fill its quota from B is infeasible. With this build q = 0 … 0.60 are feasible (science runs short above).

**Choice:** the feasible q nearest T = 70% (ties: the lower q). Its predicted rate must lie within T ± (7.5 − 2·SE) points. SE is the standard
error of B minus the prediction: A's and B's 720 items together, about 2.3, so the window is about [67, 73]. Otherwise the outcome is SOURCE
CANNOT REACH THE BAND. A prediction at the band's edge would send B outside about a third of the time, on the last attempt. A single monotone knob over a pool of hundreds of items per point leaves little room for the best-of-many selection that
sank Mintaka's cell.

**Judging half:**
- B's draw at the chosen q: 720 items in the quotas, by a seeded draw;
- ref runs it once;
- ref's rate must be inside [62.5, 77.5];
- the trivial control (each response scored against the keywords of the item n/2 away, within its answer type) must pass ≤ 5%. A keyword
  that the response's own prompt holds does not count ("12 per 7 fa 84" against an item whose answer is 12).

Before B runs, a model-free control on B's draw: answering each (language, template)'s most common entity answer must pass ≤ 10% of the 720
items, with a mode counted only when it repeats. On simulated draws at q = 0 … 0.60 it reads 5.5-7.6%; moons are the trivial template (50-78%
orbit one planet, 18 items per language). The definition was fixed after this model-free count and before ref ran.

Otherwise the panel is VOID and stage 1's label is NOT DECLARED. Nothing is re-tuned on B.

## What changes in the cell

- **New panel:** `s3g_cell.py`'s new panel is chatw. Mintaka's chatm stays in the verdict as VOID (`mintaka_panel`).
- **Clustered CI:** the new panel's clustered CI resamples by (language, template), where Mintaka's resampled by fine cell.
- **Split reading (`new_split`):** the panel reaches 70% through less popular facts, so its error ratio partly re-measures recall. Each arm's
  error ratio on chatw is reported on knowledge (the five Wikidata categories) and on the rest (arithmetic and words), per category, with the
  arm's failure ratio on recall (nq, tqa) beside. A chat-gap reading of r uses the rest, or compares r with the recall ratio.
- **Chain phase 1:** chatw's selftest, ref on A, calibrate, ref on B, check-b, then sx3+V on chatw.
- **Unchanged:** the GPU phase, the arms, and every line and gate.
- **Relaunch:** the running chain (PID 7780, waiting for the GPU) is stopped and relaunched on this commit. Its finished outputs (Mintaka's runs)
  are kept and not redone.

## What this takes from the design (rule 1)

- Stage 1's opposites ("the opposite of caldo") have no structured source; words are translations only.
- S3F's "words" items mixed in facts (seasons, the number of continents). Here words means translations, and facts belong to their own
  categories.
- Arithmetic keeps the original panel's four operation forms. The fact-like counts (days in a leap year, a hexagon's sides) are dropped.
- Italian items are templated phrasings with Wikidata's Italian labels, where Mintaka had a professional translation. A clumsy phrasing makes
  an item harder in Italian only, and the language split per category shows it.
- One question form per template. Stage 1's prompts were each worded by hand.
- **Difficulty comes from obscurity, not from head facts.** Stage 1's 40 items are head facts that ref missed by form or by a wrong answer;
  here arithmetic and words (28% of the panel) sit near the top, so the knowledge items reach about 60% through less popular subjects. This
  panel's label reads closer to recall than stage 1's did; the split reading above is how it is kept apart.
- **720 judging items, not S3G's 1,000.** The quotas at twice S3F's size give 720; the SE of a 70% rate is 1.7 points against 1.45.
- Aliases of 3 characters are out (USA, UK): an answer that uses only such a form fails.

## Literature (rule 2, read in the source)

- **Mallen et al. 2023** (PopQA, ACL; arXiv 2212.10511):
  - popularity is Wikipedia monthly page views (§3.2);
  - "LMs struggle with less popular factual knowledge", with a positive correlation "for almost all relationship types" (§4.2);
  - known failure: relations like country and sport show high accuracy with low correlation ("models may exploit surface-level clues"). The
    knob may barely move capitals and geography, and the tuning then rests on the other categories. The A run shows this per category.
- **Kandpal et al. 2023** (ICML; arXiv 2211.08411):
  - accuracy rises with the count of pretraining documents that hold both the question and the answer entity;
  - known failure: popularity of a single entity stops tracking accuracy for rare pairs (§3.1).
  - Sitelinks are a proxy of a proxy. The A run is its test: if the rate does not cross T over q, the source cannot reach the band.

## Trivial control (rule 3)

- S3G's shuffle within the answer type (entity, number, year), without the keywords the response's own prompt holds. On Mintaka: 0.0%.
- The most common answer per template, on B's draw and model-free, ≤ 10% (above).

## Predictions

Written before ref runs on A.
- **The knob moves the rate.** Knowledge at q = 0 reads well under 50% (films and cities with 5 sitelinks); the rate rises with q in culture,
  history and science. Capitals and geography move least (Mallen's country relation). Arithmetic and words sit above 85% at every q.
- **The tuning reaches the window, with q between 0.35 and 0.60.** The main risk is the top of the knob: q stops at 0.60, and a film at its
  template's 60th percentile is still obscure. About two chances in five that the outcome is SOURCE CANNOT REACH THE BAND.
- **B lands within two SE (about 4.6 points) of the predicted rate,** so inside the band. The chosen q is the nearest to T and not the best
  of many cells: no winner's curse.
- **sx3+V on the new panel:** unchanged from S3G's desk forecast. It is not inside on the new panel (r 1.43 gives -4.88; the chat gate fails).
- **Decision on a FAIL (rule 5):** B outside the band, or no feasible q in it, leaves stage 1's label NOT DECLARED, and S3G reads the wide
  panel and the codes. That is decided now.

## Thesis line (rule 4)

Unchanged from S3G. This panel decides only whether stage 1's label can be declared for sx3+V and sx3+V+codes. No outcome moves the thesis by
itself.

## Cost

CPU only:
- ref on A: about 1.0 h (1,909 items at Mintaka's 1.85 s per item);
- ref on B (720 items): about 0.4 h;
- sx3+V on B: about 0.5 h;
- later, m2v and codes on B: about 1 h.

No GPU beyond S3G's own.

## Reviewer's objections and answers (rule 6)

A fresh reviewer read the thesis, S3G, this amendment, the code and the built inputs. It verified that the split, the dedup, the A sample,
`select_b` and the disjointness match the text. Eleven objections, all taken; the build was redone and re-pinned after them.

| # | Objection | Answer |
| --- | --- | --- |
| 1 | The knob makes a long-tail recall panel; r on it re-measures nq/tqa, and r ≥ 1.3 would misfire S3G's chat lever | Stated in rule 1; `new_split` reports r on knowledge and on the rest, per category, beside the recall ratio |
| 2 | 253 of 360 IT stars in B carry their answer (Latin genitive) | Stars named after a constellation dropped in both languages (1,186) |
| 3 | Shared labels make films, paintings, battles, treaties unanswerable (7-12%) | Subjects with a label shared in their template dropped (above) |
| 4 | Fallback shares make q change the mix: capitals and elements, all popular, leave as q rises | Capitals of countries, symbols and atomic numbers taken off the knob (capitals 30/30 at every q) |
| 5 | The top feasible q is 0.65, not 0.70 | Recomputed after the fixes: 0.60 |
| 6 | No margin: a prediction at 64% passes, B misses a third of the time; 3.5 points is 1.5 SE, not 2 | Window T ± (7.5 − 2·SE) with SE from A and B; the prediction text corrected |
| 7 | Shared family names (Bellini, Strauss, Smith) let a wrong relative pass | Family names unique among the template's answer people only |
| 8 | The shuffle cannot fire; the real trivial baseline is the most common answer; numbers restated from the prompt risk the 5% | Most-common-answer control ≤ 10% before B; the shuffle leaves out keywords of the own prompt |
| 9 | A's deciles are not weighted to B's | A items weighted by B count / A count per decile |
| 10 | 720 items instead of 1,000 is a silent loss | Listed in rule 1 with its SE |
| 11 | chatw's ref runs log in Mintaka's run file; B can be re-run | The log keys (`ref/chatwA`, `ref/chatw`) are stated; ref on A, ref on B and check-b refuse a second run |

Stated as limits: a treaty's P571 can differ from its signing; any year in a response passes; English titles inside Italian prompts touch the
language rule on 1-3.5% of items.
