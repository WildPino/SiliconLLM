# D-R a D256: la taratura dell'esplicita, il protocollo

2026-12-10. Domanda **D-R** del [piano](PLAN.md). E l'unico controllo, a tetto fisso, prima di chiudere D-R a nucleo
D256 ([`DR_PROC_BIG_RESULT.md`](DR_PROC_BIG_RESULT.md) §4, correzione del 2026-12-10). Applica la regola del PLAN §6:
prima di ogni sonda D-R, una taratura corta dell'esplicita.

Codice:
- `benchmarks/sparse_capacity/sc_aff.py` (famiglie, selftest 10/10 con la BPE);
- `sc_aff_calib.py` (il run, selftest PASS);
- `sc_aff_verdict.py` (la regola).

**Stato: REGISTRATO** il 2026-12-10 (commit con `REGISTERED = True`), dopo due piloti (§2).

**Domanda.** Il nucleo D256 sa eseguire una famiglia di funzioni uniche per nome quando la procedura e scritta nella
chiamata? Se no, nessuna sonda di procedure uniche puo misurare D-R su questo nucleo.

**Riga sulla tesi.** E un test di meccanismo, con un budget da test di meccanismo (≤ 11 h). Da solo non avvicina la
tesi: decide se D-R a D256 merita ancora un run.

## 1. Le due varianti, a parita di quota

| Variante | Funzione | Funzioni | Bit |
|---|---|---|---|
| affperm | y[i] = a_i · x[π[i]] + b_i (mod 10) | 40^4 × 24 | ~25,9 |
| aff | y[i] = a_i · x[i] + b_i (mod 10) | 40^4 | ~21,3 |

- a_i in {1, 3, 7, 9}, b_i in 0-9, π una permutazione delle 4 posizioni. Esempio di riga:
  `assert lin_3_2_7_0_1_5_9_9__perm_1_0_3_2("7 0 0 5") == "2 9 0 9"`.
- Sono le operazioni che la fase 4 esegue gia (somma, moltiplicazione, permutazione; esplicita di e2k 0,876), con una
  coppia di coefficienti per posizione.
- aff toglie l'indirezione di posizione, su cui D256 e caduto con σ∘π.
- **Perche aff basta per D-R:** per D-R contano funzioni uniche per nome e un'informazione totale della rubrica sopra la
  capacita della banca piccola, non i bit per nome. 32k nomi × 21,3 bit = ~0,70 Mbit, sopra K16384 (16k × 26,6 =
  ~0,44 Mbit), che discriminava (e2k 0,006, e32k 0,160).

## 2. Il run

| Voce | Valore |
|---|---|
| Partenza | e2k s0 della fase 4, checkpoint finale (passo 29.296): pesi e stato di AdamW |
| Passi | 5.500 da 16 × 512 token: 45 M token |
| Flusso | affperm 25%, aff 25%, esplicita della fase 4 12,5%, flusso della fase 4 37,5% (codice, K, P, esplicita, con le sue quote). Quote esatte: in ogni gruppo di 8 righe, 2 + 2 + 1 + 3 |
| Righe per variante | ~11,3 M token ciascuna. La fase 4 aveva 9,6 M token di esplicita e partiva da zero |
| Learning rate | costante, 3e-4 (il valore finale della fase 4) |
| Coppie di test | 2.048 per variante, (regola, input) mai emesse dal flusso (selftest); a ogni curva le prime 256 |
| Curve | ogni 500 passi: le due varianti e l'esplicita della fase 4 (512 coppie) |
| Tetto | **11 h** di orologio. Al tetto il run si ferma e fa le letture finali dove e arrivato |

- **Il tetto rispetto alle 8 h proposte:** con due varianti la quota di ciascuna si dimezza, da 50% a 25%. 5.500 passi
  al ritmo della fase 4 (6,27 s a passo) sono ~9,6 h. Il tetto di 11 h copre le curve e il contendere della macchina.
  Con meno del 25% per variante non si arriverebbe ai token di esplicita della fase 4.
- **Due piloti prima della registrazione** (200 passi; l'esplicita della fase 4 sulle 512 coppie della curva, che a
  fine fase 4 valeva 0,887):

  | Disegno | Passo 50 | 100 | 150 | 200 |
  |---|---|---|---|---|
  | Rialzo a 1e-3 e coseno, replay 50% | 0,803 | 0,727 | 0,625 | 0,633 |
  | 3e-4 costante, replay 50% | 0,838 | 0,857 | 0,779 | 0,730 |
  | **3e-4 costante, esplicita della fase 4 al 12,5%** | 0,861 | 0,906 | 0,869 | 0,885 |

  - Con le prime due il controllo sarebbe caduto sotto 0,7: il run sarebbe stato VOID per una causa nota (regola 5).
  - Il disegno registrato e il terzo.
  - Il rialzo del learning rate aiuta ad adattarsi ai dati nuovi ma aumenta la perdita di quello che il modello
    sapeva, e il replay la riduce (Ibrahim et al. 2024, arXiv 2403.08763). Qui la perdita era sull'esplicita della
    fase 4, e la cura e stata il suo replay.
  - I piloti non leggono le due varianti: a 200 passi erano tutte e due a 0.

## 3. La regola (scritta prima)

- **Controllo positivo:** l'esplicita della fase 4, a fine run, sopra 0,7. Altrimenti il run e **VOID** (lo strumento
  non legge) e non decide niente.
- **Una variante passa** se fa esatte ≥ 0,5 sulle 2.048 coppie mai allenate.
- **Si adotta la variante piu ricca che passa:** affperm se passa, altrimenti aff.
- **Se nessuna passa, conta la forma delle curve** (emendamento del 2026-12-11, registrato e pushato con il run al passo
  ~450 di 5.500, prima di qualunque lettura oltre il passo 0):
  - y¾ e l'esatta della variante all'ultima curva entro 3/4 dei passi fatti: il passo 4.000 se il run arriva a 5.500.
    E letta sulle prime 256 coppie di test. y_fine e l'esatta finale sulle 2.048 coppie. Δ = y_fine − y¾.
  - Il margine e M = max(0,02; 3 · √(y¾(1 − y¾)/256 + y_fine(1 − y_fine)/2.048); 3 · s_e4):
    - il secondo termine e l'errore di campionamento delle due letture;
    - s_e4 e la deviazione standard dell'esplicita della fase 4 alle curve dal passo 2.500 al 5.000 (6 letture da 512
      coppie). E la dispersione misurata fra letture di un'abilita che non cresce piu: comprende il rumore della
      lettura e quello dell'allenamento fra una curva e l'altra.
  - **"Non ancora"** se per almeno una variante Δ ≥ M. D-R a D256 non si chiude, e si propone all'utente il costo di
    un prolungamento. Il prolungamento riprende dal checkpoint del run e ha una sua regola, scritta prima.
  - **"Non sa"** se per tutte e due le varianti Δ < M (curve piatte). D-R a D256 e chiusa: niente altre sonde su
    questo nucleo.
  - Lo applica `sc_aff_verdict.py`, che legge le curve da `train.jsonl`.
- **Se una passa:** si propone all'utente una prova D-R come ripresa dei checkpoint e2k ed e32k della fase 4, con
  rubriche grandi di quella variante e le regole di `DR_PROC_BIG`, con le ore. Nessun run senza il via.
- **Letture, non condizioni:**
  - per token;
  - nome sbagliato (il nome di un'altra regola, contro la risposta vera: legge il nome?);
  - copia;
  - K;
  - BPB di validazione.

## 4. Cosa toglie

| Elemento | Qui | Perche |
|---|---|---|
| Rubriche con nome | no | Si chiede solo se il nucleo esegue la procedura scritta. La memoria si misura dopo, se passa |
| Secondo seed | no | Un test di meccanismo. Una soglia di 0,5 contro un controllo vicino a 0 non dipende dal seed |
| e32k | no | L'esecuzione e del nucleo, e il nucleo e lo stesso nei due bracci |

**Revisore** (regola 6): non richiesto. Meno di 10 h di GPU; la metrica e l'esplicita della fase 4 (esatte su coppie
mai allenate) su due famiglie nuove.

**Predizione:** aff passa (le operazioni per posizione sono quelle della fase 4, senza indirezione). affperm e incerta:
l'indirezione di posizione e quella che ha fatto cadere σ∘π, ma qui la permutazione e scritta per esteso come nelle
operazioni `perm` della fase 4.
