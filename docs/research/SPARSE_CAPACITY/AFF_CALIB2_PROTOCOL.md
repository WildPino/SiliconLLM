# D-R a D256: la taratura dell'esplicita v2 (flusso a tre parti), il protocollo

2026-12-14. Domanda **D-R** del [piano](PLAN.md). E l'esperimento che manca prima di chiudere D-R a nucleo D256.

- La taratura AFF ([AFF_CALIB_RESULT](AFF_CALIB_RESULT.md)) e finita NON SA; D-R a D256 e stata chiusa.
- Il test di meccanismo ([ATTN_MECH_RESULT](ATTN_MECH_RESULT.md)) ha trovato perche aff non si impara da sole regole
  piene: y = a·x + b e uniforme dato ogni sottoinsieme senza x e b insieme (struttura delle parita). Con righe in tre
  parti (b = 0, a = 1, piena) il controllo rope e passato a 1,000 ([ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)).
- La stessa diagnosi vale per la taratura AFF: la caduta a D256 puo venire dal flusso e non dal nucleo. Il test di
  meccanismo non l'ha separato, perche gli ibridi da zero non hanno imparato nemmeno a copiare (registrato INCOMPLETO).
  Il nucleo della fase 4 e sano: residuo sotto ~150 a ogni strato.

Codice:
- `benchmarks/sparse_capacity/sc_aff_calib2.py`: il run, selftest PASS (10/10 famiglie + 10/10 run);
- `sc_aff_verdict2.py`: la regola, selftest 9/9.

**Stato: REGISTRATO** il 2026-12-14 (commit con `REGISTERED = True`), dopo il revisore (§4). Si lancia a GPU libera da
S3G: dry di 300 passi, run, verdetto.

**Domanda.** Con le parti facili nel flusso, il nucleo D256 della fase 4 esegue aff, scritta per esteso nella
chiamata?

**Riga sulla tesi.** E un test di meccanismo, con il budget della prima taratura (≤ 11 h). Decide se D-R a D256 e
chiusa per il nucleo o per il flusso.

## 1. Cosa cambia rispetto alla taratura AFF

| Voce | Taratura AFF | v2 |
|---|---|---|
| Righe aff | solo regole piene | per riga, a caso: b = 0 (y = a·x), a = 1 (y = x + b), piena |
| Famiglie | affperm 25%, aff 25% | aff 50% (le due righe di affperm su 8 vanno ad aff) |
| Token di aff | 11,3 M, tutti pieni | 22,5 M, ~7,5 M pieni |
| Letture | esatte, token, nome sbagliato, copia, K, BPB | le stesse, piu l'esatta per cifra (anche col nome sbagliato) |

- **Il resto e uguale:**
  - partenza da e2k s0 della fase 4 (passo 29.296, pesi e AdamW);
  - 5.500 passi da 16 × 512 token (45 M);
  - esplicita della fase 4 al 12,5% e flusso della fase 4 al 37,5% come replay, in quote esatte per gruppo di 8 righe;
  - learning rate costante a 3e-4;
  - le stesse 2.048 coppie di test aff (regola piena, input), mai emesse dal flusso, escluse anche dopo la
    trasformazione in parte;
  - curve ogni 500 passi sulle prime 256 coppie e sull'esplicita della fase 4 (512 coppie).
- **Tetto: 11 h** di orologio (la prima taratura ha fatto 5.500 passi in 9,92 h). Al tetto il run si ferma e fa le
  letture finali dove e arrivato.
- **Perche solo aff:**
  - con affperm le righe piene di aff sarebbero la meta, ~3,75 M token: e l'obiezione bloccante del revisore del test
    di meccanismo;
  - la caduta da capire e quella di aff. Nella prima taratura aff e affperm erano uguali (0,007); l'ultima cifra era
    sempre giusta, le altre ~0,21.

## 2. La regola (scritta prima)

- **Controllo positivo:** l'esplicita della fase 4, a fine run, sopra 0,7. Altrimenti **VOID**: lo strumento non legge e
  il run non decide niente.
- **Esegue** se aff fa esatte ≥ 0,5 sulle 2.048 coppie mai allenate (esatta = ogni token della risposta, come nella
  prima taratura).
- **Prima del run, un dry di 300 passi** (non una misura): se l'esplicita della fase 4 sulle sue 512 coppie non resta
  sopra 0,7, la catena si ferma prima del run.
- **Se non passa, conta la forma della curva**, con la regola della prima taratura (emendamento del 2026-12-11):
  - y¾ = esatta all'ultima curva entro 3/4 dei passi fatti (passo 4.000), sulle prime 256 coppie; y_fine = esatta
    finale sulle 2.048; Δ = y_fine − y¾;
  - margine M = max(0,02; 3 · √(y¾(1 − y¾)/256 + y_fine(1 − y_fine)/2.048); 3 · s_e4), con s_e4 la deviazione standard
    dell'esplicita della fase 4 alle curve dal passo 2.500 al 5.000;
  - **in piu (v2):** la media delle cifre 1-3, con lo stesso y¾, y_fine e lo stesso margine (errore standard per
    item, 256 e 2.048). L'esatta e circa il prodotto delle cifre: le cifre 1-3 da 0,21 a 0,33 la muovono di ~0,027,
    sotto il margine della prima taratura;
  - **"Non ancora"** se l'esatta o la media delle cifre 1-3 sale di almeno il suo margine; **"Non sa"** se nessuna
    delle due sale.
- **Esiti per D-R** (li stampa `sc_aff_verdict2.py`):
  - **esegue:** la chiusura di D-R a D256 diventa "chiusa per il flusso, non per il nucleo". Si propone all'utente una
    prova D-R economica dai checkpoint e2k ed e32k della fase 4, con le parti facili nel flusso, con le ore. Nessun
    run senza il via;
  - **non sa:** D-R a D256 resta chiusa, anche con il flusso a tre parti; D-R va alla fase 6;
  - **non ancora:** D-R a D256 non e decisa; si propone il costo di un prolungamento, con una sua regola scritta prima;
  - **VOID:** non decide niente.
- **Letture, non condizioni:**
  - esatta per cifra, anche con il nome sbagliato;
  - esatta sulle coppie di test la cui regola il flusso non ha mai emesso (con un altro input succede a ~7% delle
    regole);
  - token, nome sbagliato, K, BPB di validazione; la quota delle coppie di test con y = x (non una lettura del
    modello).
- **Ambito di un NON PASSA:** lr costante 3e-4, 45 M token, ripresa di e2k. **Ambito di un PASSA:** cambiano tre cose
  insieme (le parti, aff da 25% a 50%, niente affperm); la prova D-R che segue le riproduce tutte e tre, o dice perche
  no.

## 3. Cosa toglie

| Elemento | Qui | Perche |
|---|---|---|
| affperm | no | Dimezzerebbe le righe piene di aff (§1). Se aff esegue, l'indirezione si prova nella prova D-R che segue |
| Secondo seed | no | Test di meccanismo; una soglia di 0,5 contro 0,007 della prima taratura non dipende dal seed |
| e32k | no | L'esecuzione e del nucleo, uguale nei due bracci |
| Pilota sulle cifre | no | Al suo posto il dry di 300 passi sul controllo (§2). La regola delle cifre 1-3 legge il progresso a fine run |
| Righe in parti nel test | no | Il test resta sulle sole regole piene, come nella prima taratura |

**Predizione: incerta.**
- **A favore:** nella prima taratura l'ultima cifra era gia a 1,000 e le altre ~0,21, sopra il caso. Con b = 0 il
  gradiente ha un termine basso da cui partire, come nel pilota rope (0,969).
- **Contro:** il braccio del test di meccanismo piu vicino all'attenzione del nucleo (attn: senza codifica di
  posizione, stesso flusso a tre parti) ha fatto 0,007, ~0,27 per cifra. Ha eseguito solo il braccio con RoPE.
- **Cosa decide un NON SA** (regola 5): D-R a D256 resta chiusa anche con il flusso corretto, e D-R va alla fase 6. Alla
  scelta del nucleo della fase 6 si propone di leggere aff, con il flusso a tre parti, su ogni nucleo del confronto sul
  testo, e di provare l'attenzione con la codifica di posizione.

## 4. Revisore (sotto-agente fresco, 2026-12-14)

| # | Obiezione | Risposta |
|---|---|---|
| 1 | **Bloccante.** La regola della curva puo chiudere mentre il nucleo impara: l'esatta e circa il prodotto delle cifre (0,21³ ≈ 0,009 contro 0,007 letta), e le cifre 1-3 da 0,21 a 0,33 la muovono di ~0,027 < M = 0,033 | Accolta: "non ancora" anche se la media delle cifre 1-3 sale del suo margine (§2), con due casi nel selftest |
| 2 | **Bloccante** (regola 5). La predizione "passa" viene dal pilota rope; il braccio attn (senza posizione, come l'attenzione del nucleo) ha fatto 0,007; NON PASSA lascia tutto com'e | Accolta: predizione incerta, e un NON SA ora porta una proposta per la fase 6 (§3). Il pilota da 1,8 h non e stato preso: la regola delle cifre legge lo stesso progresso a fine run |
| 3 | Tre cambi insieme (parti, quota di aff, niente affperm); NON PASSA vale solo per lr 3e-4 e 45 M token | Accolta: ambiti in §2 |
| 4 | L'esposizione (~7,5 M token pieni) non e un difetto: rope ne ha usati ~3,4 M; togliere affperm e coerente con la prima taratura | Nessun cambio |
| 5 | L'esclusione e per coppia, non per regola (~7% delle regole di test compare con un altro input); `ctl_copy` e una quota del test, non un controllo | Accolta: lettura dell'esatta sulle regole mai emesse; `ctl_copy` rinominata `base_y_eq_x` |
| 6 | Il controllo non ha pilota; i contesti di test hanno solo regole piene | Accolta: dry di 300 passi con soglia 0,7 sul controllo prima del run (§2) |
| 7 | Codice: quote, parti, esclusione, ripristino, DIGIT_POS, esatta, soglie, percorsi e REGISTERED corretti | Nessun cambio |
