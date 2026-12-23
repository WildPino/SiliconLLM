# Test di meccanismo delle attenzioni: run VOID, ricetta corretta

2026-12-12. Protocollo: [ATTN_MECH_PROTOCOL](ATTN_MECH_PROTOCOL.md). Run del 2026-12-11 sul commit aaefd1a.

## 1. Cosa dice il run

- **VOID per regola:** il controllo positivo (rope, RoPE a tutti gli 8 strati) non esegue aff. La catena si e fermata
  dopo rope (0,29 h); gli ibridi non sono partiti.

| Lettura (rope, passo 3.000) | aff | affperm |
|---|---|---|
| Esatte su 2.048 coppie di test | 0,000 | 0,000 |
| Per cifra | 0,105 / 0,102 / 0,106 / 0,107 | 0,105 / 0,096 / 0,104 / 0,104 |
| Nome di un'altra regola | 0,000 | 0,000 |

- **Loss piatta a 0,78 dal passo 100.** Loss per token dal checkpoint finale (`diag_token_loss.txt`):
  - le cifre della risposta stanno a **2,303 = ln 10**: il modello da le frequenze delle cifre e ignora regola e
    ingresso;
  - la parte di formato e nota (0,000);
  - le cifre della permutazione scendono ln 4 → ln 3 → ln 2 → 0: il ripescaggio in contesto il modello lo sa fare.

## 2. Perche: nessuna parte del calcolo abbassa la loss da sola

- Con a e b uniformi, y = a·x + b (mod 10) e uniforme dato ogni sottoinsieme di (a, x, b) che non contiene insieme
  x e b. Leggere x_i, a_i o b_i da soli non riduce la loss: serve almeno l'interazione (x, b), ed e la struttura delle
  parita.
- **Letteratura** (letta il 2026-12-12):
  - Barak et al. 2022 (arXiv 2207.08799): SGD impara le parita k-sparse con un salto brusco dopo ~n^O(k)
    iterazioni, "progresso invisibile alla loss e all'errore" (abstract); fra le architetture provate ci sono i
    Transformer (Sez. 1.1);
  - Abbe et al. 2023 (arXiv 2306.16921): esempi piu semplici nella stessa distribuzione accorciano l'apprendimento
    delle parita (Teo. 1-2).
- **Perche l'esplicita della fase 4 si imparava:** le sue operazioni hanno un parametro unico per tutte le cifre
  (per esempio y_i = x_i + c). aff ne ha uno per cifra.

## 3. Piloti di diagnosi (braccio rope, non misure: `diag_pilots.log`)

| Pilota | Righe di training | Passi | Esatte |
|---|---|---|---|
| copy | y = x | 750 | 1,000 dal passo 250 |
| add | y = x + b (a = 1) | 1.500 | 0,000, cifre ~0,10: piatto come aff |
| mix | 1/3 b = 0, 1/3 a = 1, 1/3 regola piena | 3.000 | aff piena 0,93 al passo 1.250, **0,969 su 512 coppie di test**, nome sbagliato 0,000 |

- Anche la sola somma resta piatta: y = x + b ha la stessa struttura. Con b = 0, invece, y = a·x dipende gia da x da
  solo (parita, 0 e 5 fissi). E il termine basso da cui il gradiente parte, poi arrivano a e b.

## 4. Raccomandazione

**Rilanciare il test con l'emendamento 1:**
- ogni riga di training e, a caso, una delle tre parti di una regola nuova: b = 0, a = 1, oppure piena;
- solo aff, come nel pilota (con affperm le righe piene sarebbero la meta), per tutti i bracci;
- test, soglia, bracci, ordine, tetti e regola di decisione restano quelli registrati, e il test resta sulle sole
  regole piene mai viste. Testo e risposte del revisore in ATTN_MECH_PROTOCOL §9.
- Il controllo rope dovrebbe passare la porta: nel pilota esegue al passo 1.250 su 3.000.
- Costo: come prima, ~7,2 h per i bracci D256, +14 h se serve big1.

**Cosa la smentirebbe:**
- **rope non esegue nel run registrato:** il pilota non si ripete con il seed e con il flusso del run;
- **eseguono tutti i bracci, a1 compreso:** con la miscela il compito diventa facile anche per una sola attenzione, e
  il test non separa i bracci. Il verdetto darebbe 2 attenzioni (a2 esegue) con la nota "una basterebbe a questa
  scala", e non direbbe da dove viene la caduta della taratura (solo l'ultima coppia).

## 5. File

- Run VOID: `results/sparse_capacity/attn_mech/` (`rope/`, `mech.log`) e `attn_mech_verdict.txt`.
- Diagnosi:
  - `benchmarks/sparse_capacity/sc_attn_mech_diag.py`, con l'esito in `diag_token_loss.txt`;
  - `benchmarks/sparse_capacity/sc_attn_mech_pilot.py`, con l'esito in `diag_pilots.log`.
