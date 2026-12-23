# D-R: la rubrica di procedure grande, il risultato

2026-12-10. Domanda **D-R** del [piano](PLAN.md). Protocollo: [`DR_PROC_BIG_PROTOCOL.md`](DR_PROC_BIG_PROTOCOL.md)
(run registrato in `d6e1143`). Numeri: `results/sparse_capacity/dr_e2k_s0/` (`result.json`, `train.jsonl`,
`diag.txt`), `dr_verdict_measurable.txt`, `dr_chain.jsonl`.

**Esito: la sonda NON E MISURABILE.** Dopo e2k s0 il positivo con nome (512 funzioni, ~149 righe allenate per
funzione) vale 0,000 esatti, contro 0,003 del controllo. La regola di conduzione ha fermato la catena: e2k s1 ed e32k
non sono partiti. Sono state spese ~50 h di GPU invece di ~195.

## 1. Cosa e successo

| Lettura finale, e2k s0 | Esatti | Per token |
|---|---|---|
| Positivo con nome 512, input visti | 0,000 | 0,642 |
| Positivo con nome 512, input nuovi | 0,000 | 0,642 |
| Rubriche grandi 2k-32k, input nuovi | 0,000-0,0002 | 0,639-0,642 |
| Nomi mai visti (controllo) | 0,0002 | 0,641 |
| Esplicita (σ e π scritte nel nome) | 0,000 | 0,639 |

- **Soffitto dell'oracolo:** 1,00 per le rubriche fino a 4.096, poi 0,997, 0,917, 0,580. Le righe allenate bastavano a
  fissare le risposte.
- **Il run e sano:**
  - BPB di validazione 0,9233;
  - K256 1,00, K2048 0,917, K16384 0,005;
  - la memoria dei fatti funziona nello stesso run. Per il protocollo questi numeri non si confrontano con la fase 4,
    perche il flusso e diverso.
- **Le curve** sono piatte dal passo 2.000 alla fine: esatti 0 e per token ~0,64 a ogni lettura.
- **Conduzione:** quattro pause, tutte riprese dal checkpoint:
  - due per le celle di tempo, l'8-12;
  - due il 9-12, 14:05-14:12 e 14:29-14:53.

## 2. Diagnosi (`sc_dr_diag.py`, sul checkpoint finale)

La risposta e lunga 10 token: 6 di formato (virgolette, spazi, fine riga) e 4 cifre. Si legge una cifra alla volta,
con la risposta giusta forzata in ingresso:

| e2k s0 | Formato giusto | Cifra giusta, per posizione | Solo π applicata | Solo σ applicata | Copia |
|---|---|---|---|---|---|
| Esplicita | 1,000 | 0,096 / 0,088 / 0,094 / 0,109 | 0,054 | 0,059 | 0,059 |
| Con nome 512, visti | 1,000 | 0,094 / 0,109 / 0,094 / 0,115 | 0,052 | 0,068 | 0,047 |
| Con nome 512, nuovi | 1,000 | 0,123 / 0,109 / 0,098 / 0,107 | 0,060 | 0,057 | 0,059 |

- **Le cifre sono al caso** (1/10) in tutte e tre le letture. Il formato e perfetto: e da li che viene lo 0,64 per
  token (6/10 + 4/10 × 0,1).
- **Il modello non ha imparato ne σ ne π,** nemmeno quando sono scritte nella chiamata. Le coppie viste, ~9 volte
  ciascuna, non sono state memorizzate come fatti. E coerente con K: con ~14 esposizioni K16384 e allo 0,005.
- **La differenza con la fase 4 sta nella famiglia di procedure.** Nella fase 4 erano composizioni di 1-2 operazioni
  uniformi sulle cifre (somma, rotazione, inversione, permutazione), e l'esplicita arrivava a 0,924. Qui ogni funzione
  e una sostituzione arbitraria delle 10 cifre, presa in una permutazione delle posizioni: per ogni cifra servono due
  indirizzamenti. Il nucleo D256, con 240 M token, non la impara.

## 3. Cosa dice

- **Su D-R.** Con il nucleo D256 le procedure stanno in due casi:
  - quelle che il nucleo sa eseguire si condividono fra i nomi e saturano (fase 4: 8,5 bit per nome);
  - quelle uniche da ~26 bit non si eseguono nemmeno scritte.
  In tutti e due i casi la banca non e quello che limita. A nucleo D256 D-R resta **non misurabile**: non e chiusa,
  e non c'e un segnale.
- **Difetto del design, registrato.** Il soffitto dell'oracolo controllava che le righe contenessero l'informazione,
  non che il nucleo sapesse eseguire la procedura. Una sola cosa poteva vederlo prima del run: l'esplicita di questa
  famiglia su un run corto. Il revisore l'aveva segnalata come rischiosa (protocollo §7, obiezione 3), e diventata una
  lettura. Il positivo con nome ha fatto il suo lavoro e ha fermato la catena al primo braccio.

## 4. Raccomandazione

**Chiudere D-R a nucleo D256 come "non misurabile", senza una terza sonda su questo nucleo.** D-R passa al nucleo piu
grande, come il piano gia prevede.
- Ogni sonda nuova a D256 misurerebbe prima di tutto cosa il nucleo sa eseguire, non la capacita della banca.
- Costerebbe almeno ~50 h di GPU solo per e2k s0.

**Cosa la smentirebbe:** una famiglia di funzioni uniche per nome che il nucleo D256 esegue gia quando sono scritte
(esplicita sopra 0,5 su un run corto) e che non satura con e2k.
- **Correzione del 2026-12-10:** la prima versione indicava le composizioni di 3 operazioni della fase 4, con ~15 bit per
  nome. E sbagliato. Le operazioni della fase 4 sono mappe affini uguali su ogni cifra (40) e permutazioni delle
  posizioni (24), e le due commutano. Con 3 operazioni ci sono quindi solo 960 funzioni distinte, ~9,9 bit, cioe di
  nuovo un puntatore condiviso (conto esaustivo: 36, 362 e 960 funzioni con 1, 2 e 3 operazioni).
- **La famiglia giusta per questa smentita** sono le mappe affini per posizione dopo una permutazione:
  y[i] = a_i · x[π[i]] + b_i (mod 10), con a_i in {1, 3, 7, 9} e b_i in 0-9. Sono 40^4 × 24 funzioni, ~25,9 bit come
  σ∘π e K. Usano le stesse operazioni della fase 4 (somma, moltiplicazione, permutazione), ma con un coefficiente
  diverso per posizione.
