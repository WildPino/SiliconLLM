# D-R a D256: la taratura dell'esplicita v2 (flusso a tre parti), il risultato

2026-12-16. Domanda **D-R** del [piano](PLAN.md). Protocollo: [AFF_CALIB2_PROTOCOL.md](AFF_CALIB2_PROTOCOL.md)
(registrato `64124d3`). Numeri: `results/sparse_capacity/aff_calib2/` (`result.json`, `train.jsonl`, `chain_logs/`), dry in
`aff_calib2_dry/`, verdetto in `results/sparse_capacity/aff_calib2_verdict.txt`.

## 1. Verdetto: ESEGUE, D-R a D256 chiusa per il flusso, non per il nucleo

| Lettura | Valore | Regola |
|---|---|---|
| Dry, 300 passi: esplicita della fase 4 | 0,869 | > 0,7: la catena prosegue |
| Passi, ore | 5.500 su 5.500, 9,56 h (tetto 11 h non toccato) | - |
| Controllo: esplicita della fase 4 (2.048 coppie) | **0,956** | > 0,7: lo strumento legge |
| aff, esatte su 2.048 coppie mai allenate | **0,566** | ≥ 0,5: esegue |
| aff, esatte sulle 1.914 coppie la cui regola il flusso non ha mai emesso | 0,568 | lettura |
| Nomi sbagliati (regola di un'altra coppia) | 0,000 | lettura |
| Coppie con y = x | 0,0005 | lettura |

- **Per cifra:** 0,992 / 0,756 / 0,756 / 0,992; con il nome sbagliato 0,114 / 0,108 / 0,104 / 0,104, cioe il caso.
  Le esatte sono circa il prodotto delle quattro cifre (0,56).
- Le regole mai emesse valgono quanto le altre: il nucleo applica la regola scritta, non la ricorda.
- Rispetto alla prima taratura: esatte da 0,007 a 0,566. Le cifre 2-3 passano da ~0,21 a 0,756, e anche la prima cifra
  ora e giusta.

## 2. La curva (256 coppie ogni 500 passi)

| Passo | 500-2.500 | 3.000 | 3.500 | 4.000 | 4.500 | 5.000 | fine (2.048) |
|---|---|---|---|---|---|---|---|
| aff, esatte | 0,004-0,008 | 0,023 | 0,031 | 0,090 | 0,246 | 0,527 | 0,566 |
| esplicita della fase 4 | 0,865-0,938 | 0,918 | 0,941 | 0,943 | 0,957 | 0,951 | 0,956 |

- **L'esecuzione arriva tardi.** E piatta fino al passo 2.500 e sale soprattutto fra 4.000 e 5.000. Alla fine sta
  ancora salendo: le cifre centrali non sono sature.
- Con 1.000 passi in meno il verdetto sarebbe stato NON ANCORA. Ogni prova che parte dalla fase 4 deve contare per
  intero il tempo che serve a imparare l'esecuzione.

## 3. Letture di contorno

- **Il resto della fase 4 resta come nella prima taratura** (replay al 37,5%):
  - K256 0,988, K2048 0,728 (prima 0,754), K16384 0,0015;
  - BPB di validazione 0,9555 (prima 0,9546), top-1 0,638.
- **Il flusso:** 572 k righe aff, un terzo per parte (mul 190 k, add 191 k, piena 191 k); 22,5 M token aff, ~7,5 M
  sulle righe piene.
- **Conduzione:** il watcher ha aspettato S3G e ha lanciato la catena il 15-12 alle 17:15. Il dry e finito alle 18:14,
  il run il 16-12 alle 04:18. Nessuna pausa; picco GPU nel dry 11,0 GB.

## 4. Cosa dice

- **Su D-R.** Il nucleo D256 della fase 4 esegue una procedura unica, da ~21,3 bit, scritta nella chiamata, su coppie
  mai viste. Gli mancavano le parti facili del flusso, non la capacita. La chiusura di D-R a D256 diventa "chiusa per il
  flusso, non per il nucleo", come registrato.
- **Ambito:** una sola regola nel nome, senza permutazione delle posizioni, con lr 3e-4 e 45 M token dal checkpoint e2k.
  Il PASSA cambia tre cose insieme (le parti, aff dal 25% al 50%, niente affperm): la prova che segue le riproduce.
- **Per la tesi:** e la condizione che mancava. Senza esecuzione, una rubrica di procedure grande non misura la banca
  ([DR_PROC_BIG_RESULT](DR_PROC_BIG_RESULT.md) §3). Ora una rubrica con nome di questa famiglia puo misurarla.
- **Per la fase 6:** il segnale che la taratura per posizione cercava (la seconda posizione che si accende) c'e: tutte
  e quattro le posizioni. La quota delle parti facili va nella ricetta di ogni nucleo candidato.

## 5. Raccomandazione (una): la prova D-R economica, in due tempi

**La domanda** resta quella di [DR_PROC_BIG_PROTOCOL](DR_PROC_BIG_PROTOCOL.md) §1: a nucleo fisso, una banca piu
grande tiene piu procedure con nome e le applica a input nuovi?

- **Tempo 1, la ricetta v2 su e32k.** Lo stesso run di oggi dal checkpoint finale di e32k della fase 4: stesso
  flusso, stessi seed, 5.500 passi. Per e2k c'e gia: e il checkpoint di oggi. Regola: l'esplicita di e32k deve arrivare
  a ≥ 0,5 come quella di e2k, se no la catena si ferma (i due bracci non sarebbero appaiati).
- **Tempo 2, le rubriche con nome,** dai due checkpoint del tempo 1, stesso flusso per i due bracci, 5.500 passi:
  - esplicita aff in tre parti 25% (tiene l'esecuzione), righe con nome 25%, esplicita della fase 4 12,5%, replay 37,5%;
  - le funzioni con nome sono mappe aff uniche per nome, y_i = a_i x_i + b_i (~21,3 bit), con un pool fisso di input
    per funzione e domande su input nuovi, come in DR_PROC_BIG;
  - un positivo con nome piccolo (256 funzioni, ~100 esposizioni) e rubriche da 1.024, 4.096 e 16.384 (~60, ~16, ~4
    esposizioni; K16384 della fase 4 ne aveva 14 e separava e2k 0,006 da e32k 0,160);
  - regole e controlli di DR_PROC_BIG §2-4: soffitto dell'oracolo sulle righe allenate, rubrica che decide scelta da
    e2k, misurabilita sul positivo, guadagno di e32k su e2k di almeno 0,05 e 4 errori standard.
- **Ordine e regole di conduzione:**
  1. e2k tempo 2, ~10 h: se il positivo con nome non passa, o nessuna rubrica decide, ci si ferma (non misurabile);
  2. e32k tempo 1, ~14 h (8,85 s al passo nella fase 4), con la sua regola;
  3. e32k tempo 2, ~14 h;
  4. e2k tempo 2 con il seed 1, ~10 h, solo se il guadagno passa le prime due soglie: serve alla terza (2 |s0 − s1|).
- **Costo:** ~38 h di GPU, ~48 h con il seed 1, contro le ~195 h di DR_PROC_BIG. Se il primo passo si ferma, ~10 h.
  RAM: e32k tiene ~32 GB residenti, la macchina ne ha 80. Prima del lancio: il codice del tempo 2 (rubriche, soffitto,
  letture), il dry e il revisore (piu di 10 h).
- **Cosa toglie:** la permutazione delle posizioni (il nucleo non ha mostrato di eseguirla, ed e l'errore di
  DR_PROC_BIG); e8k (la condizione di monotonia non si legge); un secondo seed del tempo 1.
- **Predizione:** incerta. Il positivo con nome dovrebbe passare: nella fase 4 i nomi delle 361 regole condivise
  arrivavano a 1,000. Che e32k batta e2k su procedure da ~21 bit e la domanda.
- **Cosa decide un FAIL** (regola 5): se e2k non misura, D-R a D256 e chiusa anche con l'esecuzione e va alla fase 6
  con questa famiglia; se e32k non batte e2k, D-R a D256 e "nessun segnale con una sonda misurabile", il primo esito
  di D-R che non dipende dal nucleo.
- **Cosa smentirebbe la raccomandazione:** se nel dry del tempo 2 l'esplicita aff di e2k scende sotto 0,5, meta
  quota non basta a tenere l'esecuzione accanto ai nomi, e il flusso va rifatto prima di spendere le 38 h.
