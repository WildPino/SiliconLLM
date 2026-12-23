# D-R: la rubrica di procedure grande, il protocollo

2026-12-07. Domanda **D-R** del [piano](PLAN.md), registrata durante la fase 5 e prima di qualunque run che la usi.
Codice: `benchmarks/sparse_capacity/sc_proc_big.py` (rubriche, flussi, letture, soffitto dell'oracolo; selftest 15/15).

**Stato: REGISTRATO** il 2026-12-07, dopo due giri del revisore (§7). Run che la ospita (§5) con via il 2026-12-08:
e2k s0, e2k s1, e32k, senza e8k; e8k si aggiunge in coda solo se esce un segnale, per la condizione di monotonia.

**Perche.** Nella fase 4 ([`F4_BEYOND_VRAM_RESULT.md`](F4_BEYOND_VRAM_RESULT.md) §3) le rubriche con nome da 64 e 512
funzioni erano gia sature in e2k (1,000 e 0,998). Erano anche povere: 361 regole condivise, quindi un nome valeva circa
8,5 bit, un puntatore. La memoria invece discrimina su K16384: e2k 0,006, e8k 0,054, e32k 0,160. A nucleo D256 D-R e
"non mostrato con sonde sature", non chiuso.

**La domanda** (forma di [`RT_PROC_PROTOCOL.md`](RT_PROC_PROTOCOL.md) §1): a nucleo fisso, una banca piu grande tiene
piu procedure e le applica a input nuovi?

**Riga sulla tesi.** Qui una procedura e una mappa delle cifre e un ordine delle posizioni, con un nome, da comporre su
un input mai visto. Un segnale dice che la banca tiene mappe con una chiave che si compongono su input nuovi. Non dice
niente del ragionamento a piu passi, ne che la banca tenga un algoritmo.

## 1. La sonda

- **Ogni funzione e unica:** una biiezione casuale delle dieci cifre (σ) e una permutazione casuale delle quattro
  posizioni (π), y[i] = σ[x[π[i]]].
  - Circa 26,4 bit per funzione, quanto il valore di 8 cifre di una voce K (26,6 bit).
  - Nessuna regola e condivisa fra due nomi (selftest).
- **Riga:** `assert f_kqzvw("3 8 1 2") == "8 9 7 1"`. Le cifre sono separate, ogni cifra un token (selftest sul BPE).
- **Pool e test:**
  - ogni funzione si allena su un pool fisso di 16 input;
  - si chiedono 4 input del pool (**visti**) e 4 input mai usati con quella funzione (**nuovi**: la funzione va
    composta).
- **Rubriche,** nella quota P del flusso (12%), al posto di P64 e P512:

  | Rubrica | Funzioni | Quota delle righe con nome | Esposizioni per funzione in 240 M token | Soffitto simulato |
  |---|---|---|---|---|
  | positivo con nome | 512 | 1/12 | ~162 | 1,00 |
  | grandi | 2.048, 4.096, 8.192, 16.384, 32.768 | 11/60 ciascuna | ~89, 44, 22, 11, 5,6 | 1,00 / 1,00 / 1,00 / 0,97 / 0,70 |

  A confronto, in K della fase 4: K2048 aveva 111 esposizioni (e2k 0,92), K16384 ne aveva 14 (e2k 0,006).
- **Il soffitto dell'oracolo.** Con poche righe i dati possono non fissare la risposta.
  - Il trainer registra ogni riga con nome che sta intera in una finestra di allenamento (emendamento del 07-12, §5).
  - Una domanda nuova conta come **determinata** se tutte le coppie (σ, π) coerenti con quelle righe danno la stessa
    risposta.
  - Il soffitto e la quota di domande determinate.
- **La rubrica esplicita di questa famiglia** (4%), con la regola scritta nella chiamata:
  `assert sub_6_8_9_7_5_3_0_4_1_2__perm_2_3_0_1("3 8 1 2") == "8 9 7 1"`. E una lettura, non una condizione.
- **Lettura:**
  - per rubrica, un campione fisso di 1.024 funzioni;
  - punteggio: tutti i token della risposta giusti in greedy;
  - errore standard sulle funzioni (le 4 risposte di una funzione non sono indipendenti);
  - contesti ricostruiti da un seed fisso, uguali in tutti i bracci (selftest). Il contesto non mostra mai la funzione
    chiesta.

## 2. Controlli

- **Copia** dell'input.
- **Regola cieca al nome:** la migliore fra 64 regole delle funzioni mai viste, applicata a tutte le funzioni
  testate; esatta e per cifra.
- **Nomi mai visti** (1.024 funzioni mai allenate), esatti e per token: il pavimento pratico del modello.
- **Il positivo con nome** (512 funzioni): e la condizione di misurabilita (§4).

## 3. Quale rubrica decide (scritto prima, deciso solo da e2k e dal flusso)

- Si considerano le rubriche grandi che soddisfano due condizioni:
  - il soffitto dell'oracolo, sul flusso del run, vale almeno 0,8;
  - e2k (seed 0), sulle domande nuove alle letture finali, sta fra 0,05 e 0,50.
- Decide quella con e2k piu vicino a 0,25.
- Le altre sono letture: una che passa non e un segnale, e non salvano una rubrica che decide e fallisce.
- Se nessuna rubrica soddisfa le due condizioni, la sonda e **non misurabile** in quel run.

## 4. La regola (lettura registrata, non un gate di D-M)

**Misurabilita:** il positivo con nome passa in e2k, con un margine di almeno 0,10 e 4 errori standard sul controllo
piu forte.

Poi, sulla rubrica che decide, sulle domande nuove, banca grande (e32k nella forma della fase 4) contro banca piccola
(e2k), stesso router e stesso flusso (seed 0):
1. la banca grande sta sopra il suo controllo piu forte (il massimo fra copia, regola cieca e nomi mai visti) di
   almeno 0,10 e di almeno 4 errori standard;
2. il guadagno sulla piccola vale almeno il piu grande di tre numeri:
   - 0,05;
   - 4 errori standard della differenza appaiata per funzione;
   - 2 volte lo scarto |s0 − s1| fra due seed di e2k sulla stessa rubrica.
   La differenza fra due run singoli ha deviazione √2 σ, che |s0 − s1| stima: 2 |s0 − s1| e il "2σ" del piano. La
   stima ha un grado di liberta solo, per questo valgono anche le altre due soglie.
   Il seed 1 e `--seed 1` del trainer: cambia l'inizializzazione e l'ordine del flusso, come i seed della fase 2. Il
   soffitto dell'oracolo si calcola per ogni run;
3. se il run ha una banca intermedia, la serie e monotona (e2k < e8k < e32k). Senza, questa condizione non si legge.

**Segnale D-R registrato** se valgono tutte. Senza il secondo seed di e2k la regola non registra un segnale: si
riportano i numeri come lettura.

## 5. Il run che la ospita e cosa costa

- **Serve un run di allenamento** con almeno la banca piu piccola e la piu grande di una serie, con lo stesso router e
  gli stessi token, almeno 240 M token, e queste quote: P 12% (questa sonda), esplicita di questa famiglia 4%, K 4%.
  Serve anche un secondo seed della banca piccola.
- **Costo:** la sonda non aggiunge run, ma il suo run non e gratis. Se fosse la serie della fase 4 rifatta, sarebbero
  ~200 h, piu ~56 h per e2k s1. Il run lo decide l'utente; questo protocollo dice solo come leggerlo.
- **Il flusso cambia il carico sulla banca:** circa 63 k funzioni da ~26 bit. Il BPB, K e il gate su log E di quel run
  non si confrontano con la fase 4.
- **Le letture** costano 6 rubriche per 8.192 domande piu i controlli, alla fine; a ogni curva un campione ridotto.
  Il dry del run che la ospita da i tempi.

**Il run, emendamento del 2026-12-07 prima del lancio** (`sc_dr_train.py`, `sc_dr_chain.py`, `sc_dr_verdict.py`):
- **Bracci e ordine:** e2k s0, e2k s1, e32k s0, con la ricetta, il router e le quote della fase 4. e8k s0 si aggiunge
  solo se l'utente lo chiede: serve alla condizione 3 di §4, che senza banca intermedia non si legge.
- **Regola di conduzione:** dopo e2k s0, `sc_dr_verdict.py --measurable-only`.
  - Se il positivo con nome non passa, o nessuna rubrica grande soddisfa le due condizioni di §3, la catena si ferma.
    La sonda e non misurabile e i run grandi non partono.
- **Il soffitto si calcola sulle righe davvero allenate:** il registro del trainer, non il flusso ripetuto, che
  contava anche le righe tagliate al bordo delle finestre.
- **Le letture alle curve** (ogni 2.000 passi): le domande nuove sulle prime 128 funzioni del campione fisso di ogni
  rubrica, e 256 domande dell'esplicita. Alla fine si fanno tutte, viste e nuove, piu K.
- **Pausa per le celle di tempo della fase 5:**
  - con il file `PAUSE` il run salva il checkpoint a fine passo ed esce;
  - la catena aspetta che il file sparisca e riprende dal checkpoint;
  - la ripresa richiede lo stesso braccio, lo stesso seed e lo stesso hash dei sorgenti dell'allenamento.

## 6. Letture accanto e cosa toglie

- **Visti contro nuovi:**
  - le domande viste contano solo se la riga e stata emessa almeno una volta (dal flusso ripetuto), e si riportano per
    numero di emissioni;
  - dicono quanto la banca tiene come coppie e quanto come mappa.
- **Le procedure accanto ai fatti:** il guadagno sulle domande nuove, in unita del soffitto, accanto a quello di K
  sulla rubrica con le esposizioni piu vicine. E un confronto descrittivo: una riga K rivela tutti i suoi bit, una riga
  P solo una parte.
- **Un fit su tutte le rubriche:** accuratezza contro il log delle esposizioni, con un termine per braccio. E una
  lettura.

| Elemento | Qui | Perche |
|---|---|---|
| Ragionamento a piu passi | no: una mappa con un nome, composta una volta | E la forma di D-R di RT_PROC §1 |
| La famiglia delle 361 regole (P della fase 4) | tolta | Un nome valeva un puntatore da ~8,5 bit |
| Un seed per i bracci grandi | si; due seed solo per e2k | Costo; la soglia usa lo scarto fra i seed di e2k |
| L'esplicita come condizione | no, lettura | Chiede di indicizzare nel contesto, che la strada con nome non fa |

**Predizione:** decide la rubrica da 8.192 o da 16.384; e32k sopra e2k, di quanto e incerto (K16384 sale di 0,15).

## 7. Revisore indipendente (regola 6): obiezioni e risposte

**Primo giro** (2026-12-07, sulla bozza con 361 regole condivise, tre rubriche e l'errore binomiale): dieci obiezioni,
cinque bloccanti, tutte accolte.
1. P non separava procedure e fatti: funzioni uniche da ~26 bit, domande viste e nuove.
2. Il confronto con K non era a informazione pari: ora ~26 bit contro ~27.
3. L'errore standard era troppo piccolo: SE sulle funzioni, appaiato; soglia sul secondo seed di e2k.
4. Una rubrica poteva non cadere nella fascia, e il run non era nominato: cinque rubriche a passi di 2, run e costo in
   §5.
5. "P ≤ esplicita" era falso: tolto.
6. Mancava un positivo con nome: la rubrica da 512.
7. Altre rubriche: solo letture.
8. Controlli per cifra: aggiunti.
9. Il codice di lettura mancava: scritto, con selftest.
10. Il "2σ" del piano: nella soglia.

**Secondo giro** (sulla versione con le funzioni uniche): tre obiezioni bloccanti e sette minori, accolte.
1. **Con poche righe i dati non fissano la risposta,** e un nullo sarebbe falso. Accolta: soffitto dell'oracolo sul
   flusso ripetuto, fascia solo con soffitto ≥ 0,8 (simulato: 0,97 a 11 righe, 0,70 a 5,6).
2. **Molte domande "viste" non sono mai state emesse.** Accolta: si contano solo quelle emesse, per numero di
   emissioni.
3. **L'esplicita di questa famiglia e una condizione rischiosa** (indicizzare nel contesto). Accolta: diventa una
   lettura.
4. Un successo puo essere fatti con chiave che si compongono: la riga sulla tesi lo dice; tolta la frase sul nullo.
5. Il confronto con K: descrittivo, in unita del soffitto.
6. La soglia sui seed: spiegata in §4.2, con cosa cambia il seed 1.
7. L'appaiamento: contesti da un seed fisso, `paired_se`, selftest.
8. La monotonia: solo con una banca intermedia.
9. Il controllo cieco ora prende le regole dalle funzioni mai viste; i nomi mai visti per token sono il pavimento.
10. Il carico del flusso: scritto in §5.
