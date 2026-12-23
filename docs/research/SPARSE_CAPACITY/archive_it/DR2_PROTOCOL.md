# D-R a D256: la prova in due tempi (rubriche aff con nome), il protocollo

2026-12-16. Domanda **D-R** del [piano](PLAN.md). Proposta in [AFF_CALIB2_RESULT](AFF_CALIB2_RESULT.md) §5, con il si
del 2026-12-16, due aggiunte (§1 e §3) e, dopo il primo revisore, rubriche 1.024 / 2.048 / 4.096 e domande su cifre
mai viste (§2).

Codice:
- `benchmarks/sparse_capacity/sc_aff_calib2.py --arm e32k`: il tempo 1 (la ricetta v2 su e32k, con la proroga);
- `sc_dr2_books.py`: le rubriche con nome, il soffitto dell'oracolo e i controlli calcolati, selftest 23/23;
- `sc_dr2_named.py`: il tempo 2, selftest PASS (11 controlli);
- `sc_dr2_verdict.py`: le regole, selftest 24/24;
- `sc_dr2_chain.py`: l'ordine e gli stop.

**Stato: REGISTRATO** il 2026-12-16 (commit con `REGISTERED = True` in `sc_dr2_named.py` e `REGISTERED_E32K = True` in
`sc_aff_calib2.py`), dopo due giri del revisore (§7). Catena: dry, poi i run nell'ordine di §4.

**Perche.** La taratura AFF v2 ha mostrato che il nucleo D256 della fase 4 esegue una regola unica da ~21,3 bit scritta
nella chiamata (0,566). DR_PROC_BIG ([risultato](DR_PROC_BIG_RESULT.md)) non poteva misurare la banca, perche il nucleo
non eseguiva la sua famiglia nemmeno scritta. Con una famiglia che il nucleo esegue, una rubrica con nome puo misurarla.

**La domanda** (come [DR_PROC_BIG_PROTOCOL](DR_PROC_BIG_PROTOCOL.md) §1): a nucleo fisso, una banca piu grande tiene
piu procedure con nome e le applica a input nuovi?

**Riga sulla tesi.** Un segnale dice che, a D256 e con ~25-100 esposizioni per nome, la banca da 1,6 G parametri impara
piu mappe con una chiave (~21 bit ciascuna) di quella da 0,1 G, e che il nucleo le applica a cifre mai viste con quel
nome. 4.096 funzioni sono ~86 kbit, molto sotto la capacita delle due banche: la cella misura quanto ogni banca impara
da poche esposizioni, come K16384 nella fase 4, non il suo tetto. Non dice niente del ragionamento a piu passi, ne della
scala della tesi.

**Letteratura.** Jelassi et al. 2024, "Mixture of Parrots: Experts improve memorization more than reasoning" (arXiv
2410.19034), letto l'abstract: "as we increase the number of experts (while fixing the number of active parameters), the
memorization performance consistently increases while the reasoning capabilities saturate". Il modo di fallire che ne
viene: un guadagno della banca grande su una sonda di procedure puo essere memoria di coppie e non applicazione. Per
questo le domande stanno su cifre mai viste (§2).

## 1. Tempo 1: la ricetta v2 su e32k

- **e2k ce l'ha gia:** e il checkpoint finale della taratura v2 (5.500 passi, esplicita aff 0,566).
- **e32k:** lo stesso run dal checkpoint finale di e32k s0 della fase 4 (passo 29.296, pesi, AdamW e banca sull'host):
  - stesso flusso, stessi seed, stesse 2.048 coppie di test, stesse letture, 5.500 passi, lr costante 3e-4;
  - il passo di AdamW della banca sull'host continua da 29.296 (la correzione del bias non riparte da 1);
  - tetto 24 h di orologio (8,85 s al passo nella fase 4: ~14 h; il PC si usa nel frattempo).
- **Regola:** quella della taratura v2 ([AFF_CALIB2_PROTOCOL](AFF_CALIB2_PROTOCOL.md) §2, `sc_aff_verdict2.decide`), con
  le curve senza doppioni dopo una ripresa:
  - controllo (esplicita della fase 4) sopra 0,7, altrimenti STOP;
  - esatte aff ≥ 0,5 a 5.500 passi: si prosegue;
  - **aggiunta 1:** sotto 0,5 ma NON ANCORA (la curva sale secondo il margine registrato, sulle esatte o sulla media delle
    cifre 1-3), **una sola proroga fino a 8.000 passi**, tetto 34 h di orologio in tutto. A 8.000 passi contano la
    soglia e il controllo: esatte ≥ 0,5 con il controllo sopra 0,7 si prosegue, altrimenti si ferma la catena;
  - sotto 0,5 con la curva piatta, o un run fermato dal tetto: STOP. I due bracci non sarebbero appaiati.
- **Se la proroga si usa,** i due bracci arrivano al tempo 2 con passi diversi: il verdetto stampa sempre, accanto al
  guadagno, l'esplicita aff di ciascun braccio e i passi del suo tempo 1 (§3).

## 2. Tempo 2: le rubriche con nome

- **Da dove parte:** i due checkpoint del tempo 1, con pesi, AdamW e, per e32k, la banca (passo di AdamW dell'host da
  29.296 + i passi del tempo 1). 5.500 passi da 16 × 512 token, lr costante 3e-4, tetto 16 h (e2k) e 24 h (e32k).
- **Il flusso,** in quote esatte per gruppo di 8 righe, uguale per i due bracci:
  - 25% esplicita aff in tre parti (il flusso della v2, seed nuovo, stesse coppie di test escluse): tiene l'esecuzione;
  - 25% righe con nome;
  - 12,5% esplicita della fase 4;
  - 37,5% flusso della fase 4 come replay (seed nuovo).
- **Le funzioni con nome** (`sc_dr2_books.py`):
  - ogni funzione e una regola aff sua, y_i = a_i·x_i + b_i (mod 10), a_i in {1, 3, 7, 9}, b_i in 0-9, ~21,3 bit;
  - nessuna regola e condivisa fra due nomi, nessuna e l'identita, nessuna e la regola di una coppia di test aff;
  - nomi di 5 lettere, diversi da quelli di K e delle rubriche P della fase 4;
  - riga: `assert f_kqzvw("3 4 9 9") == "8 4 6 3"`, la forma di P e di DR_PROC_BIG.
- **Cifre viste e cifre nuove** (dopo il revisore, obiezione 1). Con una mappa per posizione, su una cifra gia apparsa in
  quella posizione con quel nome "ricordare la coppia" e "applicare la regola" danno la stessa risposta. La regola si
  legge solo sulle cifre mai viste. Quindi, per ogni funzione e posizione:
  - le dieci cifre si dividono a caso in due meta;
  - il **pool** (16 input, fisso) prende le cifre da una meta. Il codice verifica che le cifre del pool identifichino a_i
    e b_i in modo unico: due cifre che differiscono di qualcosa che non sia 0 o 5 (5·a = 5 mod 10 per ogni a dispari);
  - le **domande nuove** (4 per funzione) prendono tutte le cifre dall'altra meta: nessuna cifra chiesta e mai apparsa
    in quella posizione con quel nome;
  - le **domande viste** sono 4 input del pool (lettura).
- **Controllo tabella:** chi tiene solo le coppie (nome, posizione, cifra) → uscita delle righe allenate, e tira a caso
  dove la coppia manca. Sulle domande nuove vale 0,1 per cifra e ~1e-4 esatte; sulle viste 1. Si calcola dal registro
  delle righe allenate, senza modello. Il "soffitto di sola tabella" (domande con ogni cifra gia vista) e 0 per
  costruzione (selftest).
- **Controlli di esclusione** (secondo giro, B1). Ogni mappa per posizione e una biiezione, quindi l'uscita di una cifra
  nuova non e mai un'uscita gia vista in quella posizione. Due lettori calcolati, senza modello:
  - chi sceglie a caso fra le uscite mai viste: ~0,195 per cifra, ~0,0015 esatte;
  - lo stesso con la parita di x + b (a e dispari, la parita di b viene da una riga): ~0,39 per cifra, ~0,023 esatte.
  Il secondo entra nel controllo piu forte. Il contagio che lascia sul guadagno e limitato a ~0,02, sotto 0,05.
- **Firma del memorizzatore** (lettura): la quota di cifre nuove a cui il modello risponde con un'uscita gia vista in
  quella posizione per quel nome. Chi applica la regola sta a 0; chi tiene solo le coppie sta in alto.
- **Rubriche,** con le esposizioni proiettate (16,2 righe con nome intere per finestra, misurate col BPE nel selftest) e
  il soffitto dell'oracolo simulato sul flusso del run:

  | Rubrica | Funzioni | Quota delle righe con nome | Esposizioni per funzione | Soffitto simulato |
  |---|---|---|---|---|
  | positivo con nome | 256 | 1/8 | ~174 | 1,00 |
  | grandi | 1.024, 2.048, 4.096 | 7/24 ciascuna | ~101, ~51, ~25 | 1,00 / 1,00 / 1,00 |

  - La rubrica da 16.384 della proposta (~6 esposizioni) e sostituita da 2.048 (si del 2026-12-16): con K16384 a 14
    esposizioni e2k stava a 0,006, quindi non poteva cadere nella banda.
  - A confronto, in K della fase 4: K2048 con 111 esposizioni (e2k 0,92), K16384 con 14 (e2k 0,006, e32k 0,160).
- **Il soffitto dell'oracolo:** il trainer registra ogni riga con nome intera in una finestra di allenamento. Una
  domanda nuova e determinata se ogni (a_i, b_i) coerente con quelle righe da la stessa cifra a ogni posizione.
- **Controlli,** come DR_PROC_BIG §2, piu la tabella: copia dell'input; la migliore fra 64 regole delle funzioni mai
  viste, applicata a tutte le funzioni testate (cieca al nome); 1.024 nomi mai visti.
- **Letture finali:** per rubrica, un campione fisso di 1.024 funzioni (256 per il positivo), nuove e viste, esatte con
  l'errore standard sulle funzioni, per token e **per cifra**; l'esplicita aff sulle 2.048 coppie, per cifra; esplicita
  della fase 4, K, BPB. Contesti ricostruiti da un seed fisso, uguali nei bracci; il contesto non mostra mai la
  funzione chiesta. Alle curve (ogni 1.000 passi): nuove sulle prime 128 funzioni per rubrica, 256 coppie aff, 512
  della fase 4.

## 3. La regola (scritta prima)

**Misurabilita, su e2k s0 a fine tempo 2** (il verdetto stampa la causa):
- **TETTO:** il run del tempo 2 fermato dal tetto prima di 5.500 passi. Si riprende o si rilancia, non e un esito;
- **ESECUZIONE:** l'esplicita aff di e2k sotto 0,5: il nucleo ha perso l'esecuzione accanto ai nomi;
- **POSITIVO:** il positivo con nome non sta sopra il suo controllo piu forte (massimo fra copia, regola cieca, nomi mai
  visti, tabella ed esclusione con parita) di almeno 0,10 e di 4 errori standard;
- **GRIGLIA:** nessuna rubrica grande con soffitto ≥ 0,8 ed e2k sulle domande nuove fra 0,05 e 0,5·c, dove c e
  l'esplicita aff di e2k a fine tempo 2 (con c = 0,566: fra 0,05 e 0,28). Le esatte hanno un tetto vicino a c anche con
  richiamo perfetto, per questo la banda sta in unita di c (revisore, obiezione 3);
- altrimenti decide la rubrica con e2k piu vicino a 0,25·c. Le altre sono letture.
- Ogni NO ferma la catena prima di e32k.

**Segnale,** sulla rubrica che decide, domande nuove, e32k contro e2k s0:
1. e32k sopra il suo controllo piu forte di almeno 0,10 e 4 errori standard;
2. guadagno su e2k s0 di almeno il piu grande fra 0,05, 4 errori standard della differenza appaiata per funzione e,
   con il seed 1, 2 |s0 − s1|.
- **Non confrontabile** se un run del tempo 2 e fermato dal tetto, o se l'esplicita aff di e32k a fine tempo 2 e sotto
  0,5.
- **Esecuzione** (revisore, obiezione 2, a partire dall'aggiunta 1): se l'esplicita aff di e32k supera quella di e2k di
  piu di 2 errori standard della differenza, il guadagno si rilegge al soffitto di e2k: esatte di e32k × c_e2k / c_e32k
  − esatte di e2k. Se sotto la stessa soglia: **SEGNALE NON SEPARATO DALL'ESECUZIONE**.
- Se 1 o 2 non passano senza il seed 1: **NESSUN SEGNALE D-R**. Il seed 1 puo solo alzare la soglia.
- Se passano: si allena e2k s1 (stesso checkpoint del tempo 1, seed 1 del flusso del tempo 2). Con le tre soglie:
  **SEGNALE D-R REGISTRATO** o **NESSUN SEGNALE D-R**.
- **Ambito, stampato col verdetto:** i nuclei di e2k ed e32k vengono da due run indipendenti della fase 4; s0 − s1
  misura solo l'ordine del flusso del tempo 2. Non c'e un braccio intermedio: la monotonia non si legge.

**Accanto al guadagno** (letture, non condizioni):
- **aggiunta 1:** l'esplicita aff di ciascun braccio a fine tempo 2 e i passi del suo tempo 1;
- **aggiunta 2:** le letture per cifra sulla rubrica che decide, per braccio e come differenza, accanto alle basi
  calcolate (tabella 0,1, esclusione ~0,195, esclusione con parita ~0,39). Tutte le cifre chieste sono mai viste: una
  cifra giusta sopra quelle basi viene dalla regola, o da una parte della regola (b da solo arriva a ~0,40). Non sono
  un gate;
- la firma del memorizzatore per braccio; visti contro nuovi, per numero di emissioni; nomi mai visti; K; BPB;
- `acc_unseen_rule` del tempo 2 conta solo le regole esplicite non emesse nel tempo 2, non nel tempo 1: e una lettura
  senza peso.

## 4. Conduzione e costo

| Passo | Cosa | Ore | Stop |
|---|---|---|---|
| 0 | dry: e2k tempo 2 (300 passi; sotto la soglia, un dry di 600); e32k tempo 1 (20 passi); e32k tempo 2 dal checkpoint della fase 4 (20 passi) | ~2 (+1) | e2k: esplicita aff sulle 2.048 coppie sotto 0,5 anche a 600 passi = il flusso va rifatto |
| 1 | e2k tempo 2, s0 | ~10,5 | NON MISURABILE, con la causa |
| 2 | e32k tempo 1 (5.500 passi), con la proroga a 8.000 se NON ANCORA | ~15 (+6,5) | §1 |
| 3 | e32k tempo 2, s0 | ~15,5 | NESSUN SEGNALE senza s1 |
| 4 | e2k tempo 2, s1, solo se 1 e 2 passano | ~10,5 | - |

- **Ore:** ~45 h, ~52 h con la proroga, ~62 h al massimo con il seed 1. Se il passo 1 non misura, ~13 h. Le ore
  contano curve e letture finali (~1,7 h per braccio: ~30 k domande con nome); la proposta (~38 h) non le contava.
- **Disco:** ogni checkpoint di e32k pesa ~19 GB; E: ha 3,2 TB liberi.
- **RAM:** e32k tiene ~32 GB residenti (fase 5); la macchina ne ha 80.
- **Catena:** un run che esce con STOP o REFUSED la ferma; ogni altro errore riprende dal checkpoint, al massimo due
  volte (anche dentro la proroga). Riga in PRENOTAZIONI con il PID della catena. Il tempo 1 di e32k ha un suo flag di
  registrazione: non parte prima di questo protocollo.

## 5. Cosa toglie

| Elemento | Qui | Perche |
|---|---|---|
| Permutazione delle posizioni (affperm) | no | Il nucleo non ha mostrato di eseguirla; e l'errore di DR_PROC_BIG |
| Domande su cifre gia viste | solo lettura | Li ricordare le coppie e applicare la regola coincidono (§2) |
| e8k | no | Costo; la monotonia non si legge |
| Secondo seed del tempo 1, secondo seed di e32k | no | Costo; la soglia usa lo scarto fra i seed di e2k, e l'ambito lo dice |
| Le rubriche da 2.048 a 32.768 di DR_PROC_BIG | sostituite | Esposizioni dentro la zona dove e2k puo cadere nella banda |
| Ricetta della fase 4 (240 M token da zero) | no | Il tempo 1 da e2k e gia fatto; il prezzo e un flusso diverso dalla fase 4, BPB e K non si confrontano |

## 6. Predizione e regola 5

- **Predizione: incerta, e sul positivo piu vicina al fallimento** (revisore, B4). Nel flusso niente premia la regola
  sopra una tabella di ~20 coppie per nome, e con questa banca la tabella costa poco. Il precedente della fase 4 non si
  trasferisce: li le regole erano condivise e viste su tutte le cifre. Che e32k batta e2k e la domanda; su K16384 e32k
  batteva e2k di 0,15, e Jelassi et al. predicono un guadagno sulla memoria, non sul ragionamento.
- **Cosa decide ogni esito:**
  - **e32k non esegue al tempo 1** (STOP): la banca cambia l'esecuzione, che non dovrebbe dipendere da lei. D-R a D256
    resta senza misura e va alla fase 6; il dato entra nella scelta del nucleo;
  - **NON MISURABILE (ESECUZIONE o POSITIVO):** a D256, mappe con nome imparate da esempi su meta delle cifre per
    posizione, senza segnale sull'altra meta, non si applicano alle cifre nuove, anche quando il nucleo esegue la regola
    scritta. D-R a D256 e chiusa in questo ambito e va alla fase 6 con questa famiglia. Visti contro nuovi e la firma del
    memorizzatore dicono se ha imparato le coppie senza generalizzare o non ha imparato niente;
  - **NON MISURABILE (GRIGLIA):** non e una chiusura. Si propone il tempo 2 di e2k con le rubriche spostate di 4x nella
    direzione mancata, dallo stesso checkpoint (~11 h), prima di e32k;
  - **NESSUN SEGNALE:** D-R a D256 e "nessun segnale con una sonda misurabile", il primo esito di D-R che non dipende dal
    nucleo; la fase 6 lo eredita come base;
  - **SEGNALE NON SEPARATO DALL'ESECUZIONE:** il guadagno puo venire dai passi del tempo 1; D-R a D256 resta senza
    segnale netto e si propone un tempo 1 di e2k prolungato agli stessi passi di e32k;
  - **SEGNALE:** la banca porta mappe con nome applicate a cifre nuove, non solo fatti, a nucleo fisso; la fase 6 misura
    D-R con questa famiglia dall'inizio.

## 7. Revisore

**Primo giro** (sotto-agente fresco, 2026-12-16): 14 obiezioni, 4 bloccanti, tutte accolte.

| # | Obiezione | Risposta |
|---|---|---|
| 1, bloccante | Con il pool di 16 input, il 74-82% delle cifre delle domande nuove era gia apparso in quella posizione con quel nome. Una tabella di coppie arrivava a 0,30-0,45 esatte sulle rubriche fino a 4.096 | Pool e domande da meta disgiunte delle cifre per posizione; il pool identifica a e b (verificato); controllo tabella; soffitto di sola tabella 0 (§2) |
| 2, bloccante | Un vantaggio di esecuzione di e32k passa come segnale anche senza proroga | Rilettura al soffitto di e2k ed esito SEGNALE NON SEPARATO DALL'ESECUZIONE (§3) |
| 3, bloccante | Banda assoluta 0,05-0,50 con un tetto delle esatte vicino a 0,57 | Banda e obiettivo in unita dell'esplicita aff di e2k (§3) |
| 4, bloccante | NON MISURABILE mescola due cause; la rubrica da 16.384 (~6 esposizioni) non puo decidere | Cause separate con esiti diversi (§3, §6); 16.384 sostituita da 2.048, con il si |
| 5 | La correzione del bias di AdamW della banca sull'host ripartiva da 1 (solo e32k: aggiornamenti fino a 2,2x nei primi passi) | Il passo continua da 29.296 (+ tempo 1) |
| 6 | Una ripresa dentro la proroga veniva rifiutata | Accettata fra 5.500 e 8.000 |
| 7 | Un run fermato dal tetto era trattato in modo incoerente | Tetto = STOP al tempo 1, non confrontabile al tempo 2 |
| 8 | Tetti stretti con il PC in uso | 24 h (e32k), 34 h con la proroga, 16 h (e2k al tempo 2) |
| 9 | Curve doppie dopo una ripresa | Una per passo, l'ultima |
| 10 | Il giro del checkpoint dell'host confrontava solo Wd | Wg, Wu e Wd, pesi e momenti |
| 11 | Ambito: varianza fra run della fase 4; la riga sulla tesi diceva "tiene" | Ambito stampato col verdetto; riga riscritta |
| 12 | Esito STOP del tempo 1 senza decisione; flag di registrazione condiviso; letteratura | Esito in §6; flag per e32k; Jelassi et al. letto nell'abstract e citato |
| 13 | Gate del dry fragile a 300 passi, nessun controllo sull'esecuzione a fine run | Dry di 600 passi prima di rifare il flusso; soglia 0,5 sull'esplicita aff a fine tempo 2 |
| 14 | Docstring con la sezione sbagliata | Corretta |

**Secondo giro** (sotto-agente fresco, 2026-12-16): le 14 correzioni verificate nel protocollo e nel codice (la 4 senza
l'esito TETTO, la 6 e la 12 in parte); 5 obiezioni nuove, 1 bloccante, tutte accolte.

| # | Obiezione | Risposta |
|---|---|---|
| B1 | Chi sceglie fra le uscite mai viste arriva a ~0,195 per cifra, ~0,39 con la parita: la base delle cifre non e 0,1 | Controlli di esclusione calcolati, quello con parita nel controllo piu forte; firma del memorizzatore; frase dell'aggiunta 2 corretta (§2, §3) |
| B2, bloccante | Riprendere un run del tempo 1 gia finito riportava il passo 5.501 (falso STOP dopo ~14 h); a 8.000 la ripresa era rifiutata | Passo corretto (`i = start - 1`), ripresa accettata anche a 8.000 |
| B3 | La catena poteva leggere un verdetto vecchio nello stesso log | I log di verdetti e dry si riscrivono a ogni chiamata |
| B4 | La predizione sul positivo non era sostenuta e l'ambito della chiusura era largo | Predizione e ambito riscritti (§6) |
| B5 | Testo della proroga senza il controllo; manca il controllo della 3060 su e32k; `registered` stampato sempre vero; `acc_unseen_rule`; disco | Allineati; controllo della GPU; flag per braccio nel CONFIG; lettura senza peso; 3,2 TB liberi |
| 4 (resto) | L'esito TETTO di e2k non era nel protocollo | Aggiunto (§3) |
