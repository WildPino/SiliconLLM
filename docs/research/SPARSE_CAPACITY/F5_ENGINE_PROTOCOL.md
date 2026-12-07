# F5: nel motore, il protocollo

2026-12-07. Fase 5 del [piano](PLAN.md), domanda **D-M** (il metodo arriva fino all'inferenza). Prima parte, gia fatta:
la RAM di e32k ([`F5_RAM_E32K.md`](F5_RAM_E32K.md)).

**Stato: REGISTRATO** il 2026-12-08, prima delle celle di parita su e8k ed e32k e
prima della cella di tempo (`sc5_time.py`).

**Perche.** Le banche della fase 4 sono allenate. Il motore della fase 60 ha la forma fissata nel codice (6 strati,
32 esperti da 128 con router denso). Le banche di questa pista hanno invece:
- 8 strati;
- un router a chiavi prodotto;
- 2.048-32.768 esperti da 8 neuroni per strato, 128 attivi;
- x_proj a rango 26.

Serve un motore nuovo, `benchmarks/sparse_capacity/sc5_engine.c`, che legge la forma dal file.

**Riga sulla tesi.** La tesi vuole modelli con molti piu parametri della RAM attiva, veloci su un PC normale. Questa
fase misura due cose sul modello vero, non su un kernel:
- quanto costa un token quando la banca cresce 4 volte a parametri attivi fissi;
- quanta RAM occupa la banca nel motore (codici a 2 bit piu le scale).

Un PASS non dice niente sulla qualita a scala piu grande, ne sulla velocita con un nucleo piu grande.

## 1. Cosa si costruisce

- **Il motore** (`sc5_engine.c`), un token alla volta, con lo stato portato avanti:
  - **Nucleo in fp32,** come nell'allenamento:
    - scansione SSM e conv causale;
    - anello SWA da 128;
    - RMSNorm;
    - testa.
  - **Router:**
    - q = Wq x;
    - s1 = K1 q1 + b1, s2 = K2 q2 + b2;
    - top-128 esatto di s1_i + s2_j, fra i top-k1 × top-k2, fuso con un heap;
    - pesi softmax(scelti) × k. x non e quantizzato.
  - **Esperti:**
    - A1 su x;
    - gate e up come prodotti interi con le righe ternarie impacchettate (4 trit per byte), con il trucco del segno
      AVX2;
    - dReLU con il gate, per il peso del router;
    - A2 per esperto;
    - down con le scale per (esperto, uscita), tramite una tabella per byte;
    - le 128 uscite sommate nell'ordine degli slot.
  - **Determinismo:** i thread dividono solo uscite indipendenti. Ogni somma ha un ordine fisso, quindi i logit non
    dipendono dal numero di thread.
- **L'export** (`sc5_export.py`), dal checkpoint finale della fase 4:
  - codici e scale come `sc2_model.w_q` dei master in fp32;
  - per e32k conta i byte dei codici diversi da quelli del kernel con cui il run si e allenato.
- **Il riferimento** (`sc5_parity.py`):
  - il modello della fase 4 in fp32 sulla GPU, senza autocast e senza TF32;
  - legge il checkpoint, non il file del motore: un errore di layout nell'export si vede come parita fallita.

**Sviluppo su e2k.** Il motore si scrive e si corregge su e2k, che e quindi il braccio di sviluppo. Le celle che
decidono sono su e8k ed e32k, mai passati nel motore prima della registrazione.
- Un errore trovato su e2k: l'offset dei token letto a 32 bit (`long` su Windows). I primi due token coincidevano per
  caso.
- Dopo la correzione, la parita su e2k passa con le soglie di §3.

## 2. Celle

| Cella | Cosa | Macchina |
|---|---|---|
| P, parita | e8k ed e32k (e2k come lettura). 65.536 posizioni di validazione: 128 finestre da 512, stato azzerato a ogni finestra. Logit del motore a 1 e a 6 thread, del riferimento, del gemello nullo e del controllo piantato | Qualunque (non e un tempo) |
| T, tempo | e2k, e8k, e32k, a 1 e a 6 thread. 4.096 token di validazione uno alla volta, 5 ripetizioni dopo 64 token di riscaldamento | Libera: il run D-R in pausa |

- **Il gemello nullo:**
  - e il riferimento con ogni `nn.Linear` sommato in due meta dell'ingresso, cioe un riordino lecito delle somme in
    fp32;
  - misura quanto si allontanano due implementazioni corrette in fp32 su questo modello, compresi gli scatti dei
    quantizzatori A1 e A2 al confine di un arrotondamento.
- **Il controllo piantato:** il motore con A2 saltato (lo strato nascosto va al down senza quantizzazione). E un errore
  plausibile, che la parita deve vedere.

## 3. Gate

**G-P, parita**, per e8k e per e32k:
1. Il top-1 del motore diverge da quello del riferimento al massimo su max(3 × quello del gemello nullo; 0,1%) delle
   posizioni.
2. |BPB del motore − BPB del riferimento| ≤ max(3 × quello del gemello nullo; 0,00002).
3. I logit a 1 e a 6 thread sono uguali bit a bit.

- **Controllo banale:** il controllo piantato deve fallire 1 o 2 con le stesse soglie, altrimenti il gate e VOID (non
  vede un errore noto).
- Accanto si riporta il top-1 contro il token vero, del motore e del riferimento.
- **I due pavimenti sono tarati su e2k,** il braccio di sviluppo (`results/sparse_capacity/f5_parity_e2k.json`):

  | e2k | Top-1 diverso | ΔBPB |
  |---|---|---|
  | Gemello nullo | 0,058% | 0,000008 |
  | Motore, 1 e 6 thread (uguali bit a bit) | 0,085% | 0,000011 |
  | Piantato (A2 saltato) | 0,565% | 0,000050 |
  | Soglia | 0,174% | 0,000023 |

  - Il piantato fallisce tutti e due i criteri.
  - Con i pavimenti della bozza (0,2% e 0,001) il criterio sul BPB non lo vedeva.

**G-T, il costo di un token non dipende dalla banca**, a 1 thread:
- la mediana dei tok/s di e32k e almeno 0,8 di quella di e8k;
- anche il caso peggiore (il minimo di e32k sul massimo di e8k) sta sopra 0,75.
- Lo stesso rapporto a 6 thread e una lettura.
- **Controllo banale:** e2k contro se stesso in due serie da 5, cioe la dispersione del rapporto.

**D-M, fase 5: PASS se G-P e G-T passano.**

**Letture:**
- tok/s assoluti per braccio e per thread;
- RAM residente del motore contro la dimensione del file: codici, scale e nucleo;
- BPB del motore contro il BPB di validazione della fase 4, che era in bf16;
- byte dei codici diversi fra l'export e il kernel per e32k.

## 4. Cosa toglie al design

| Elemento | Qui | Perche |
|---|---|---|
| Prefill a blocchi, batch | no: un token alla volta | E il caso d'uso di un PC; il prefill non cambia il costo della banca per token |
| Exp veloce (polinomio, E3.5 della fase 60) | no: `expf` di libm | Prima la correttezza; si aggiunge solo con la sua parita |
| Riuso degli esperti fra token, speculazione | no | Fuori da questa fase |
| Nucleo ternario | no: il nucleo e in fp32, come nell'allenamento | Il design quantizza solo la banca |
| AVX-512, VNNI | no: AVX2 e FMA | Portabilita sulla classe x86-64-v3; il 3600X e il pavimento |
| Generazione campionata | no: token di validazione forzati | Stesso costo per token, ed e confrontabile con il riferimento |

## 5. Letteratura e modi noti di fallire

- **Chiavi prodotto** (Lample et al. 2019, arXiv 1907.05242, §3.1): il top-k sul prodotto cartesiano e esatto fra i
  top-k delle due meta. Il motore lo usa come l'allenamento, senza approssimazioni.
  - Modo noto di fallire: un top-k approssimato cambia gli esperti. Qui l'heap e esatto, e la parita lo controlla.
- **Prodotti ternari su CPU** (T-MAC, bitnet.cpp, gia citati in [`LITERATURE.md`](LITERATURE.md)): tabelle per byte e
  trucco del segno sono noti.
  - Modo noto di fallire: un accumulatore che trabocca. Qui |x| ≤ 63, con somme in int16 a coppie e int32 dopo.
- **Quantizzatori al confine:** un riordino delle somme in fp32 cambia un arrotondamento e fa scattare un'attivazione
  A1 o A2. Per questo la soglia di parita si misura sul gemello nullo e non e zero.

## 6. Predizioni e conduzione

- **Predizioni:**
  - G-P passa per tutti e due i bracci;
  - G-T fra 0,85 e 1,0. La banca di e32k (~690 MB) non entra nella cache come quella di e8k (~170 MB), ma per token
    si leggono ~200 KB per strato in tutti e due;
  - tok/s a 1 thread fra 60 e 200.
- **Ordine:**
  1. export di e8k ed e32k e riferimenti, sulla GPU (minuti, anche a run D-R in corso, perche non e un tempo);
  2. dump del motore e verdetto di parita;
  3. la cella T, con il run D-R in pausa (file `PAUSE`), una prenotazione e la macchina scarica;
  4. via la pausa.
- **Revisore** (regola 6): non richiesto, perche nessuna cella spende piu di 10 h di GPU e le metriche sono quelle
  delle fasi 60-63 (parita contro un riferimento, tok/s con la dispersione).
