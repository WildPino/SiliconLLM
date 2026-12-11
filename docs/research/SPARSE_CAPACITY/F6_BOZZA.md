# F6: nucleo piu grande con D-R dall'inizio, la bozza

2026-12-10. **Stato: BOZZA.** Via dato il 2026-12-10 ai passi 1 e 2 di §4 (cella di taglia e taratura). Il run lungo resta da
approvare dopo il protocollo. Le fasi 0-5 del [piano](PLAN.md) sono
finite: D-0 e D-M PASS, D-R non misurabile a nucleo D256 ([`DR_PROC_BIG_RESULT.md`](DR_PROC_BIG_RESULT.md)).

**Perche.** A D256 le procedure che il nucleo sa eseguire saturano, e quelle uniche non si eseguono. La banca invece
discrimina sulla memoria (K16384: e2k 0,005, e32k 0,160). D-R chiede se la banca aiuta anche le procedure: serve un
nucleo che le sappia eseguire.

**Riga sulla tesi.** Un nucleo da ~20 M resta lontano dal 100B. Un PASS direbbe che, con un nucleo che sa eseguire le
procedure, la capacita della banca compra procedure e non solo fatti. Un FAIL con l'esplicita che passa direbbe che
la banca, a questa scala, tiene solo fatti.

## 1. Taglia

Vincoli della macchina:
- **RAM:** stato della banca sull'host ≤ ~40 GB. La fase 4 usava 16 byte per parametro (25,8 GB per 1,61 G), quindi
  ≤ ~2,5 G parametri. Il residente misurato era ~1,25 volte lo stato (F5_RAM_E32K).
- **GPU (12 GB):** nucleo e Adam (16 byte per parametro), codici a 2 bit della banca, attivazioni con il checkpointing
  gia attivo. Con la micro-batch che entra, piu passi di accumulo.

Parametri contati con il codice del modello (`sc2_model.Student`, attivo = 4D, esperti da 8):

| Nucleo | Nucleo senza MLP | Banca per 1k esperti | Banca grande (≤ 2,5 G) | Banca piccola (1/8) |
|---|---|---|---|---|
| D256 L8 (fasi 2-5) | 4,6 M | 49 M | e32k 1,61 G | e2k (1/16) |
| D384 L10 | 11,2 M | 92 M | e24k 2,2 G | e3k |
| **D512 L12** | **22,2 M** | **147 M** | **e16k 2,36 G (37,7 GB)** | **e2k 0,29 G** |
| D768 L16 | 62,0 M | 295 M | e8k 2,36 G | e1k |

- **Proposta: D512 L12,** circa 5 volte il nucleo attuale, con e2k contro e16k. Il rapporto e 8 e non 16, perche la
  RAM non basta. D768 lascia una banca di soli 8k esperti; D384 e il ripiego se D512 e troppo lento.
- **Tutte e due le banche sull'host,** cosi i due bracci fanno la stessa strada di codice (nella fase 4 e2k era sulla
  GPU).
- **Gli esperti attivi passano da 128 a 256** (attivo = 4D). Il router a chiavi prodotto resta quello della fase 4.

## 2. Token e ore

- **240 M token per braccio,** come la fase 4. Le esposizioni di K e delle rubriche restano quelle gia tarate. Per un
  nucleo da 22 M sono ~11 token per parametro: il nucleo e sotto-allenato, ma D-R confronta bracci con gli stessi
  token.
- **Bracci:** e2k s0, e2k s1 (il secondo seed che la regola D-R chiede), e16k s0. e8k solo con un segnale.
- **Ore misurate dalla cella di taglia** (2026-12-10, `results/sparse_capacity/f6_size.json`; banche sull'host,
  allocatore limitato alla memoria fisica, PC in uso con carico 1-16%):

  | Nucleo | Banca | Micro-batch che entra | tok/s | Ore per 240 M token | RAM privata dell'host |
  |---|---|---|---|---|---|
  | D384 L10 | e2k | 4 (16 e 8 OOM) | 562 | 119 | 18 GB |
  | D384 L10 | e16k (1,51 G) | 4 | 291 | 229 | 45 GB |
  | D512 L12 | e2k | 4 | 358 | 186 | 19 GB |
  | D512 L12 | e16k (2,42 G) | 4 | 189 | 353 | 55 GB |
  | D768 L16 | e1k | 2 (16, 8, 4 OOM) | 134 | 498 | 22 GB |
  | D768 L16 | e8k (2,42 G) | nessuna, nemmeno 2 | - | - | 63 GB |

  - **Tre bracci** (banca piccola s0 e s1, banca grande): D384 ~466 h (~19 giorni), D512 ~725 h (~30 giorni). D768 non
    entra con la banca grande.
  - **Il limite e la VRAM della banca, non il nucleo.** Il calcolo sparso materializza un'attivazione per ogni coppia
    (token, esperto): N · k · D valori. Nel backward c'e un buffer da N · k · D in fp32: a D512 con 16 sequenze sono
    ~4 GB per strato. Gli esperti attivi crescono con D (k = 4D / 8), quindi questa memoria cresce con D².
  - **Il costo dell'host e per passo, non per token.** Con passi da 2.048 token l'aggiornamento della banca grande si
    paga quattro volte di piu per token: e la differenza fra e2k ed e16k (5,7 contro 10,8 s a passo a D512).
- **Due leve d'ingegneria, prima del protocollo** (nessuna cambia la matematica):
  1. **Somma per gruppo invece del buffer per coppia** nel backward del calcolo sparso. Toglie il termine N · k · D e
     lascia entrare micro-batch piu grandi. Va tenuto deterministico (le somme atomiche sulla GPU non lo sono), con il
     selftest bit a bit della fase 4.
  2. **Accumulo dei gradienti con la banca sull'host:** passi da 8.192 token come nella fase 4, un solo aggiornamento
     dell'host per passo.
  Con le due leve le ore della banca grande dovrebbero avvicinarsi a quelle della piccola. Quanto, lo dice una seconda
  cella di taglia, non una stima.
- **Raccomandazione per ora:** D512 L12 resta il candidato. D384 L10 e il ripiego se le leve non bastano. D768 L16 non
  entra senza la leva 1.

## 3. Cosa misura

- **D-R, primaria:** le regole di `DR_PROC_BIG` (positivo con nome, rubrica decisa da e2k nella banda 0,05-0,50,
  soffitto dell'oracolo, secondo seed). La famiglia di funzioni e quella che passa la taratura del passo 2.
- **Letture:**
  - K;
  - l'esplicita;
  - BPB e top-1 di validazione;
  - D-M alla taglia nuova: ritmo del trainer, RAM dell'host, tok/s e RAM del motore C, con la parita contro PyTorch.
- **Cosa toglie** (da scrivere per intero nel protocollo):
  - nessun braccio denso, quindi D-0 non si rimisura;
  - nessuna banca intermedia, quindi la monotonia non si legge;
  - un solo seed della banca grande;
  - 240 M token, non un allenamento ottimo del nucleo.

## 4. Ordine, prima di qualunque run lungo

1. **Cella di taglia** (~2 h di GPU, via dato il 2026-12-10, `sc6_size.py`): tempo di un passo, picco di VRAM e RAM
   dell'host per D384 L10, D512 L12 e D768 L16, ciascuno con la banca piccola e la grande sull'host. Da qui le ore vere
   e la scelta del nucleo.
   - **Primo numero, dal collaudo della cella:** a D384 L10 entra solo una micro-batch di 4 sequenze (2.048 token,
     ~600 tok/s). Il limite e la VRAM delle attivazioni della banca (k esperti attivi per token), non il nucleo.
   - Con la banca sull'host il trainer non accumula i gradienti: una micro-batch piccola e un passo piccolo, e cambia
     la ricetta. Il protocollo dovra o aggiungere l'accumulo per la banca sull'host, o tenere passi da 2.048 token.
2. **Taratura dell'esplicita** (la regola del PLAN, §6): un run corto da zero sul nucleo scelto, con quota esplicita
   alta, soglia 0,5 e tetto di ore scritti prima. La fase parte solo se passa una famiglia con funzioni uniche per
   nome, che permetta una rubrica con informazione totale sopra la capacita della banca piccola.
   Le esatte si leggono anche per posizione: a D256 l'ultima cifra era sempre giusta e le altre a ~0,21
   ([AFF_CALIB_RESULT](AFF_CALIB_RESULT.md)).
3. **Protocollo,** con revisore (regola 6: piu di 10 h di GPU).
4. **Il via dell'utente.**
5. Il run, in catena con lo stop dopo e2k s0 come nel run D-R.

**Costo prima della decisione sul run:** ~2 h per la cella e il tetto della taratura (da fissare, nell'ordine di
10-20 h).
