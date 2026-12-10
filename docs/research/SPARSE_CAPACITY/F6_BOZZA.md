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
- **Ore: oggi non si possono dire con precisione.** A D256 un passo dura 6,3 s per 8.192 token, e la GPU e usata
  all'~1% del suo calcolo: il tempo va in overhead, non in calcolo. A D512 L12 un passo dura fra 1,5 volte (se conta
  il numero di strati) e 6 volte (se conta il calcolo, D²L). Cioe:

  | | Per braccio | Tre bracci |
  |---|---|---|
  | Stima a tavolino | 77-310 h | 230-930 h (10-39 giorni) |

  La cella di taglia (§4, passo 1) misura il numero vero prima del protocollo.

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
3. **Protocollo,** con revisore (regola 6: piu di 10 h di GPU).
4. **Il via dell'utente.**
5. Il run, in catena con lo stop dopo e2k s0 come nel run D-R.

**Costo prima della decisione sul run:** ~2 h per la cella e il tetto della taratura (da fissare, nell'ordine di
10-20 h).
