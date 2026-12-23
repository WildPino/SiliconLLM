# Sparse Capacity: piano e gate

**Ramo:** `research/sparse-capacity`, aperto il 2026-11-17 da `SirProjects`.

**Questo file e la fonte unica del piano.**
- Ogni protocollo, risultato e commit del ramo dice a quale fase e a quale domanda serve.
- Il registro corto sta in [`INDEX.md`](INDEX.md); la letteratura letta in [`LITERATURE.md`](LITERATURE.md).

## 1. Le domande

| Sigla | Domanda | Perche conta |
|---|---|---|
| **D-0** | A parametri attivi e token fissi, una banca di esperti piu grande abbassa il BPB su questa architettura? | Se no, le altre due non hanno senso |
| **D-M** | Su un PC consumer si puo addestrare una banca di micro-esperti **piu grande della VRAM**, tenuta nella RAM dell'host, con la stessa qualita dell'addestramento solo-GPU e a un ritmo utilizzabile? | E il metodo: il contributo minimo del programma |
| **D-R** | A nucleo fisso, una banca piu grande migliora **solo la conoscenza** o anche il **ragionamento**? | E la domanda forte. La letteratura sui MoE classici dice "solo la conoscenza"; con micro-esperti non e misurata |

**Il PC consumer di D-M e questo:**
- GPU: RTX 3060 da 12 GB;
- CPU: Ryzen 5 3600X, AVX2 senza AVX-512 ne AMX;
- RAM: 80 GB DDR4-3200;
- in piu, la quota Kaggle T4.

## 2. Cosa vale come successo

- **Risultato minimo (D-M):** le fasi 3 e 4 passano. Ne esce un metodo misurato e rifacibile che allena su questo PC una
  banca oltre la VRAM, entro 2σ dall'addestramento solo-GPU, ad almeno il 50% del suo ritmo.
- **Risultato pieno (D-R):** in piu, a nucleo fisso il ragionamento sale con la banca oltre il rumore, misurato separato
  dalla conoscenza.
- **Non e un obiettivo:** un chatbot, l'instruction tuning, l'allineamento.
- **Dal 2026-12-22 D-R e una lettura,** non un gate: le sonde D-R (rubriche con nome, EX) restano nel flusso della
  fase 6, senza bracci in piu (fase 6 qui sotto).

## 3. Vincoli

- **Il modello e originale.**
  - Nessun peso di modelli pre-addestrati esterni: ne come inizializzazione, ne come insegnante, ne come donor.
  - Nessun testo generato da LLM esterni.
  - Solo corpora pubblici scritti da persone, e il tokenizer si allena qui.
- **Le regole di ricerca del repo valgono tutte:**
  - protocollo pushato prima del run, CONFIG stampato;
  - controllo banale per ogni metrica primaria, letteratura letta prima;
  - revisore indipendente oltre 10 h di GPU o per una metrica nuova;
  - dopo un FAIL una sola raccomandazione;
  - protocollo di circa 3 pagine, risultato di circa 2.
- **Un valore non finito interrompe il run,** senza saltarlo in silenzio.
- **Gli artefatti grandi** non vanno in git: si registrano percorso e SHA-256.

## 4. Cosa sappiamo prima di misurare

- **Probe-4:** un MoE E32 x h128, top-8, batte il denso a 22,5 M parametri totali. Un seme solo, 4k passi
  (`docs/SCALEUP_ARCHITECTURE.md` §3.5).
- **Rung-1:** D256 N96 L8 swa@5, E32 x h128 top-8, addestrato per 183.104 passi, BPB P62 0,9277. Il confronto con la sua
  versione densa (`stage_D`) non e mai stato letto (`docs/PHASE64_RUNG1_RUN_RECORD.md` §5).
- **Fase 64.1:** a queste taglie la velocita d'inferenza ha un margine di 12-130 volte; il muro e l'addestramento
  (`docs/PHASE64_BUDGET.md` §4).
- **Letteratura** ([`LITERATURE.md`](LITERATURE.md)):
  - "GPU per il nucleo, esperti in RAM" e gia fatto per il fine-tuning su server (KTransformers-FineTune, OOM, ES-MoE);
  - OOM misura lo streaming dei pesi sulla GPU 26-60 volte piu veloce del calcolo degli esperti sulla CPU;
  - a tavolino la CPU conviene solo sotto circa 5 token per esperto per passo;
  - nei MoE classici la banca porta conoscenza piu che ragionamento.

## 5. Le fasi

Solo la prossima fase e dettagliata.
- **A fine fase:** un risultato di al massimo 2 pagine, con una sola raccomandazione; l'utente decide il passaggio alla
  successiva.
- **Se una fase fallisce,** il suo "se va male" e scritto qui prima.

### Fase 0: l'avvio (IN CORSO)

- **Consegna:**
  - questo piano, l'indice e la nota di letteratura, pushati;
  - l'audit di `benchmarks/phase64/mve/` contro la quantizzazione di `benchmarks/phase60/engine.c` (scala per riga, 63
    livelli), che serve alla fase 2.
- **Gate:** nessuno.

### Fase 1: le prove economiche (DETTAGLIATA)

Sono due prove indipendenti, e ognuna puo chiudere una strada.

**1a. Il gate 1 del rung-1 (D-0, solo CPU).**
- **Domanda:** sul testo P62 code-val, il rung-1 con la banca (`stage_E`, `stage_F`) batte la sua versione densa
  (`stage_D`)?
- **Limite noto:** la versione densa e il punto prima della divisione in esperti, quindi ha visto meno token. Il
  risultato e un indizio su D-0, non la risposta.
- **Il protocollo registra prima della lettura:** il confronto, la soglia (in unita di σ_seed ≈ 0,005 BPB) e il
  controllo banale.
- **Dati:** i pesi sono in `D:/_ktmp/mainrun_final/`. Il testo P62 sta su E:, oggi scollegato, e si legge quando torna.
- **Esito:**
  - se la banca e peggio del denso, e una bandiera rossa su D-0: se ne parla prima della fase 2;
  - altrimenti la fase 2 parte.

**1b. Magazzino contro officina (D-M, CPU e GPU, macchina scarica).**
- **Domanda:** sul 3600X con la 3060, sotto quanti token per esperto per passo (r*) conviene calcolare un esperto sulla
  CPU (forward, backward e aggiornamento) invece di portarne i pesi sulla GPU e riportarne il gradiente?
- **Bracci:**
  - esperti h128, h8 e h1 (stile PEER) a D = 256;
  - r da 1 a 128;
  - CPU a 6 thread: fp32, e il kernel LUT ternario nel forward;
  - PCIe misurata nei due versi.
- **Predizione a tavolino:** r* ≈ 5 con PCIe a 25 GB/s, ≈ 11 a 12 GB/s. La stima della CPU (200 GFLOP/s) non e misurata.
- **Controllo banale:** banda pura di RAM e di PCIe. Un tempo misurato sotto la banda vuol dire una misura sbagliata.
- **Esito:**
  - se r* ≥ 2 nel regime che si allenerebbe davvero (micro-esperti, passi da 16k token o piu), l'angolo CPU esiste e la
    fase 3 lo usa: posto scelto per esperto, a seconda del suo r;
  - se la CPU perde anche a r = 1, il metodo e lo streaming, gia pubblicato da OOM: D-M diventa ingegneria, e si decide
    se il programma continua solo per D-R.
- **Costo:** ore, a macchina scarica, con il via dell'utente.

### Fase 2: la prova piccola su E (PROTOCOLLO: [`F2_BANK_PROTOCOL.md`](F2_BANK_PROTOCOL.md))

Il protocollo sostituisce i bracci e la base qui sotto (base m1 invece del denso, h8, fino a m64); il perche sta nel suo §8.


- **Domande:** D-0 fatta bene, e D-R.
- **Il nucleo e fisso,** con la forma del rung-1: D256 N96 L8 swa@5.
- **Bracci:** solo GPU, banche che entrano nella 3060. Il denso e E ∈ {32, 256, 2048}, a pari parametri attivi e pari
  token, con almeno 10⁵ token per esperto.
- **Misure:**
  - BPB su testo tenuto da parte;
  - una sonda di conoscenza e una di ragionamento, separate, con compiti sintetici scelti dalla letteratura (per
    esempio la rubrica e il cammino minimo di Mixture of Parrots);
  - il controllo banale di ciascuna.
- **Gate, registrati nel protocollo:**
  - **D-0 PASS:** il BPB scende con E in modo monotono, e il guadagno al punto piu grande e almeno 4σ;
  - **D-R VIVA:** la sonda di ragionamento sale con E di almeno 2σ, a nucleo fisso.
- **Budget:** fissato nel protocollo, con il revisore (regola 6). La precisione (ternaria o bf16) la decide il
  protocollo, dopo l'audit della fase 0.
- **Se va male:**
  - D-0 FAIL: il programma si chiude con un rapporto;
  - D-0 PASS e D-R piatta: "non mostrato" a questa scala; si va avanti con il metodo, la domanda resta aperta e le
    sonde K e R restano letture nelle fasi 3 e 4;
  - D-R viva: le fasi 3 e 4 la misurano di nuovo a banche piu grandi.

### Fase 3: il metodo (ABBOZZO)

- Il trainer tiene la banca nella RAM, nella forma decisa dalla 1b.
- **Gate:**
  - equivalenza con l'addestramento solo-GPU su un braccio della fase 2: BPB entro 2σ, curve sovrapposte;
  - ritmo almeno al 50% di quello solo-GPU, a pari parametri attivi.

### Fase 4: oltre la VRAM (FINITA: [`F4_BEYOND_VRAM_RESULT.md`](F4_BEYOND_VRAM_RESULT.md); protocollo [`F4_BEYOND_VRAM_PROTOCOL.md`](F4_BEYOND_VRAM_PROTOCOL.md))

- Almeno una banca che non entra nella GPU (banca piu stato ≥ 20 GB), con gli stessi parametri attivi e la stessa soglia
  di token per esperto.
- **Gate:** il BPB scende ancora con log E, senza saturazione precoce, e la sonda di ragionamento e riportata.
- **Molti piu token per esperto della fase 2.** Nella fase 2 il guadagno si appiattisce da m16 a m64, ma i distacchi
  fra le banche crescono per tutto il run ([`F2_BANK_RESULT.md`](F2_BANK_RESULT.md) §3). L'appiattimento puo essere
  scarsita di token (m64: 0,94 M token per esperto). Per vedere se la curva si riapre, il budget di token per esperto
  si fissa nel protocollo, molto sopra quello della fase 2.
- **Router economico** (per esempio le chiavi prodotto di PEER, arXiv 2407.04153, al posto della scansione piena):
  - serve comunque per banche grandi, perche la scansione piena cresce con E;
  - toglie l'ambiguita della fase 2 fra router e banca: a m64 il router era 16,8 dei 27,8 M attivi.
- **Prima della fase 4:** la sonda R nuova (F2, §5), come da piano. Fatta: D-R non misurabile a nucleo D256
  ([`RT_PROC_CALIB2_RESULT.md`](RT_PROC_CALIB2_RESULT.md)).
- **Letture nel flusso:** K, la rubrica esplicita e P con nome (64 e 512), con le cifre separate. Non sono gate.
- **Il gate su log E si legge a parita di router e di token:** almeno un braccio con una banca che entra nella GPU, lo
  stesso router e gli stessi token del braccio oltre la VRAM. La serie della fase 2 (scansione piena, 60 M token) non
  e confrontabile.
- **Ripiego per D-R, registrato prima del run:** se nel run della fase 4 la rubrica esplicita non supera la regola
  registrata (margine di almeno 0,10 e 4 errori standard sul controllo piu forte), dopo la fase 4 si apre una fase
  dedicata a D-R con un nucleo piu grande, da dimensionare allora. D-R non si chiude: cambia scala.

### Fase 5: nel motore (FATTA IL 2026-12-08, D-M PASS: [`F5_ENGINE_RESULT.md`](F5_ENGINE_RESULT.md); protocollo [`F5_ENGINE_PROTOCOL.md`](F5_ENGINE_PROTOCOL.md))

- Export nel motore C di e8k ed e32k, le banche della fase 4; parita dei logit con PyTorch; tok/s.
- **Prima di tutto, la RAM di e32k.** Nel run della fase 4 il trainer ha occupato molto piu dei 25,8 GB di stato. Si
  cerca la causa con un profilo della memoria da checkpoint, e si scrive quanta RAM serve davvero per e32k e per una
  banca da 40 GB. Nessun numero di RAM va in un documento pubblico finche non e spiegato.
- **D-R a nucleo D256 e "non mostrato con sonde sature", non chiuso.** Nella fase 4 la rubrica esplicita passa in
  tutti i bracci, ma le rubriche con nome (64 e 512 funzioni) sono gia sature in e2k. Si registra prima una sonda di
  procedure con rubriche abbastanza grandi da lasciare e2k in basso, come K16384 per la memoria, con regola e
  controlli scritti prima. Entra nel prossimo run di allenamento; non blocca la fase 5.

### Fase 6: il modello da mostrare (DIREZIONE DEL 2026-12-22; bozza [`F6_BOZZA.md`](F6_BOZZA.md), da rifare)

- **Cosa e:** la fase 6 e il modello da mostrare, non un esperimento su D-R. Le sonde D-R (rubriche con nome, EX)
  restano letture nel flusso: niente gate D-R, niente bracci in piu per D-R.
- **Il nucleo** si sceglie per qualita sul testo e ore di allenamento. m2h e ibrido sono pari sul testo
  ([`F6_CORES_RESULT.md`](F6_CORES_RESULT.md)). Si usano le ore della fase 6 con la leva migliore disponibile per
  ciascun nucleo: lo scan fuso su Windows, poi quelle di Linux se la sessione si fa ([`F6_LINUX.md`](F6_LINUX.md)).
  - **Regola:** ibrido se le sue ore stanno entro il 15% di quelle di m2h, altrimenti m2h.
  - L'induzione dell'ibrido (EX 0,161 e 0,160 su due seed) e un vantaggio in piu, non il criterio.
  - Accanto alle ore, i token al mese per nucleo.
  - **Applicata il 2026-12-22 ([`F6_SCAN_KERNEL.md`](F6_SCAN_KERNEL.md)): ibrido,** con lo scan fuso ~331 h contro ~323
    di m2h; si riapplica con i tempi di Linux se la sessione si fa.
- **Prima del protocollo della fase 6, in quest'ordine:**
  1. il confronto con una tabella stile Engram a D256, a pari parametri della banca e2k, sullo stesso nucleo e con gli
     stessi 240 M token degli e2k della scelta del nucleo; letteratura letta prima, protocollo pushato prima del run,
     revisore oltre 10 h di GPU;
  2. una pagina "linea d'arrivo" (~2 pagine) da approvare: il claim con quattro predizioni da misurare, la suite di
     valutazione, i riferimenti, i dati e la taglia.
- **Linea d'arrivo approvata il 2026-12-23 ([`F6_ARRIVO.md`](F6_ARRIVO.md)),** budget di 4 settimane. Prima del
  protocollo:
  - il profilo del passo della banca a D384 (e2k, e16k), a PC fermo, con la leva misurata se ce n'e una forte;
  - il controllo su Pythia ai token della taglia, da cui il protocollo sceglie la taglia;
  - il braccio senza banca continua fino alle ore della banca piccola: e una lettura, senza soglia.

## 6. Regole contro la deriva

- **Ogni sonda D-R futura passa prima una taratura corta dell'esplicita** (lezione della rubrica grande, 2026-12-10).
  Un run corto, con soglia e tetto di ore scritti prima, risponde a "il nucleo sa eseguire questa famiglia quando la
  procedura e scritta?". Solo se passa la sonda entra in un run lungo. Il soffitto dell'oracolo dice se l'informazione
  c'e, non se il nucleo sa usarla.

- **Ogni lavoro nomina la fase e la domanda** (D-0, D-M o D-R). Un lavoro che non serve a nessuna delle tre non si fa
  senza il via dell'utente.
- **Ogni risultato ha una riga in `INDEX.md`,** di al massimo 300 caratteri, che dice cosa cambia per D-0, D-M e D-R.
- **Due celle di fila su una deviazione** vogliono dire fermarsi e proporre il ritorno al piano.
- **Fuori programma:**
  - chatbot e instruction tuning;
  - donor e distillazione;
  - modifiche a `engine.c` prima della fase 5;
  - il livello di recall;
  - le alternative alla backpropagation.
- **Il piano cambia solo a fine fase,** con il via dell'utente, e la modifica si registra qui sotto.

## 7. Dal charter iniziale (2026-11-12, non nel repo)

Questo piano parte da un charter iniziale. Cosa ne toglie, e perche:

| Elemento del charter | Qui | Perche |
|---|---|---|
| Fase A con 11 bracci, 4-6 settimane | 4 punti (denso, E32, E256, E2048) nella fase 2 | Prima le prove economiche; la fase 2 si dimensiona sull'esito della fase 1 |
| H2 granularita (h8 contro h128) | rinviata dopo la fase 2 | Krajewski 2024: oltre G = 16 il costo del routing domina; si decide con l'esito della 1b |
| H3 ternario contro bf16 | la precisione e decisa nel protocollo della fase 2 | Serve prima l'audit della fase 0 |
| H5 router a chiavi prodotto contro scansione piena | nella fase 4 (deciso dopo la fase 2) | Serve per banche grandi e separa il router dalla banca |
| P1 "si spostano le attivazioni, non i pesi" | sostituita dalla misura 1b | Smentita a tavolino e da OOM nel regime di addestramento ([`LITERATURE.md`](LITERATURE.md) §3) |
| Metrica unica, BPB | BPB piu le sonde di conoscenza e di ragionamento | Il BPB premia anche la conoscenza: da solo non risponde a D-R |

## Registro delle modifiche al piano

| Data | Modifica |
|---|---|
| 2026-11-17 | Piano iniziale, fasi 0-5 |
| 2026-11-18 | Dopo la 1b (GRIGIO, via dato): il metodo e lo streaming, il programma continua per D-R. La granularita (H2, §7) si decide nel protocollo della fase 2, non dopo: h8. |
| 2026-11-18 | Via alla fase 2 con una modifica: una D-R piatta alla fase 2 non chiude la domanda sul ragionamento. A quella scala (nucleo 4,6 M, 60 M token) vale "non mostrato"; le sonde K e R restano letture nelle fasi 3 e 4. |
| 2026-11-18 | Dopo la 1a (BANDIERA ROSSA), via alla fase 2 come registrata, con una regola di futilita: dopo m1 s0 e m64 s0, se BPB(m64) > BPB(m1) − 0,005 ci si ferma e si scrive il risultato. Nessun'altra lettura intermedia. |
| 2026-11-26 | Fine fase 2 (D-0 PASS, D-R non misurabile), via alla fase 3: m16 s0 con la banca nella RAM in streaming, gate del piano. Fase 4: molti piu token per esperto (i distacchi crescevano fino alla fine), router economico; sonda R nuova prima. |
| 2026-11-27 | Fine fase 3 (D-M PASS, 3,3 ns per parametro della banca). Proposto per la fase 4: togliere almeno meta del costo per parametro, e misurare il ritmo contro il passo di m1. Prossimo passo da piano: la sonda R nuova. |
| 2026-11-28 | Dopo la seconda taratura delle sonde R (D-R non misurabile a nucleo D256), via alla fase 4 a nucleo D256 per D-M: banca ternaria sul bus (kernel fuso), bersaglio 20 GB, letture K / esplicita / P64-P512. Il gate su log E si legge a parita di router e token (un braccio piccolo nella GPU). Ripiego per D-R: se l'esplicita non passa nel run della fase 4, dopo si apre una fase D-R con un nucleo piu grande. |
| 2026-11-28 | Protocollo della fase 4 registrato. Il ritmo (G1) si legge contro lo stesso codice sulla GPU, m1 resta una lettura (motivo nel protocollo, §8); aggiunta l'equivalenza lunga e2k-h (G0). D-M = G0 e G1; il gate su log E e G2. |
| 2026-11-28 | Via ai run della fase 4 come registrata. Aggiunte prima dei run due letture: il ritmo proiettato con un calcolo sparso al costo del banco denso di m1, e la regola su P con nome (e32k contro e2k) se l'esplicita passa in e32k. |
| 2026-12-07 | Fine fase 4: D-M PASS (ritmo 0,709 con 25,8 GB sull'host), G2 PASS sulla soglia (e8k→e32k 0,0052; K16384 0,054→0,160). D-R misurabile a nucleo D256 per il ripiego (esplicita 0,924), nessun segnale su P con nome. Proposta: fase 5 con e8k ed e32k. |
| 2026-12-07 | Via alla fase 5 con e8k ed e32k (export nel motore, parita dei logit, tok/s). Prima la causa della RAM di e32k e la RAM vera per e32k e a 40 GB. D-R a nucleo D256: non mostrato con sonde sature; una sonda di procedure che e2k non risolve, registrata prima, entra nel prossimo run. |
| 2026-12-07 | Fase 5, RAM di e32k: cause trovate e corrette (thread per passo con pool OpenMP perso, load non mappato), equivalenza 13/13. ~32 GB residenti, 47 impegnati di cui 15 della GPU ([F5_RAM_E32K](F5_RAM_E32K.md)). Sonda D-R grande registrata. |
| 2026-12-08 | Fase 5: protocollo del motore registrato ([F5_ENGINE_PROTOCOL](F5_ENGINE_PROTOCOL.md)), D-M = G-P e G-T. Run D-R preparato (e2k s0, e2k s1, e32k; dry fatti), emendamento in DR_PROC_BIG §5; aspetta il via. |
| 2026-12-08 | Via al run D-R senza e8k (e2k s0, e2k s1, e32k; stop dopo e2k s0 se non misurabile); e8k solo con un segnale. Parita del motore: PASS anche su e8k ed e32k (top-1 0,056% e 0,032%), uguale bit a bit a 1 e 6 thread, piantato fallisce. |
| 2026-12-08 | Fine fase 5: D-M PASS ([F5_ENGINE_RESULT](F5_ENGINE_RESULT.md)). G-P passa su e8k ed e32k; G-T e32k/e8k 0,992 a 1 thread (65,7 contro 66,3 tok/s), RAM del motore = file (0,72 GB per e32k). Quota della banca nel tempo non misurata. Run D-R in corso. |
| 2026-12-10 | D-R, rubrica grande: NON MISURABILE dopo e2k s0 ([DR_PROC_BIG_RESULT](DR_PROC_BIG_RESULT.md)). Positivo con nome 0,000, esplicita 0,000: cifre al caso, σ∘π non si esegue nemmeno scritta. Catena ferma per regola (~50 h). Proposta: D-R chiusa a D256, passa al nucleo piu grande. |
| 2026-12-10 | Si a chiudere D-R a D256 come non misurabile, dopo un solo controllo a tetto fisso: l'esplicita di una famiglia unica costruita dalle operazioni della fase 4, ripresa da e2k. Lezione registrata in §6: taratura corta dell'esplicita prima di ogni sonda D-R. |
| 2026-12-10 | Taratura dell'esplicita a D256 registrata ([AFF_CALIB_PROTOCOL](AFF_CALIB_PROTOCOL.md)): affperm (~25,9 bit) e aff (~21,3 bit) a pari quota, ripresa di e2k, soglia 0,5, controllo esplicita fase 4 > 0,7, tetto 11 h. Via alla cella di taglia della fase 6 (con D768). |
| 2026-12-11 | Taratura D-R, emendamento prima della fine del run (passo ~450): se nessuna variante passa ma l'esatta sale nell'ultimo quarto oltre un margine dalla dispersione delle letture, l'esito e "non ancora" e si propone un prolungamento; curve piatte: chiusura. |
| 2026-12-11 | Taratura D-R: NON SA ([AFF_CALIB_RESULT](AFF_CALIB_RESULT.md)). Controllo 0,958; affperm e aff 0,007 su 0,5; curve piatte (Δ +0,007 < 0,033). D-R a D256 chiusa. Diagnosi: l'ultima cifra sempre giusta, le altre ~0,21. |
| 2026-12-11 | Fase 6: leve fatte (calcolo sparso a blocchi di token, accumulo con la banca sull'host; equivalenza PASS). La VRAM la prende soprattutto lo scan dell'SSM, non la banca: bozza corretta. Seconda cella di taglia in catena. |
| 2026-12-11 | Test di meccanismo registrato ([ATTN_MECH_PROTOCOL](ATTN_MECH_PROTOCOL.md)): da zero sulla sola esplicita a 512 token, controllo RoPE, ibridi con 1, 2, 4 attenzioni, D512 solo se nessuno esegue. Decide le attenzioni del nucleo della fase 6. Revisore: 2 obiezioni bloccanti accolte. |
| 2026-12-12 | Test di meccanismo VOID ([ATTN_MECH_RESULT](ATTN_MECH_RESULT.md)): rope al caso, risposta a ln 10 (y = a·x + b non ha parti che abbassano la loss, come una parita). Pilota con righe b = 0 / a = 1 / piene: rope 0,969. Proposto l'emendamento 1, aspetta il via. |
| 2026-12-12 | Si all'emendamento 1 (flusso a tre parti, solo aff), registrato con una regola: se a1 esegue, D-R a D256 e chiusa per il flusso, non per il nucleo, e prima della fase 6 si propone una prova D-R dai checkpoint e2k ed e32k con le parti facili. Dopo il verdetto: leva dello scan con ricalcolo. |
| 2026-12-14 | Emendamento 1 INCOMPLETO ([ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)): ibridi a 0, uscite SSM esplose; con RoPE uguale. Nucleo della fase 4 sano. a1 con RMSNorm prima di out_proj (Mamba-2 §7.1): norme sane, ancora 0. Eseguono solo i nuclei di sola attenzione. |
| 2026-12-14 | Deciso: test di meccanismo INCOMPLETO, la pista resta nucleo SSM + banca. Prima la taratura AFF v2 ([AFF_CALIB2_PROTOCOL](AFF_CALIB2_PROTOCOL.md)). Alla scelta del nucleo della fase 6, sul testo: ibrido di oggi, sola attenzione, SSM in stile Mamba-2. |
| 2026-12-16 | Taratura AFF v2: ESEGUE ([AFF_CALIB2_RESULT](AFF_CALIB2_RESULT.md)), aff 0,566 su 0,5, controllo 0,956. D-R a D256 chiusa per il flusso, non per il nucleo. Proposta, aspetta il via: prova D-R in due tempi (ricetta v2 su e32k, poi rubriche aff con nome su e2k ed e32k), ~38 h. |
| 2026-12-16 | Si alla prova D-R in due tempi, registrata ([DR2_PROTOCOL](DR2_PROTOCOL.md)): proroga del tempo 1 di e32k a 8.000 passi se NON ANCORA, esplicita aff accanto al guadagno, letture per cifra; rubriche 1.024/2.048/4.096; la regola si legge sulle cifre mai viste per posizione. |
| 2026-12-17 | Prova D-R in due tempi NON MISURABILE (POSITIVO) ([DR2_RESULT](DR2_RESULT.md)): sulle cifre nuove 0,001, coppie viste ricordate, regola no; ferma prima di e32k per regola. D-R a D256 chiusa in questo ambito, va alla fase 6 con le rubriche con nome. |
| 2026-12-17 | Confronto dei nuclei della fase 6 registrato ([F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md), leva in [F6_SCAN_LEVER](F6_SCAN_LEVER.md)): testo dei tre nuclei con la ricetta f6, poi D-R da esempi e da definizione; attn scelto = la scelta torna all'utente. |
| 2026-12-22 | Confronto dei nuclei ([F6_CORES_RESULT](F6_CORES_RESULT.md)): m2h per le ore a pari BPB; definizioni tenute e non applicate da nessun nucleo; solo l'ibrido induce da esempi (0,161). Scelta del nucleo sospesa a un s1 dell'ibrido. |
| 2026-12-22 | Emendamento 1 ([F6_CORES_EM1](F6_CORES_EM1.md)): s1 del tempo 2 dell'ibrido; la scelta del nucleo non si fa da sola, torna all'utente con ore e token al mese dopo s1 e pagina sulle leve. |
| 2026-12-22 | Seed 1 dell'ibrido: INDUCE regge (EX 0,160 contro 0,023, 8,8 SE). Direzione: la fase 6 diventa il modello da mostrare, D-R resta lettura nel flusso; nucleo per qualita e ore (ibrido se entro il 15% di m2h); prima confronto Engram a D256 e pagina linea d'arrivo. |
| 2026-12-22 | Regola del nucleo applicata ([F6_SCAN_KERNEL](F6_SCAN_KERNEL.md)): con lo scan fuso in Triton l'ibrido fa ~331 h della fase 6 contro ~323 di m2h (+2,7%, dentro il 15%): nucleo ibrido. Il motore lo esegue gia. Controllo di 2.000 passi prima di un run lungo. |
| 2026-12-23 | Protocollo F6_ENGRAM registrato ([F6_ENGRAM_PROTOCOL](F6_ENGRAM_PROTOCOL.md)): banca e2k contro tabella stile Engram pura a pari parametri, D256, tabella in FP8; DIMOSTRATA porta (d) nella linea d'arrivo, PARI o CONTRO una cella a pari byte. |
| 2026-12-23 | Linea d'arrivo approvata ([F6_ARRIVO](F6_ARRIVO.md)): budget 4 settimane; prima del protocollo, profilo del passo della banca a D384 e controllo su Pythia, da cui la taglia; il braccio senza banca continua a pari ore, come lettura. |
