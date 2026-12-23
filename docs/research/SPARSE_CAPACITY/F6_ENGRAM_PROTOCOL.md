# F6: la banca contro una tabella stile Engram a D256 (protocollo)

2026-12-23. Fase 6 del [piano](PLAN.md), prima del suo protocollo (direzione del 2026-12-22). Serve alla predizione (d)
della [linea d'arrivo](F6_ARRIVO.md): la banca fa meglio di una tabella stile Engram a pari parametri. La domanda e D-0
allargata: la capacita della banca contro una memoria piu semplice, con gli stessi parametri e gli stessi token.

**Riga sulla tesi.** E un test di confronto a D256: 105,6 M parametri totali, 11 M attivi, 240 M token di codice, V =
2.048. Non dice la risposta alla scala della tesi, ne su testo inglese con un vocabolario piu grande. Dice se al primo
gradino, a pari parametri, la banca porta piu di una tabella che prende tutta la capacita sparsa. Budget: ~14 h di GPU.

## 1. Letteratura letta

- **Cheng et al. 2026, Engram** (arXiv 2601.07372, letti §2, §3, §4.1, §6.2, §7, e il codice `engram_demo_v1.py` di
  github.com/deepseek-ai/Engram). Dal paper si prendono:
  - la compressione del tokenizer, con NFKC, minuscole e spazi (§2.2);
  - gli n-grammi di ordine 2 e 3, K = 8 teste per ordine, l'hash moltiplicativo-XOR e le tabelle di taglia prima (§2.2,
    §4.1);
  - le chiavi e i valori proiettati dagli embedding concatenati (eq. 2-3);
  - il gate σ(RMSNorm(h)ᵀ RMSNorm(k) / √d) (eq. 4), con la radice con segno del codice;
  - la convoluzione causale per canale, kernel 4, dilatazione 3, inizializzata a zero (eq. 5), e la somma al residuo
    prima del blocco (§2.3);
  - i moduli presto nella rete: nell'ablazione a 12 strati il migliore singolo e lo strato 2, e la configurazione di
    riferimento usa 2 e 6 (§6.2);
  - Adam sulle tabelle con lr x 5 e senza weight decay (§4.1).
- **Confronti nel paper:** PKM, PEER, UltraMem e Memory Layers sono citati solo nel §7, senza esperimenti. L'unico
  confronto e con OverEncoding (§3.2), a 3 G parametri e 100 G token. Nessun esperimento sotto 1 G parametri.
- **DeepSeek-V4.1-Flash** (arXiv 2609.19969, §2.1): 552 G parametri di backbone e 196 G di Engram. Il report non ha
  ablazioni di Engram ne confronti con memorie a chiavi. La configurazione dei moduli l'ho letta solo da un sommario e
  qui non si usa.
- **"Let the Gate Decide"** (arXiv 2610.35985, §1-§3): le tabelle di DeepSeek sono in FP8 (§1); il gate ha la radice
  con segno (eq. 3), come nel codice.
- **Modi noti di fallire:**
  - collisioni dell'hash e polisemia (§2.3);
  - meno precisione del gate negli strati presto (§2.2);
  - l'ablazione mette i rami multipli fra le tre parti che pesano di piu (§6.2), e qui mancano (§7);
  - il paper non separa il ragionamento dalla conoscenza.

**La domanda dell'utente** ("il paper o il report hanno gia il confronto con memorie a chiavi prodotto alla nostra
scala?"): no. Il confronto a D256 non esiste.

## 2. I bracci

Tutti con il nucleo ibrido scelto ([F6_SCAN_KERNEL](F6_SCAN_KERNEL.md)), la ricetta f6, lr 3e-3 (piloti di F6_CORES),
seed 0, gli stessi dati, lo stesso ordine e 240 M token (29.296 passi da 16 x 512).

| Braccio | Cosa | Parametri totali | Attivi | Passo (dry, D256) |
|---|---|---|---|---|
| **banca** | il run e2k dell'ibrido di F6_CORES (leva a blocchi), gia fatto. Esperti ternari, 2 bit per peso | 105.600.480 | 11,23 M | 2,03 s (scan fuso) |
| **tabella** (`hybrid_engram`) | le 8 banche sostituite dalla MLP densa ternaria della larghezza attiva (1.024 = 128 esperti x 8), piu due moduli stile Engram ai blocchi 1 e 4; righe lette in FP8 | 105.585.376 | 11,44 M | 0,40 s |
| **tabella vuota** (`hybrid_empty`) | lo stesso modulo con una riga per testa: nessuna informazione sugli n-grammi, stessi parametri attivi | 11.445.984 | 11,44 M | ~0,40 s |

- **La tabella:** 16 teste per modulo (2 ordini x 8), 91.948 righe per testa (primi vicini, meta sotto e meta sopra),
  32 valori per riga.
  - Sono 94,1 M parametri contro i 100,7 M della banca; la differenza va nelle proiezioni.
  - Le righe si leggono in FP8 e4m3 con una scala per riga e il gradiente dritto: il formato delle tabelle di DeepSeek.
  - In memoria fanno ~94 MB contro i ~25 MB della banca: **pari parametri, non pari byte.**
- **La tabella vuota** ha le stesse proiezioni, lo stesso gate e la stessa convoluzione. Separa il contributo della
  memoria da quello dei 0,53 M parametri attivi in piu del modulo.
- **Il codice** sta in `sc6_engram.py`; selftest 15/15, con i controlli piantati del §5.
- **La compressione** porta i 2.048 token a 1.846 id canonici (−10%; nel paper −23% su 128 k token).
- **Collisioni,** misurate sui primi 60 M token:
  - 531 mila 2-grammi distinti e 5,4 M 3-grammi distinti, contro 92 mila righe per testa;
  - pesando per frequenza, l'86% delle occorrenze di 2-grammi e il 51% di quelle di 3-grammi cade in una riga dove il
    loro n-gramma e il piu frequente. E una testa: le 8 teste usano hash diversi.
- **Lo scan.** I bracci nuovi usano lo scan fuso, che non ha mai allenato un modello. I controlli del §4 (regola 1) lo
  appaiano alla leva del braccio banca. Il dry dello stesso run con lo scan fuso parte uguale a quello di F6_CORES:
  perdita al passo 0 7,781209 contro 7,781207.
- **Tempi 1 e 2 delle letture D-R** (solo la tabella): lr costante 3e-4, con le tabelle a 3e-4 x il moltiplicatore.

## 3. Catena (`sc6_engram_chain.py`) e costi

| Passo | Cosa | Ore stimate |
|---|---|---|
| 0 | selftest di `sc6_engram` (controlli piantati compresi) e di `sc6_verdict` | 0,1 |
| 1 | controllo dello scan fuso: i primi 4.000 passi del run della banca con lo scan fuso; parita fuso/leva sul checkpoint finale della banca | 2,5 |
| 2 | pilota del moltiplicatore della tabella, 1 e 5, 1.000 passi ciascuno | 0,3 |
| 3 | tabella: dry e run di testo, parita fuso/leva sul suo checkpoint finale, tempo 1 e tempo 2 delle letture D-R come in F6_CORES | 3,7 + 1,2 + 1,5 |
| 4 | tabella vuota: dry e run di testo, con lo stesso moltiplicatore | 3,6 |
| 5 | `sc6_verdict --engram` | - |

**Conduzione:**
- un crash senza STOP ne REFUSED si riprova (due volte con `--resume`);
- un picco di perdita nel run della tabella lo rifa una volta con l'altro moltiplicatore (tag `_fb`, che i tempi 1 e 2
  prendono da soli);
- **se il controllo del passo 1 fallisce, la catena si ferma** e la scelta torna all'utente;
- **nessuna sonda D-R in piu:** la tabella vuota fa solo il testo.

## 4. Regole (`sc6_verdict.py --engram-check`, `--engram-pilot`, `--engram`; selftest 35/35)

1. **Appaiamento dello scan fuso:**
   - (a) il BPB delle curve sta entro 0,010 dal run della banca al passo 2.000 ed entro 0,004 al passo 4.000;
   - (b) sulle perdite di allenamento appaiate dei passi 2.000-4.000 (una ogni 50), la media delle differenze e la
     deriva (seconda meta meno prima) stanno entro 0,010;
   - (c) sui checkpoint finali della banca e della tabella, lo scan fuso e la leva danno BPB entro 5e-4 e gradienti con
     coseno ≥ 0,999.
   - (a) e (b) fermano la catena; senza (c) il verdetto e NON DECIDE.
2. **Pilota:** vince il moltiplicatore con la perdita media piu bassa sui passi 900-999.
3. **R1, testo (primaria):** d = BPB(tabella) − BPB(banca).
   - BANCA se d ≥ δ = 0,010 (3 volte lo scarto fra seed, 0,003), TABELLA se d ≤ −δ, altrimenti PARI.
   - **Temperatura:** stimata sulla meta A del val e letta sulla meta B. Se nel verso di d il distacco scende sotto δ/2,
     e PARI.
   - **Top-1:** se va nel verso opposto per piu di 0,005, e PARI.
4. **R2, memoria (decide solo se R1 e PARI):** K2048 e K16384, banca meno tabella, contano con almeno 0,05 e 4 errori
   standard (binomiale, n = 2.048 e 4.096). Se i due vanno in versi opposti, e PARI.
5. **La tabella lavora?** Si confronta con la tabella vuota.
   - E INERTE se guadagna meno di 0,006 BPB (due scarti fra seed) e non alza ne K2048 ne K16384 di almeno 0,05 e 4 SE.
6. **Verdetto su (d), con lo scope "D256, codice, V = 2.048, tabella pura":**
   - NON DECIDE con la tabella inerte o senza la parita (c);
   - altrimenti DIMOSTRATA (banca), CONTRO (tabella) o PARI;
   - se R1 e R2 vanno in versi opposti, decide R1 e il conflitto si riporta.
   - Ogni verdetto riporta i bit per parametro dei due bracci.
7. **Letture, non gate:**
   - top-1, K256, l'esplicita della fase 4;
   - la tabella letta in ternario e con l'uscita a zero: quanto il modello allenato usa la tabella, e quanto perde a 2 bit;
   - il gate della tabella (media e quota sopra 0,5), le ore di allenamento;
   - tempo 2: esplicita aff ed EX (con le etichette di `dr_core`), EX banca meno tabella con l'errore standard.

## 5. Controlli banali e piantati

- **BPB:** la temperatura stimata sulla meta A e letta sulla meta B (R1).
- **K:** i nomi mai visti, che devono stare a ~0.
- **EX:** l'esclusione con parita di `sc_dr3_named`.
- **Il modulo, controlli piantati (selftest).** Su un flusso dove il token dipende dai due precedenti, embedding piu
  modulo piu testa impara la regola (1,000); embedding piu testa, cioe un bigramma, si ferma a 0,205. Con tre token
  precedenti: 1,000 contro 0,155.
- **Nel trainer:** il dry rifiuta se le righe lette della tabella non si muovono; al primo passo si verifica che il gruppo
  della tabella giri a lr x moltiplicatore (anche dopo una ripresa); `lr_mult` e stampato nel CONFIG.
- **Le parti uguali:** al passo 0 lo scan fuso da la stessa perdita della leva; tabella e tabella vuota hanno la stessa
  inizializzazione della MLP (generatore 30000 + seed).

## 6. Predizioni e cosa cambia

- **Guadagno sulla tabella vuota:** tabella 0,005-0,02 BPB. Probabilita che sia inerte: ~1 su 3.
- **R1:** BANCA o PARI; non lo so prevedere meglio. **R2:** BANCA su K2048, debole come previsione.
- **Ogni asimmetria favorisce la tabella:** piu bit per parametro e nessun quantizzatore sulle attivazioni del
  modulo. Un DIMOSTRATA regge; un PARI o un CONTRO non basta per togliere la banca.

| Esito | Azione |
|---|---|
| **DIMOSTRATA** | (d) entra nella linea d'arrivo con lo scope "D256, codice, V = 2.048, tabella pura"; nella fase 6 nessun braccio tabella |
| **PARI o CONTRO** | prima del protocollo della fase 6, la stessa cella a pari byte: tabella da ~25 MB in FP8 (~25 M parametri), ~8 h |
| **NON DECIDE** | (d) si misura nella fase 6 con un braccio tabella, al costo della §4 della linea d'arrivo |

## 7. Cosa toglie al design di Engram

| Elemento | Qui | Perche |
|---|---|---|
| Rami multipli (mHC, M = 4) con un gate per ramo | un gate solo | Il nucleo non ha hyper-connections, ne qui ne alla scala della tesi. Il paper li mette fra le tre parti che pesano di piu: la tabella puo uscire piu debole di Engram vero. Il verdetto dice "tabella stile Engram pura" |
| Muon per la backbone | AdamW per tutto, la ricetta f6 | E la ricetta del braccio banca: cambiarla toglierebbe l'appaiamento |
| Memoria al ~20-25% dei parametri sparsi, il resto MoE (la U del §3.1) | tabella al 100% contro banca al 100% | (d) e "a pari parametri". La miscela banca piu tabella e un'altra domanda e qui non si prova |
| Ordine 4 (V4.1-Flash) | ordini 2 e 3 | Come il paper; la configurazione di V4.1 non l'ho letta nel testo |
| Righe per testa 2,26-7,24 M (27 G e 40 G) | 92 mila | La taglia la fissa il budget di e2k; le collisioni sono misurate (§2) |
| Prelettura dall'host | tabelle sulla GPU | La cella confronta la qualita, non la via dell'host |
| Pari byte | pari parametri, come chiesto | La tabella in FP8 occupa ~3,8 volte la banca. Se perde a pari parametri perderebbe anche a pari byte; se pareggia o vince, la cella a pari byte e l'azione (§6) |
| Gate senza radice (eq. 4 del paper) | con la radice con segno | Come il codice ufficiale e "Let the Gate Decide" eq. 3 |
| Inizializzazione delle tabelle (non scritta) | N(0, 1/32) | Il codice lascia quella di `nn.Embedding`, N(0, 1), troppo grande per D256 |
| Un seed per braccio | un seed | Scarto fra seed 0,003 (F6_CORES): δ = 0,010 lo copre 3 volte |
| lr di base ripilotata per la MLP densa | no: 3e-3 | In F6_CORES 3e-3 ha vinto per tutti e tre i nuclei; la lr e comune ai bracci |
| Il braccio banca con lo scan fuso | no: il run di F6_CORES con la leva | Rifarlo costerebbe ~17 h; la regola 1 appaia le due vie |
| D-R per la tabella vuota | no | Il piano: niente bracci in piu per D-R |

## 8. Revisore (sotto-agente fresco, 2026-12-23)

| # | Obiezione | Risposta |
|---|---|---|
| 1, bloccante | Tabella fp contro banca ternaria: la precisione puo decidere R1 (dense contro dense-fp in F2: 0,0135 > δ). PARI o CONTRO portavano a "rivedere la banca" | Accolta: righe in FP8 (il formato delle tabelle rilasciate), lettura in ternario. PARI o CONTRO portano solo alla cella a pari byte; i bit per parametro stanno in ogni verdetto (§4.6, §6) |
| 2, maggiore | Il controllo a 4.000 passi con tolleranza 0,010 = δ copre il 14% del run | Accolta: 0,004 al passo 4.000, perdite appaiate 2.000-4.000, parita fuso/leva sui due checkpoint finali, che senza di essa danno NON DECIDE (regola 1) |
| 3, maggiore | Il controllo senza memoria differisce dalla tabella per i 0,53 M parametri attivi del modulo, non solo per la tabella | Accolta: il controllo e lo stesso modulo con una riga per testa; lettura con l'uscita a zero |
| 4, maggiore | Esito e azione incoerenti fra le due pagine; "un quinto del costo" e la GPU, non la CPU; lo scope di (d) | Accolta: una tabella esito-azione sola, uguale nella linea d'arrivo; scope "D256, codice, V = 2.048"; tolto l'argomento del costo |
| 5, minore | Il claim e piu largo della prova: tabella al 100% con un gate | Accolta: "tabella stile Engram pura che prende tutta la capacita sparsa" |
| 6, minore | K16384 vota solo TABELLA; i due K in disaccordo; inerte solo su K2048; il meccanismo "la tabella non vede il nome" e sbagliato | Accolta: disaccordo = PARI e riportato; inerte su tutti e due i K; tolto il meccanismo |
| 7, minore | Segno della temperatura; meta A o B; nessuna guardia sul top-1 | Accolta: segno nel verso di d, A stima e B legge, guardia del top-1 a 0,005 |
| 8, minore | `lr_mult` non stampato ne verificato; il ripiego `_fb` nei tempi 1 e 2; controllo piantato solo sui 2-grammi e fuori dal trainer | Accolta: stampa e verifica, controllo dei 3-grammi, dry che rifiuta se la tabella non si muove. Il ripiego `_fb` era gia gestito da `sc_aff_calib2` |
| 9, minore | Pilota a 1.000 passi spinge il moltiplicatore grande; 3e-3 al bordo della griglia | Nessun cambio: 5 e il valore del paper e la lr e comune |
| 10, minore | EX banca meno tabella mescola piu differenze | Resta una lettura |
