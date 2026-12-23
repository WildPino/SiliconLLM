# F6: la scelta del nucleo (ibrido, sola attenzione, tipo Mamba-2), il protocollo

2026-12-17. Fase 6 del [piano](PLAN.md), con le letture D-R per nucleo. Con il si del 2026-12-17, dopo
[DR2_RESULT](DR2_RESULT.md): confronto sul testo, poi D-R per nucleo con un braccio "da definizione" accanto a quello
"da esempi". La leva dello scan sta in [F6_SCAN_LEVER](F6_SCAN_LEVER.md).

Codice:
- `benchmarks/sparse_capacity/sc6_cores.py`: i nuclei, la ricetta f6 e la leva, selftest 14/14;
- `sc4_train.py --core --lr [--pilot]`: piloti e run sul testo con la ricetta f6;
- `sc_aff_calib2.py --arm f6_<nucleo>`: il tempo 1 (la ricetta v2);
- `sc_dr3_def.py` (selftest 15/15 con il BPE) e `sc_dr3_named.py` (selftest PASS): le rubriche e il tempo 2;
- `sc6_verdict.py` (selftest 20/20), `sc6_chain.py`, `sc6_time.py`.

**Stato: REGISTRATO** il 2026-12-17, dopo due giri del revisore (§8): `REGISTERED = True` in `sc6_cores.py` e
`sc_dr3_named.py`, `REGISTERED_F6C = True` in `sc_aff_calib2.py`.

**Perche.** Il test di meccanismo e restato INCOMPLETO ([ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)). La taratura
v2 ha mostrato che l'ibrido della fase 4 esegue aff scritta (0,929 dopo il tempo 2 di DR2). DR2 ha chiuso D-R a D256
per le mappe da esempi. Restano due domande per la fase 6:
- quale nucleo porta il testo meglio, o uguale e piu in fretta;
- se un nucleo, mai una rubrica, sa tenere una procedura con il nome e applicarla.

**Riga sulla tesi.** E una cella di scelta, non avvicina il 100B. Cambia due cose della fase 6:
- le ore: a D512 i tre bracci della bozza costano ~535 h con l'ibrido (con la leva dove conviene), ~319 con attn e
  ~327 con m2h;
- che cosa si misura come D-R.

Un nucleo che tiene e applica procedure per nome renderebbe misurabile alla fase 6 la domanda della banca sulle
procedure.

**Un difetto trovato dal revisore** (obiezione 2, verificato): nelle fasi 2-5 AdamW ha messo il decadimento dei pesi
anche su `A_log`, `D` e sui bias dell'SSM. Il riferimento `mamba_ssm` li esclude: `A_log._no_weight_decay = True`,
`D._no_weight_decay = True`, e i bias con `name.endswith("bias")`. Nel checkpoint di e2k s0 della fase 4:
- `A_log` vale in media 0,06-0,12 per strato, contro 3,60 all'inizio;
- `Dskip` vale 0,02-0,11, contro 1.

Lo spettro delle costanti di tempo e appiattito, con A circa −1 su tutti gli stati. La ricetta f6 usa il raggruppamento
del riferimento per tutti i nuclei. Per questo **l'ibrido si rifa** e il run della fase 4 non si riusa.

**Letteratura** (regola 2, letti nel testo dove non e detto altro):
- **Waleffe et al. 2024** (arXiv 2406.07887).
  - Gli SSM puri "lag behind Transformer models on tasks which require strong copying or in-context learning".
  - Fra gli ibridi la loss e minima con "roughly 8% of the layers" di attenzione, e un ibrido "do[es] not need position
    embeddings".
  - Mamba-2 e "equal or better than Mamba models on average".
  - Il modo di fallire che ne viene: un confronto solo su BPB puo premiare chi copia peggio. Per questo K e
    l'esplicita restano accanto (§3).
- **Dao e Gu 2024** (arXiv 2405.21060).
  - Decadimento "scalar times identity" per testa.
  - Tabella 4: le proiezioni parallele "performs slightly better", "the extra normalization layer also slightly improves
    performance".
  - Il prezzo: "slightly decreasing the expressive power".
  - Lo scan e `ssd_minimal_discrete` di state-spaces/mamba, controllato sulla ricorrenza (4e-16).
  - Raggruppamento senza decadimento da `mamba_simple.py` e `mamba2.py` dello stesso repository.
- **Treutlein et al. 2024**, "Connecting the Dots" (arXiv 2406.14546).
  - Funzioni con nome imparate da coppie (x, f(x)) si applicano senza esempi nel prompt.
  - Pero "models struggled with more complex affine functions" e il risultato e "high variance and sensitive to
    prompts".
- **Berglund et al. 2023**, "Taken out of context" (arXiv 2309.00667).
  - Senza parafrasi l'uso di una descrizione con il solo nome fallisce: "at most 6% accuracy overall". Con 300
    parafrasi arriva al 17% a 175B: "paraphrasing is necessary and sufficient".
  - Con due salti, il 9%.
  - Ne vengono le 16 forme e le dimostrazioni su altri nomi (§4).
- **Balesni et al. 2024**, "The Two-Hop Curse" (arXiv 2411.16353; letti §1-§3, il resto da sommario).
  - Due fatti appresi in documenti separati non si compongono senza catena di pensiero: "no-CoT accuracy remains at
    chance-level", con richiamo perfetto dei singoli.
  - Si compongono "as long as one of the facts is naturally acquired during pretraining".
  - Ne vengono le definizioni in finestre proprie e le letture separate di richiamo, contesto e applicazione.

## 1. I tre nuclei

Tutto il resto e il modello della fase 4: D256 L8, banca e2k con router a chiavi prodotto, embedding, norme e testa.

| Nucleo | Mixer | Parametri dei mixer | Stato per token (valori) | Passo D256 e2k |
|---|---|---|---|---|
| ibrido | Mamba-1 (N 96) x 7 + attenzione a finestra 128 allo strato 5; leva dello scan | 3,57 M | 409.600 | 4,94 s |
| attn | attenzione a finestra 128 con RoPE x 8, larghezza interna 13 D/8 (416) | 3,41 M | 851.968 | 1,81 s |
| m2h | tipo Mamba-2 x 7 (8 teste, P 64, N 96) + la stessa attenzione | 3,40 M | 409.600 | 1,87 s |

- **m2h** ha decadimento scalare per testa, proiezioni parallele di z, x, B, C e dt, conv 4, RMSNorm con gate prima di
  out_proj e SSD a blocchi da 64. Lo stato per strato (8 x 64 x 96) e quello di Mamba-1 (512 x 96).
- **attn** e il braccio che eseguiva da zero nel test di meccanismo, allargato a parametri pari (revisore, obiezione 6).
- **La leva** e identica bit a bit in avanti e uguale entro 1e-6 nei gradienti
  ([F6_SCAN_LEVER](F6_SCAN_LEVER.md)).
- **Tempi:** `results/sparse_capacity/f6_cores_time*.json` (16 x 512 token, PC in uso).

## 2. Il testo

- **Ricetta f6,** uguale per i tre nuclei:
  - quella di e2k s0 della fase 4: 240 M token, AdamW, 200 passi di riscaldamento e coseno al 10%, clip 1, stesso flusso
    (codice, K, P, esplicita) e stessi batch per seed;
  - in piu, il raggruppamento del riferimento: niente decadimento su `A_log`, `D` e i bias.
- **Piloti di lr,** per ogni nucleo a 1,5e-3 e 3e-3: 1.000 passi dello schedule del run. Vince la loss media dei passi
  900-999 piu bassa, e un pilota fermato perde (revisore, obiezione 6; come il pilota di big1 nel test di meccanismo).
- **Tag:** `f6c_<nucleo>_e2k_s0`. I risultati della fase 4 non si toccano: un run con `result.json` gia presente si
  rifiuta.

## 3. La regola del testo (scritta prima)

- **Metrica:** BPB di validazione a fine run, con il top-1 accanto (regola 3).
- **VOID:** un run fermato dalle sue regole (picco della loss, banca morta, non finito). Il nucleo esce dal confronto e
  la catena va avanti.
- **Margine δ = 0,010 BPB,** piu di 3 volte lo scarto fra seed piu grande della fase 2 (0,0031).
- **Vince** il nucleo con il BPB piu basso, se batte ciascuno degli altri di almeno δ. Altrimenti i nuclei entro δ dal
  migliore sono pari.
- **Le pari si allargano** a un nucleo che:
  - ha il top-1 piu alto del migliore di oltre 0,005;
  - oppure, alla temperatura stimata (meta B), sta entro δ/2 dal migliore: il vantaggio era di calibrazione.
- **Fra i pari vincono le ore della fase 6:** i tre bracci della bozza a D512 (e2k s0 e s1, e16k), calcolati dalle
  celle dei tempi. Se due nuclei stanno entro il 15% (obiezione 8), vince lo stato per token piu piccolo, poi il BPB.
- **Letture accanto:** K256/K2048/K16384, l'esplicita della fase 4, l'uso degli esperti.
- **Conflitto attn:** se attn e la scelta o sta fra i pari, il verdetto lo stampa come CONFLITTO e la scelta torna
  all'utente prima della fase 6. Due motivi:
  - cambierebbe la definizione della pista (nucleo SSM piu banca);
  - il testo e letto a 512 token, dove il costo della KV contro lo stato non si vede.
- **Lavoro sul motore:** il verdetto stampa una riga per il nucleo scelto.
  - ibrido: niente sui mixer, il motore della fase 5 lo esegue gia con parita;
  - m2h: il passo di decodifica tipo Mamba-2 (stato per testa 64 x 96, decadimento scalare, conv 4 su xBC, RMSNorm con
    gate) accanto all'attenzione a finestra, con parita dei logit;
  - attn: l'attenzione a finestra con RoPE in tutti gli strati e la sua cache KV, con parita.

## 4. D-R per nucleo: da esempi e da definizione

Per ogni nucleo valido si fanno due tempi:
- **tempo 1:** la ricetta v2 dal checkpoint del testo. 5.500 passi, lr 3e-4, flusso a tre parti; tetto 12 h per
  l'ibrido e 6 h per gli altri;
- **tempo 2:** 5.500 passi, lr 3e-4. Per 8 righe:
  - aff ×2;
  - usi ×1, meta EX e meta DEMO;
  - definizioni ×1;
  - esplicita della fase 4 ×1;
  - replay ×3.

| Rubrica | Funzioni | In allenamento | Esposizioni proiettate | Domande |
|---|---|---|---|---|
| EX | 256 (la positiva di DR2) | esempi sul pool (meta delle cifre per posizione) | 348 usi | 4 cifre mai viste per nome |
| DEMO | 256 | definizione ed esempi sul pool | 305 definizioni, 348 usi | 4 cifre mai viste |
| UNDEMO | 256 | solo la definizione | 305 definizioni | 8 input, tutti nuovi |
| nomi mai visti | 1.024 | niente | 0 | controllo |

- **Una definizione:** `f_kqzvw = lin_3_2_7_0_1_5_9_9`, in 16 forme. Le forme mettono il nome prima o la regola prima,
  usano `def`, `lambda`, `import ... as` o un alias, e tre scrivono i coefficienti.
- **Le definizioni stanno in finestre proprie.** Nessuna finestra di allenamento ha una definizione e un uso.
- **DEMO e UNDEMO** sono una divisione casuale di 512 nomi della rubrica da 1.024 di DR2.

**Letture** (contesti dagli stessi semi per ogni nucleo):
- **applicazione:** il solo nome su input nuovi; il contesto non nomina mai la funzione chiesta;
- **gemella esplicita:** la regola scritta nella chiamata, stessi input. E il soffitto di esecuzione;
- **richiamo:** dopo `f_kqzvw = lin_`, un prefisso che nessun'altra forma ha (obiezione 4), le 8 cifre e i separatori
  esatti. L'etichetta si legge in un contesto di definizioni di altri nomi, come in allenamento; il controllo sono i nomi
  mai visti nello stesso contesto (secondo giro, B2). Il richiamo in un contesto di usi e una lettura (obiezione 11);
- **in contesto** (lettura): la definizione del nome chiesto come ultima riga prima della domanda; controllo, la
  definizione di un altro nome;
- **catena di pensiero dello strumento** (lettura): richiamo esatto e gemella giusta. E una funzione delle due,
  non una misura a se (obiezione 5).

**Controlli:**
- **applicazione:** copia, la migliore di 64 regole alla cieca, i nomi mai visti; per EX e DEMO anche l'esclusione con
  parita di DR2;
- **richiamo:** i nomi mai visti, nello stesso contesto di definizioni.

**Etichette per nucleo**, ciascuna se l'esatta sta sopra il suo controllo di almeno 0,10 e 4 errori standard per
funzione:
- **INDUCE:** EX applicazione;
- **USA LE DEFINIZIONI** (la porta, obiezione 3): DEMO sopra i suoi controlli, e DEMO meno EX sopra 0 della stessa
  soglia (errore standard combinato). Sono gli stessi esempi, piu la definizione;
- **APPLICA PER NOME:** UNDEMO applicazione. Si legge solo se USA LE DEFINIZIONI passa, altrimenti e NON MISURABILE:
  il modello non usa una definizione nemmeno dove e dimostrata;
- **TIENE:** UNDEMO richiamo, nel contesto di definizioni.

Se l'esplicita aff del nucleo a fine tempo 2 e sotto 0,5, il nucleo e NESSUNA ESECUZIONE: le sue etichette si
stampano ma non scelgono la riga della tabella.

**Esposizioni del nome** (secondo giro, M10). In DEMO le ~305 definizioni mettono il nome in piu finestre, e un
controllo della sola frequenza del nome non c'e. In DR2 pero le rubriche con esposizioni molto diverse (25-172 righe per
nome) stavano tutte a 0,001-0,003 sulle cifre nuove: la frequenza del nome da sola non ha mosso l'applicazione.

**Cosa decidono** (la prima riga che vale, per un nucleo qualsiasi):

| Esito | Disegno della prova D-R della fase 6 (e2k contro la banca grande) |
|---|---|
| APPLICA PER NOME | rubriche da definizione, solo nome |
| USA LE DEFINIZIONI | la definizione si applica solo per nomi dimostrati: rubriche DEMO (definizione piu esempi su meta delle cifre, domande sull'altra meta) |
| TIENE | le definizioni si tengono e non si usano: a D256 D-R su procedure con nome e una prova di fatti; la fase 6 ripete le rubriche da definizione (tempo 2) sul suo nucleo D512, accanto alla prova del guadagno |
| niente | nessun nucleo tiene una definizione: la fase 6 toglie le procedure con nome da D-R a ogni taglia e tiene le letture esplicite e di fatti |

- **Una riga in piu:** se un nucleo INDUCE, le rubriche da esempi diventano misurabili con quel nucleo.
- **Quali nuclei contano:** solo quelli letti con esecuzione (esplicita aff >= 0,5); il verdetto li nomina. Se nessun
  nucleo e letto, D-R e NON MISURABILE e non si chiude niente (secondo giro, B1).
- **Conflitto:** se il nucleo scelto sul testo non ha l'etichetta della riga che vale, o non ha una lettura D-R, il
  verdetto lo stampa e la scelta torna all'utente.

## 5. Conduzione e costo

Ordine (`sc6_chain.py`), con PRENOTAZIONI:

| Passo | Ore stimate |
|---|---|
| piloti: 3 nuclei x 2 lr x 1.000 passi | ~5 |
| dry del testo, 30 passi per nucleo | ~1 |
| testo ibrido: 29.296 x 4,94 s, piu curve e letture | ~42 |
| testo attn: 29.296 x 1,81 s, piu curve e letture | ~17 |
| testo m2h: 29.296 x 1,87 s, piu curve e letture | ~17 |
| tempo 1: ibrido ~8,5, attn e m2h ~3,5 ciascuno | ~15,5 |
| tempo 2 con i dry: ibrido ~9, attn e m2h ~4 ciascuno | ~17 |
| **Totale** | **~115-120 h (~5 giorni)** |

- **Tetti:** tempo 1 12 h (ibrido) e 6 h, tempo 2 14 h e 8 h. Un nucleo che fallisce salta le sue letture e la catena
  va avanti.
- **Disco:** ~15 GB di checkpoint in E:.

## 6. Cosa toglie

- **La taglia della bozza (D512).** Il confronto e a D256, che costa un terzo; la taglia si sceglie dopo, con il nucleo
  che vince.
- **Il passo 2 della bozza** (taratura dell'esplicita da zero sul nucleo scelto): lo sostituisce il tempo 1 dal
  checkpoint del testo, come in DR2.
- **Un secondo seed.** δ e tarato sullo scarto fra seed della fase 2, con un altro nucleo e lo stesso flusso.
- **Piloti di lr corti:** 1.000 passi premiano la lr piu alta e non vedono i picchi tardi. Un run sul testo fermato da
  un picco si rifa una volta all'altra lr dei piloti (tag `_fb`, secondo giro M7).
- **Decadimento sulle norme e sull'embedding:** resta, come nelle fasi 2-5 e uguale per i tre nuclei (secondo giro, M8).
  Il raggruppamento del riferimento toglie solo `A_log`, `D` e i bias.
- **Mamba-2 puro e attenzione piena.** m2h tiene l'attenzione dell'ibrido, cosi cambia solo il tipo di SSM; Waleffe et
  al. trovano che gli SSM puri copiano peggio.
- **Contesto 2.048** (obiezione 10). Tutto si allena e si legge a 512 token, e con la finestra di 128 su 8 strati attn
  non vede oltre ~1.000 token. Per la tesi il conto della KV contro lo stato e gia nella nota del contesto lungo.
- **Per le rubriche da definizione:** niente oracolo, banda o "rubrica che decide". Sono letture a una taglia, con
  soglie assolute.
- **Catena di pensiero allenata.** Il passo scritto lo fa lo strumento.
- **D-R a e2k soltanto.** Il guadagno della banca grande si misura alla fase 6, con il disegno che §4 sceglie.

## 7. Predizione e regola 5

- **Testo:** m2h entro δ dall'ibrido, quindi pari, e m2h vince per le ore (~327 contro ~535). attn incerto: se e pari,
  sta entro il 15% di m2h (~319 h) e decide lo stato per token, che e piu piccolo per m2h.
- **D-R:**
  - TIENE incerto. DR2, alla stessa ricetta (3e-4 costante), con 172 esposizioni dava 0,24 esatte sulle coppie viste a 4
    cifre; qui sono 8 cifre e ~19 esposizioni per forma (obiezione 12);
  - USA LE DEFINIZIONI incerto, piu vicino al no: e il caso di Balesni con i fatti in documenti separati;
  - APPLICA PER NOME no;
  - INDUCE no.
- **Quale decisione cambia** (regola 5): ogni riga della tabella di §4 da un disegno diverso alla prova D-R della fase
  6. Gli esiti previsti sono la riga 3 o la riga 4, che portano a due fasi 6 diverse:
  - riga 3: la fase 6 ripete le rubriche da definizione a D512, ~10 h di tempo 2 in piu;
  - riga 4: le procedure con nome escono da D-R a ogni taglia.

## 8. Revisore

**Secondo giro** (sotto-agente fresco, 2026-12-17): 3 bloccanti e 12 minori. Conferma nel codice le 16 risposte del
primo giro; da registrare dopo i tre bloccanti.

| # | Obiezione | Risposta |
|---|---|---|
| B1 | Senza nuclei letti il verdetto D-R stampa una chiusura; una lettura parziale parla per tutti | NON MISURABILE senza nuclei letti; il verdetto nomina i nuclei letti; conflitto anche se il nucleo scelto non e letto |
| B2 | TIENE legge il richiamo in un contesto di usi, mai visto in allenamento, e il contesto giusto non ha controllo | Etichetta sul contesto di definizioni, con il controllo dei nomi mai visti nello stesso contesto |
| B3 | Le righe 3 e 4 portano alla stessa azione: il fallimento previsto non cambia una decisione | Righe con conseguenze diverse per la fase 6 (§4, §7) |
| M1 | Un file non tracciato fa rifiutare i run successivi | Per i nuclei, controllo solo sui sorgenti con firma |
| M2 | Un crash di un pilota o di un dry toglie un nucleo | Un nuovo tentativo senza STOP o REFUSED |
| M3 | `registered` stampa il flag della fase 4; la lr non e nella chiave di ripresa | Corretti |
| M4 | Lo stato per token di attn e quello a larghezza D | 851.968 a 13 D/8 |
| M5, M12 | Ore e tempi mancanti o vecchi | Riempiti dalle celle |
| M6 | L'allargamento per top-1 non ha un limite sul BPB | Entro 2 δ |
| M7 | I piloti non vedono i picchi tardi | Un nuovo run all'altra lr dopo un picco |
| M8 | Le norme decadono ancora | In §6 |
| M9 | Il commento del dry nomina una porta che non c'e | Tolto |
| M10 | Le definizioni aumentano le esposizioni del nome in DEMO | Risposta in §4 con le rubriche di DR2 |
| M11 | NESSUNA ESECUZIONE con TIENE cade su una riga che dice "tenute ma non usate" | I nuclei senza esecuzione non scelgono la riga |

**Primo giro** (sotto-agente fresco, 2026-12-17): 6 obiezioni bloccanti e 10 minori, tutte accolte.

| # | Obiezione | Risposta |
|---|---|---|
| 1, bloccante | L'oracolo e indicizzato per taglia: EX e DEMO (256 entrambe) si sovrascrivono, e il tempo 2 cade alla fine | Oracolo per rubrica; il dry percorre tutte le letture finali, firma del memorizzatore compresa |
| 2, bloccante | Decadimento su `A_log`, `D` e dt bias: nella fase 4 `A_log` e appiattito | Verificato; ricetta f6 con il raggruppamento di `mamba_ssm` per tutti, l'ibrido si rifa |
| 3, bloccante | Niente spinge DEMO a usare la definizione: un "no" su UNDEMO non si legge | Porta USA LE DEFINIZIONI (DEMO meno EX, stesse esposizioni); senza porta APPLICA PER NOME e NON MISURABILE |
| 4, bloccante | `f_X = ` apre 4 forme: il richiamo esatto e ambiguo | Prefisso `f_X = lin_`, che solo la forma 0 ha |
| 5, bloccante | Il salto scritto e funzione di TIENE e dell'esecuzione; la sua riga porta a una prova di fatti | Etichetta tolta, resta lettura; lettura "in contesto"; la riga di TIENE dice che e una prova di fatti e chiude |
| 6, bloccante | attn con il 30% di parametri in meno e lr non tarata | attn a 13 D/8 (3,41 M); piloti di lr per tutti |
| 7 | La temperatura allarga solo senza altri pari; tempo dell'ibrido dalla leva; conflitto non implementato | Corretti; selftest del verdetto 13/13 |
| 8 | Il tempo come spareggio misura l'implementazione | Ore della fase 6 sui tre bracci, e16k compreso; fascia del 15%, poi stato per token |
| 9 | La porta di replay e debole | Tolta: l'ibrido si rifa |
| 10 | Contesto 2.048 non letto | In §6 |
| 11 | I contesti del richiamo non sono quelli dell'allenamento | Secondo contesto di definizioni |
| 12 | La predizione di TIENE poggia su K a 3e-3 | Riscritta sul numero di DR2 a 3e-4 |
| 13 | Divisione DEMO/UNDEMO alfabetica | Casuale da seed |
| 14 | Un nucleo che fallisce ferma la catena | Fallimenti per nucleo non fatali |
| 15 | Sorgenti non tracciati (`phase55_ssm.py`, `sc_attn_mech.py`) | Aggiunti a firme e controllo dei file sporchi |
| 16 | Omissioni della regola 1 | In §6 |
