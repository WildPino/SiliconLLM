# Fase 6: la linea d'arrivo

2026-12-23. Fase 6 del [piano](PLAN.md): il modello da mostrare. Questa pagina fissa cosa si vuole poter dire alla fine
e come si misura. Il protocollo della fase 6 viene dopo e si dimensiona su questa pagina.

**Approvata il 2026-12-23,** con un budget di 4 settimane e quattro aggiunte:
1. **Lettura a pari ore.** Il braccio senza banca salva il checkpoint a pari token, per (c), poi continua fino alle ore
   della banca piccola. La suite gira su tutti e due i checkpoint. E una lettura, senza soglia. Il costo e nel §4.
2. **Profilo del passo della banca, prima del protocollo.** A D384 con e2k ed e16k, a PC fermo, il passo si divide in
   routing, calcolo sparso avanti e indietro, host e AdamW sulla CPU. Se una leva puo ridurre molto il passo, si scrive
   e si misura prima del protocollo, come lo scan fuso.
3. **La taglia la sceglie il protocollo,** dopo il controllo su Pythia: quali compiti stanno sopra il caso a quei token.
4. **Prima di un post** che dica che nessuno ha confrontato Engram con una memoria a chiavi prodotto, si cercano i lavori
   del 2026 usciti dopo Engram e l'esito va in [LITERATURE](LITERATURE.md).

## 1. Il claim: quattro predizioni da misurare

Un modello con un nucleo piccolo e una banca di micro-esperti in RAM, allenato su questo PC:

| | Predizione | Misura | Regola (da registrare nel protocollo) |
|---|---|---|---|
| **a** | La velocita sulla CPU non cambia con la taglia della banca | Motore C, 1 e 6 thread, due taglie di banca sullo stesso nucleo; in piu la quota della banca nel tempo di un token, che la fase 5 non ha misurato | tok/s banca grande / piccola ≥ 0,9, con la banca grande almeno 8 volte la piccola. Controllo banale: la piccola contro se stessa (G-T della fase 5) |
| **b** | La conoscenza sale con la banca | TriviaQA e NQ-open a libro chiuso (corrispondenza esatta) e le rubriche K, banca piccola contro grande, stessi nucleo e token | grande − piccola ≥ 4 errori standard. Un compito conta solo se la banca piccola sta sopra il pavimento (risposta piu comune) di 4 SE |
| **c** | Il ragionamento non scende sotto un modello senza banca con gli stessi parametri attivi e token | La suite: HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, LAMBADA, SciQ, OBQA. Lettura accanto: lo stesso braccio senza banca a pari ore | Non inferiorita: media(banca) − media(senza banca) ≥ −margine, con il margine tarato sulla dispersione fra due seed. Un compito conta solo se il modello senza banca sta sopra il caso di 4 SE: un compito al caso passerebbe da solo |
| **d** | La banca fa meglio di una tabella stile Engram a pari parametri | [F6_ENGRAM](F6_ENGRAM_PROTOCOL.md) a D256, codice, V = 2.048 | Le regole di F6_ENGRAM, con la sua tabella esito-azione (§6): DIMOSTRATA, (d) con quello scope e nessun braccio tabella nella fase 6; PARI o CONTRO, prima la cella a pari byte; NON DECIDE, un braccio tabella nella fase 6 |

- **MMLU e GSM8K** sono letture: a queste taglie stanno al caso.
- **Accanto a ogni compito:** il BPB e il top-1 sul nostro testo tenuto da parte, il livello del caso e un controllo
  banale. Per la scelta multipla, la risposta con la verosimiglianza piu alta senza la domanda; per le domande, la
  risposta piu comune.
- **Cosa non dice:**
  - la suite mescola conoscenza e ragionamento, e a questa scala non li separa: (c) dice "non peggio", non
    "ragiona meglio";
  - niente chat ne instruction tuning (piano §2).

## 2. Con che cosa si misura

- **lm-evaluation-harness** (EleutherAI), con un involucro del nostro modello: una sottoclasse di `lm_eval.api.model.LM`
  con `loglikelihood`, `loglikelihood_rolling` e `generate_until`. I compiti hanno i loro nomi nella libreria
  (`hellaswag`, `arc_easy`, `arc_challenge`, `piqa`, `winogrande`, `lambada_openai`, `sciq`, `openbookqa`, `triviaqa`,
  `nq_open`, `mmlu`, `gsm8k`). L'involucro si scrive e si prova sui checkpoint della fase 4 prima del protocollo.
- **Contro chi:**
  - **Pythia** (Biderman et al. 2023; 70M, 160M, 410M) al checkpoint piu vicino ai nostri token. I checkpoint sono ai
    passi 1, 2, 4 … 512 e poi ogni 1.000, con 2.097.152 token al passo, quindi 0,54 G al passo 256, 1,07 G al 512,
    2,1 G al 1.000.
    - Sola valutazione, su Kaggle o sulla CPU, senza la 3060.
    - Il BPB si confronta (e in byte); il top-1 no, perche il tokenizer e diverso.
    - Pythia ha visto il Pile, che contiene anche codice.
    - **Prima del protocollo:** la suite su Pythia al checkpoint giusto dice quali compiti stanno sopra il caso con
      quei token. Se nessun compito di (b) o di (c) ci sta, la predizione non si puo misurare a quella taglia e va
      detto prima.
  - **Per (c), il nostro controllo senza banca,** stessi parametri attivi e token; poi, come lettura, lo stesso braccio
    a pari ore della banca piccola (aggiunta 1). Il costo e in tabella (§4).
  - **Per (d), la tabella stile Engram** (F6_ENGRAM).
  - **Per la velocita,** il modello pubblico con la stessa qualita sulla suite (scelto dopo la valutazione), con
    llama.cpp su questo 3600X allo stesso contesto, a 1 e 6 thread.

## 3. Dati

- **La regola del piano (§3):** testo pubblico scritto da persone, con licenza; niente testo generato da LLM.
- **Candidato:** The Common Pile v0.1 (Kandpal et al. 2025, arXiv 2506.05209): 8 TB di testo di pubblico dominio o con
  licenza aperta, da 30 fonti, con una miscela filtrata (quella di Comma v0.1).
  - Da leggere nel testo prima del protocollo: le licenze ammesse, come tratta il testo generato da LLM, quanto
    italiano c'e. Nelle pagine lette finora non c'e nessuna delle tre cose.
- **Inglese.** L'italiano e un bonus se costa poco (Wikipedia IT, CC BY-SA). Il costo vero e il tokenizer: si allena
  qui, e il vocabolario di oggi (2.048) e fatto per il codice.
  - Il protocollo fissa il vocabolario: piu grande costa testa e tempo sulla CPU, piu piccolo costa BPB per token.

## 4. Taglia: cosa entra in 4 settimane

Ibrido con lo scan fuso, passo di 16 x 512 token, banca sull'host da D384 in su
(`results/sparse_capacity/f6_cores_time_kernel.json`, `f6_cores_time_sizes.json`, `f6_cores_time_dense.json`).
Quattro settimane di PC acceso giorno e notte; il protocollo rimisura tutto a PC fermo e dopo il profilo (aggiunta 2).

**I bracci:**
- banca piccola s0 e s1;
- banca grande;
- senza banca: a pari token per (c), poi fino alle ore della banca piccola (aggiunta 1), quindi costa quanto un braccio
  della banca piccola.

Un insieme costa 3 passi della banca piccola piu uno della grande.

| Nucleo | Banca piccola (parametri totali), passo | Banca grande, passo | Senza banca, passo | Token per braccio in 4 settimane | Senza banca a pari ore |
|---|---|---|---|---|---|
| D256 L8 | e2k (106 M), 1,86 s | non misurata con lo scan fuso | 0,38 s | 3,55 G (senza banca grande) | 17,3 G |
| D384 L10 | e2k (200 M), 4,82 s | e16k (1,52 G), 11,04 s | 0,76 s | 0,78 G | 4,96 G |
| D512 L12 | e2k (325 M), 9,28 s | e16k (2,44 G), 22,15 s | 1,32 s | 0,40 G | 2,78 G |
| D768 L16 | e1k (366 M), 23,98 s | e8k (2,48 G), 45,15 s | 2,95 s | 0,17 G | 1,38 G |

- **Contro Pythia:**
  - 0,78 G sta fra i checkpoint dei passi 256 (0,54 G) e 512 (1,07 G); 0,40 G fra 128 (0,27 G) e 256;
  - a pari ore, 4,96 G sta fra i passi 2.000 (4,19 G) e 3.000 (6,29 G).
  - Il controllo su Pythia si fa a quei checkpoint (aggiunta 3).
- **Il costo e la banca.** A D512 il passo con la banca piccola vale 7 volte quello senza banca: calcolo sparso piu
  banca sull'host. Gia in [F4](F4_BEYOND_VRAM_RESULT.md) §2 il calcolo sparso pagava buona parte della distanza da m1.
  Il profilo dell'aggiunta 2 dice dove va il tempo.
- **D768 con la banca grande ora entra a micro-batch 16:** con lo scan a ciclo non entrava nemmeno a 1
  ([F6_BOZZA](F6_BOZZA.md) §2). La RAM privata dell'host arriva pero a 62 GB, al limite: D768 e8k va rimisurata a PC
  fermo prima di sceglierla. D384 e16k sta a 39 GB.
- **Il braccio tabella per (d)** serve solo se F6_ENGRAM non decide. Ha il passo vicino a quello senza banca: a pari
  token toglie circa il 3% dei token per braccio.
