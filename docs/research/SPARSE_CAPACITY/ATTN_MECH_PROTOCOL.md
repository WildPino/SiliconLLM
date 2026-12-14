# Test di meccanismo: quante attenzioni servono al nucleo per eseguire l'esplicita

2026-12-11. **Stato:** run VOID (rope non esegue, [ATTN_MECH_RESULT](ATTN_MECH_RESULT.md)); **emendamento 1 REGISTRATO**
(§9, 2026-12-12, con il via); emendamento 1 **INCOMPLETO** (2026-12-14, [ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)):
non separa una o due attenzioni, e non cambia il nucleo. Fase 6, prima del
protocollo; domanda D-R (il nucleo sa eseguire una procedura scritta con funzioni uniche per nome?). Codice:
`benchmarks/sparse_capacity/sc_attn_mech.py`, verdetto `sc_attn_mech_verdict.py`.

**Test di meccanismo** (regola 4): non misura D-R. Decide l'architettura del nucleo della fase 6 (quante attenzioni e
dove) prima di sceglierne la taglia.

## 1. Da dove viene

- **La diagnosi di [AFF_CALIB_RESULT](AFF_CALIB_RESULT.md):** il nucleo della fase 4 fa sempre giusta l'ultima cifra
  della risposta (1,00, anche con la permutazione) e le altre a ~0,21. Recupera solo l'ultima coppia (a, b) della
  chiamata.
- **Ipotesi:** e il profilo del richiamo associativo in contesto, debole senza attenzione. Il nucleo ha una sola
  attenzione (SWA, finestra 128, strato 5 di 8, senza codifica di posizione).
- **Tokenizzazione verificata:** nel nome `lin_a_b_...` ogni cifra e ogni `_` sono un token, come nelle risposte.
- **Letteratura letta prima del push** (2026-12-11):
  - **Zoology** (Arora et al. 2023, arXiv 2312.04927):
    - con due strati, le convoluzioni con gate risolvono MQAR solo con dimensione ≥ lunghezza della sequenza;
      l'attenzione la risolve a dimensione 64 (Sec. 4.3, Claim 1, Fig. 2);
    - l'82% del divario sul Pile viene dal richiamo (abstract);
    - ibridi con 3 attenzioni superano il Transformer a 360 M (Sec. 5).
  - **Induction heads** (Olsson et al. 2022, arXiv 2209.11895; Elhage et al. 2021):
    - due teste in strati diversi, la prima copia il token precedente;
    - "non compaiono nei modelli a 1 strato";
    - si formano in un salto brusco dell'addestramento.
  - **H3** (Fu et al. 2022, arXiv 2212.14052):
    - shift SSM + SSM diagonale + prodotto risolvono induzione e richiamo a 2 strati (Tab. 2: 100,0 e 99,8);
    - l'ibrido tiene 2 attenzioni, "nel secondo strato e a meta (2 + N/2)" (Sec. 3.3).
  - **RoPE** (Su et al. 2021, arXiv 2104.09864): rotazioni a coppie di q e k di angolo mθ_i, θ_i =
    10000^(−2(i−1)/d), con il prodotto che dipende solo da m − n (eq. 14-16).
  - **WSD** (Hu et al. 2024, arXiv 2404.06395):
    - warm-up, learning rate costante, poi decadimento (Sec. 4.2);
    - "un decadimento del 10% dei token basta, il 2,5% non basta" (Sec. 4.3);
    - dal checkpoint prima del decadimento si puo continuare ad alto learning rate (Sec. 4.3).
- **Differenze dal nostro caso:**
  1. **Gli SSM del nucleo hanno una convoluzione causale di larghezza 4**, cioe lo shift di H3: possono dare
     all'unica attenzione il token precedente. Questo va contro l'ipotesi: per H3 una sola attenzione puo bastare.
  2. **La chiave e la posizione ordinale, non il contenuto:** la cifra i vuole la coppia i del nome. L'attenzione
     senza codifica di posizione non vede posizioni oltre la prima finestra, quindi l'ordinale deve arrivarle dagli
     SSM.
  - Il limite di Zoology qui non stringe: chiamata di 40-51 token, D 256.

## 2. Bracci

Da zero, seed 0, gli stessi batch in tutti i bracci. Al posto della banca c'e una MLP densa ternaria di hidden 4D
(l'hidden attivo della banca): la domanda e sul mescolatore. Il resto e il nucleo della fase 4 (SSM Mamba-1 N 96,
dt_rank 16, x_proj rango 26, SWA finestra 128, quantizzazione della fase 2).

| Braccio | Nucleo | Attenzioni (strato, da 0) | Parametri | Ruolo |
|---|---|---|---|---|
| rope | D256 L8 | tutti, con RoPE | 9,4 M | **controllo positivo e porta:** se fallisce, il run e VOID |
| attn | D256 L8 | tutti, senza codifica di posizione | 9,4 M | lettura: basta l'attenzione da sola? |
| a2 | D256 L8 | 1 e 5 | 10,7 M | la posizione di H3 |
| a1 | D256 L8 | 5 | 10,9 M | il nucleo della fase 4 |
| a4 | D256 L8 | 1, 3, 5, 7 | 10,3 M | piu di 2 attenzioni, nello stesso run |
| big1 | D512 L12 | 7 | 59,9 M | **solo se nessun ibrido D256 esegue:** piu grande con una sola attenzione |

## 3. Dati e training

| Voce | Valore |
|---|---|
| Flusso | solo righe esplicite, aff e affperm al 50%. **Nessuna regola di test compare in training, con nessun ingresso** (selftest: 0 su 20.000 righe; il flusso della taratura ne mostra 11) |
| Sequenze | 512 token, come la fase 4: oltre la posizione 128 l'attenzione vede una finestra piena e la maschera causale non le da piu la posizione |
| Passo | 16 sequenze, 8.192 token. Micro-batch 16; big1 4, con accumulo |
| Passi, token | 3.000 passi, 24,6 M token per braccio (~12,3 M per famiglia) |
| Learning rate | WSD: warm-up di 200 passi a 3e-3, costante fino al passo 2.700, lineare fino a 0,1x negli ultimi 300 (10%). AdamW (0,9; 0,95), wd 0,1, clip 1 |
| big1 | prima un pilota di 300 passi a 3e-3 e a 1,5e-3: vince la loss media piu bassa negli ultimi 50 passi |
| Tempi misurati (PC in uso) | per passo: rope 0,29 s, attn 0,27, a2 2,43, a1 2,80, a4 1,71, big1 13,4 |
| Ore attese | D256 ~7,2 h con le letture. Se serve big1, +14 h (pilota 2,2 h e run 12,2 h) |
| Tetto | per braccio, ~1,5 volte l'atteso: rope 0,6 h, attn 0,6, a2 3,5, a1 4, a4 2,5, big1 18. Al tetto il braccio si ferma e legge dove e |
| Ordine | rope, attn, a2, a1, a4, poi big1 se la regola lo chiede. Se rope non esegue, la catena si ferma |

## 4. La regola (scritta prima)

- **Letture:**
  - esatte (tutti i token della risposta giusti, greedy) su 2.048 coppie di test per famiglia, a fine braccio;
  - la chiamata e in fondo a una riga di 512 token, preceduta da righe di tutte e due le famiglie;
  - curve ogni 250 passi e al passo 2.700, su 256 coppie;
  - accanto, le esatte per cifra (4 posizioni) e il controllo con il nome di un'altra regola.
- **Un braccio esegue una famiglia** se fa esatte ≥ 0,5.
- **"Non ancora":** sotto 0,5, ma negli ultimi 700 passi della fase stabile (curva al 2.700 contro curva al 2.000)
  sale l'esatta, oppure la media delle cifre 1-3. Le cifre leggono un progresso che l'esatta, che e un prodotto,
  ancora non mostra.
  - Margine: max(0,03; 3 errori standard), con 256 letture per l'esatta e 768 per le cifre.
  - Un braccio "non ancora" sospende la riga in cui decide. Si propone un prolungamento dal checkpoint del passo
    2.700, a learning rate costante, con il suo costo.
- **Decisione** (su aff; affperm si legge e si riporta):

  | Esito | Nucleo della fase 6 |
  |---|---|
  | rope non esegue | **VOID:** ricetta o budget non imparano il compito; si corregge la ricetta, non si torna al nucleo di oggi |
  | a2 esegue | **2 attenzioni**, posizione H3, anche se a1 esegue: un'attenzione su finestra 128 costa nel motore 128 · D di cache per strato, e la letteratura sugli ibridi ne usa 2-3. Se a1 esegue, il risultato lo dice: "una basterebbe a questa scala" |
  | a1 esegue, a2 no | 1 attenzione |
  | a4 esegue, a1 e a2 no | 4 attenzioni (1, 3, 5, 7) |
  | nessun ibrido D256, big1 esegue | 1 attenzione, ma serve la taglia (D512) |
  | nessuno, rope si | NONE: un risultato con una sola raccomandazione (regola 7) |

- **Cosa non si deduce da a1:** se a1 esegue da zero, la caduta della taratura non si attribuisce alla ripresa.
  Cambiano anche learning rate, dati e MLP.

## 5. Cosa toglie al design

| Elemento | Qui | Perche |
|---|---|---|
| Banca di esperti | no, MLP densa con lo stesso hidden attivo | La domanda e sul mescolatore |
| Testo naturale e resto del flusso | no | Il caso piu facile. Se passa qui, la taratura della fase 6 lo ripete nel flusso vero |
| Secondo seed | no | Test di meccanismo. Un salto di fase puo dipendere dal seed: lo copre in parte "non ancora" |
| big1 alla stessa profondita | no, L12 | E il candidato della bozza. Se big1 decide, la cella non separa larghezza e profondita, e il risultato lo dice |
| big1 sempre | no, solo se nessun ibrido D256 esegue | Se a2 esegue, la fase 6 prende 2 attenzioni comunque. big1 costerebbe 14 h per separare "piu attenzione" da "piu grande" senza cambiare la decisione |
| Codifica di posizione nel nucleo | no (solo nel controllo) | Il nucleo non l'ha. Il controllo la usa per essere un positivo noto |

## 6. Cosa dice per la tesi

- Nessun esito misura D-R ne avvicina la scala della tesi: decide come e fatto il nucleo che la misurera.
- Il costo di un'attenzione in piu si legge nel motore, non nel trainer: una finestra di 128 token vuol dire 128 · D
  valori di K e V per strato in decodifica, contro lo stato fisso degli SSM.

## 7. Predizione

- **rope esegue aff.** La lookup a offset fisso e il caso facile della codifica di posizione.
- **Fra gli ibridi, a4 e il piu probabile, poi a2, poi a1.** Lo shift degli SSM (H3) puo bastare all'unica attenzione,
  ma la taratura e caduta.
- **attn senza codifica di posizione puo fallire a 512:** oltre la finestra non ha l'ordinale.
- Nessuna di queste e contro lo scopo (regola 5): ogni esito sceglie un nucleo.

## 8. Revisore (2026-12-11) e risposte

| # | Obiezione | Risposta |
|---|---|---|
| 1 | **Bloccante.** A 128 token la finestra copre tutta la sequenza: un'attenzione senza codifica di posizione ricava la posizione assoluta dalla maschera causale, che a 512 non c'e | Accolta: sequenze da 512 e chiamata in fondo |
| 2 | **Bloccante.** attn senza codifica di posizione non e un positivo noto, e la ricaduta "nucleo di oggi" va nel verso sbagliato | Accolta: controllo rope; se fallisce, VOID e si corregge la ricetta |
| 3 | a1 contro a2 non cambia la decisione; "a1 esegue" non dimostra la colpa della ripresa; a1 "non ancora" sospendeva anche con a2 che esegue | a1 resta (domanda dell'utente) come lettura; a2 decide 2 attenzioni comunque; inferenza tolta; aggiunto a4; verdetto corretto |
| 4 | big1 prende il 60% del budget, conta in una riga sola, learning rate non tarato | big1 solo se nessun ibrido D256 esegue, con pilota del learning rate |
| 5 | "Non ancora" ritarda (l'esatta e un prodotto); curve rade; il coseno spegne un salto tardivo | Cifre 1-3 nella regola, curve ogni 250 passi, WSD con checkpoint prima del decadimento |
| 6 | Il 10% delle regole di test di aff compare in training con un altro ingresso | Accolta: regole di test escluse dal flusso (selftest con controllo piantato) |
| 7 | Una sola posizione della chiamata in valutazione | Con 512 la chiamata sta oltre la finestra, nel regime della fase 6; altre posizioni non servono alla decisione |
| 8 | Errore standard con letture correlate; contesto di una sola famiglia; il log non si taglia alla ripresa | Contesto misto; il log si taglia al checkpoint; l'errore standard indipendente e conservativo (margine piu largo) |
| 9 | Il costo dell'attenzione va argomentato dal motore, non dal trainer | Accolta: §6 |

## 9. Emendamento 1 (2026-12-12, dopo il run VOID; registrato con il via)

- **Perche:** nel run VOID le cifre della risposta stanno a ln 10 per 3.000 passi. Con a e b uniformi, y = a·x + b e
  uniforme dato ogni sottoinsieme di (a, x, b) che non contiene insieme x e b. Il pezzo piu piccolo che informa e
  l'interazione (x, b), e il pilota della sola somma non la impara. E la struttura delle parita (Barak et al. 2022;
  Abbe et al. 2023). Diagnosi e piloti in [ATTN_MECH_RESULT](ATTN_MECH_RESULT.md).
- **Cosa cambia:**
  - **flusso a tre parti:** ogni riga e, a caso con 1/3 ciascuna, una regola nuova con b = 0, con a = 1, oppure piena.
    Con b = 0, y = a·x dipende gia da x da solo: e il termine basso da cui parte il gradiente;
  - **solo aff, in training e nelle letture**, come nel pilota. Con affperm al 50% le righe piene di aff sarebbero 1/6,
    meta di quelle che il pilota ha validato. La decisione era gia su aff;
  - le regole di test restano escluse in tutte e tre le parti (selftest 21/21, con i terzi entro 4 deviazioni
    standard e le parti che tengono le a o le b della regola estratta);
  - `result.json` registra le righe per parte; le letture aggiungono il controllo del nome sbagliato per cifra.
- **Cosa non cambia:** il test (2.048 regole piene di aff mai viste), la soglia, i bracci, l'ordine, i passi, i tetti,
  la regola. I risultati vanno in `results/sparse_capacity/attn_mech_em1/`.
- **Token:** 24,6 M per braccio, tutti di aff; ~8,2 M di righe piene.
- **Pilota (rope, non una misura):** aff piena 0,35 al passo 1.000, 0,93 al 1.250, 0,969 a fine su 512 coppie di
  test. Agli ibridi restano ~2,2 volte quei passi prima del 2.700.
- **Regola su D-R a D256** (aggiunta con il via; lo script la stampa sotto il verdetto). La struttura di parita vale
  anche per σ∘π e per la taratura AFF: le due cadute a D256 potevano venire dal flusso e non dal nucleo.
  - **a1 esegue aff:** la chiusura di D-R a D256 diventa "chiusa per il flusso, non per il nucleo". Prima della fase 6
    si propone una prova D-R economica dai checkpoint e2k ed e32k della fase 4, con le parti facili nel flusso e le
    sue ore.
  - **a1 non esegue:** la chiusura resta. Se a2 esegue, la fase 6 prende 2 attenzioni (§4).
  - **a1 "non ancora":** D-R a D256 resta indecisa, con il prolungamento di §4.
- **Cosa si deduce se a1 esegue:** la caduta della taratura non veniva dal numero di attenzioni ma da cosa il flusso
  rendeva imparabile. Un'attenzione in piu non risolverebbe da sola D-R.
- **Cosa toglie al design:** il flusso vero non ha accanto a ogni regola le sue parti facili. Le operazioni a parametro
  unico della fase 4 danno termini bassi (y_i = x_i + c), ma non per cifra. Predizione: senza parti per cifra nel
  flusso, la taratura della fase 6 rischia di cadere per la stessa causa, qualunque sia l'architettura. Il protocollo
  della fase 6 dovra mettere nel flusso le parti per cifra, oppure dire quale decisione cambia (regola 5).

### Revisore dell'emendamento (2026-12-12)

| # | Obiezione | Risposta |
|---|---|---|
| 1 | **Bloccante.** Il pilota era solo aff; con affperm al 50% le righe piene di aff sono la meta, e un ibrido lento legge "no" e fa scattare big1 | Accolta: solo aff in training e nelle letture |
| 2 | La frase "indipendente da ogni sottoinsieme" e falsa: (x, b) da la parita di y | Accolta: corretta qui, nel risultato e nel codice |
| 3 | Se a1 esegue, cosa si deduce; il flusso vero da termini bassi? | Accolta: due righe sopra, con la predizione per la fase 6 |
| 4 | La porta resta un positivo noto; non serve che il successo sia proprio di RoPE | Nessuna modifica |
| 5 | Nessuna perdita: ogni cifra dipende solo dalla sua (a, b, x), "regola mai vista" e una combinazione mai vista come prima | Aggiunto il controllo del nome sbagliato per cifra |
| 6 | affperm mai provata nel pilota | Tolta dal run (obiezione 1) |
| 7 | Controllo dei terzi debole, nessun conteggio per parte | Accolta: 4 deviazioni standard, tutte e due le famiglie, parti verificate; conteggi in `result.json` |
| 8 | §3 non dice i token di righe piene | Accolta: riga "Token" sopra |
