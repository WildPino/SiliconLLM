# F4: oltre la VRAM, il risultato

2026-12-07. Fase 4 del [piano](PLAN.md), domanda **D-M** e gate di fase su log E. Protocollo:
[`F4_BEYOND_VRAM_PROTOCOL.md`](F4_BEYOND_VRAM_PROTOCOL.md) (registrato `e0d50f3`, letture aggiunte prima dei run
`4325d82`). Verdetto di `sc4_verdict.py`, in `results/sparse_capacity/f4_verdict.txt`. Catena `sc4_chain.py` dal 28-11
14:17 al 07-12 16:20, tutti i run al commit `4325d82`, nessuna regola di arresto scattata.
- e2k e stato ripreso due volte dal checkpoint del passo 11.282, dopo un riavvio e uno spegnimento della macchina.
- La ripresa e uguale bit a bit (§3 del protocollo). Nel log di e2k i passi 11.282-11.600 compaiono due volte.

**Esito: D-M PASS (G0 e G1); gate di fase G2 PASS, sulla soglia.** Una banca di 1,61 G parametri, con 25,8 GB di stato
sull'host, si allena su questo PC con la matematica del solo-GPU, al 71% del ritmo dello stesso codice sulla GPU. Il
BPB scende ancora da 8 k a 32 k esperti, di 0,0052 contro una soglia di 0,005.

**Riga sulla tesi.** E il risultato minimo del piano (§2): un metodo misurato che allena oltre la VRAM su un PC
consumer. Il costo dell'host cresce linearmente con la banca. Sul ragionamento (D-R) non porta nessun segnale (§3).

## 1. Gate

| Gate | Misura | Soglia | Esito |
|---|---|---|---|
| G0, equivalenza lunga (e2k-h − e2k, BPB delle curve) | passo 2.000 +0,0053; passo 4.000 −0,0008 | ≤ 0,010 | PASS |
| G1, ritmo (e32k / il piu veloce fra e2k ed e8k) | 926 / 1.306 token/s = 0,709 | ≥ 0,5 | PASS |
| G2, monotonia del BPB val | e2k 0,9230 > e8k 0,9139 > e32k 0,9087 | monotono | si |
| G2, ultimo passo e8k → e32k | +0,0052 | ≥ 0,005 | si |
| G2, controllo banale: meta B del val alla temperatura della meta A | +0,0062 (temperatura scelta 1,0) | ≥ 0,005 | si |

- **Top-1 sul val:** 0,6442, 0,6472, 0,6494. Sale con E come il BPB.
- **Cosa regge un seed solo.** Il guadagno e8k → e32k vale 1,9 σ della differenza (σ ≈ 0,0027). Con guadagno vero
  zero, G2 passa circa 3 volte su 100; con guadagno vero 0,005, una volta su due (protocollo §4).
- **Il distacco e8k − e32k nelle curve:** +0,0032 al passo 14.000 e +0,0039 alla fine, cioe +0,0007 contro le 0,002
  della regola. Non cresce piu: con questi token il guadagno da 8 k a 32 k esperti e quello misurato. Fra e2k ed e8k
  il distacco cresce ancora (+0,0035 → +0,0088).
- **Predizioni:**
  - G1 (0,6-0,8; contro m1 0,35-0,45) e G2 (0,003-0,012) erano giuste;
  - G0 era "entro 0,005" ed e uscito a 0,0053 al passo 2.000.

## 2. Letture (non gate)

- **Il ritmo:**
  - contro m1 della fase 2 e 0,374. Gia e2k, tutto sulla GPU, fa 0,528: buona parte della distanza da m1 la paga il
    calcolo sparso;
  - il costo dell'host esposto e di 0,81 s su un passo di 8,85 s;
  - **ritmo proiettato** con il calcolo sparso al costo del banco denso di m1: 3,31 + 0,61 (routing) + 0,81 (host) =
    4,73 s a passo, cioe **0,70 di m1**. Il limite, con tutto l'aggiornamento dell'host esposto (2,39 s), e 0,52;
  - nel run, mediana delle finestre: e32k 921, e2k 1.310 token/s, cioe 0,70. La cella di ritmo regge per tutto il run.
- **Ore di run:** e2k 55,8, e8k 65,5, e32k 75,4, e2k-h ~6,5. In tutto circa 205 h contro le ~220 stimate.
- **RAM dell'host di e32k:** durante il run il trainer occupava molto piu dei 25,8 GB di stato stimati. La causa si
  cerca all'inizio della fase 5; i numeri si riportano quando sono spiegati. Il run e finito senza errori.
- **Uso degli esperti** (eff_min finale): 0,940, 0,847, 0,694. In e32k e rimasto fra 0,69 e 0,74 per tutto il run,
  sopra il pavimento di 0,5. Il carico massimo sulla media: 2,5, 4,1, 8,3.
- **K, la rubrica** (memorizzazione; rubriche da 256, 2.048 e 16.384 voci):

  | Braccio | K256 | K2048 | K16384 | K primaria |
  |---|---|---|---|---|
  | e2k | 1,000 | 0,921 | 0,006 | 0,642 |
  | e8k | 1,000 | 0,953 | 0,054 | 0,669 |
  | e32k | 1,000 | 0,964 | 0,160 | 0,708 |

  K16384 si legge su 4.096 voci, con un errore standard di circa 0,006: la banca grande memorizza molto di piu. Il
  BPB misura un guadagno piccolo, K uno grande.
- **Esposizioni per voce** (ricontate il 2026-12-23 da `results/sparse_capacity/f4_e32k_s0/result.json`, `counts.k` =
  18.889 finestre K da 513 token, ~18,8 token per voce, rubrica scelta a caso fra tre): K16384 ~10,5, K2048 ~84, K256
  ~670. DR2 e DR_PROC_BIG riportano 14 e 111, circa un terzo di piu.
- **P62** (BPB, top-1): e2k 0,9696 e 0,6105; e8k 0,9623 e 0,6134; e32k 0,9614 e 0,6144.

## 3. D-R

- **Il ripiego registrato:** la rubrica esplicita in e32k vale 0,924, contro 0,043 del controllo piu forte, con un
  margine di 0,881 (195 errori standard). Passa: **D-R e misurabile a nucleo D256** e la fase dedicata con un nucleo
  piu grande non si apre.
  - L'esplicita passa anche in e2k (0,876) e in e8k (0,850), contro +0,020 in m1 nella seconda taratura. A misurarla
    e il nuovo regime (router a chiavi prodotto, 4 volte i token della fase 2), non la banca grande.
- **La regola su P con nome:** NESSUN SEGNALE.

  | Rubrica | e2k | e8k | e32k | Controllo piu forte | e32k − e2k |
  |---|---|---|---|---|---|
  | P64 (n 256) | 1,000 | 1,000 | 1,000 | 0,090 | 0,000 |
  | P512 (n 2.048) | 0,998 | 0,999 | 0,977 | 0,047 | −0,021 (−6,2 errori standard) |

  - **P64 e saturata** in tutti i bracci: con queste rubriche la regola non poteva mostrare un guadagno su P64.
  - Su P512 e32k sta sotto e2k di 0,021, cioe di 6,2 errori standard.
  - Il segnale registrato e assente. Le rubriche che i bracci imparano tutti non distinguono le banche.

## 4. Cosa dice

- **Il metodo regge alla taglia della fase 4.**
  - Equivalenza su 4.000 passi entro la tolleranza delle curve.
  - Un ritmo al 71% dello stesso codice sulla GPU.
  - L'host costa 0,81 s esposti a passo.
  - Con un calcolo sparso veloce quanto il banco denso, il ritmo resterebbe a 0,52-0,70 di m1.
- **log E paga ancora, poco sul BPB e molto sulla memoria.**
  - e8k → e32k vale 0,0052 sul BPB, con un seed solo, e il distacco non cresce piu.
  - Sulla rubrica K da 16.384 voci la banca grande e quasi 3 volte e8k (0,160 contro 0,054).
  - E il quadro della letteratura sui MoE (§4 del piano): la banca porta conoscenza.
- **Sul ragionamento non si vede niente.** Le sonde con nome sono sature o a sfavore della banca grande.

## 5. Raccomandazione

**La fase 5 del piano, nel motore, con e8k ed e32k come le due taglie di banca.**
- Export dei due checkpoint finali nel motore C, parita dei logit con PyTorch, tok/s in inferenza.
- Le due banche sono gia allenate, con lo stesso nucleo e gli stessi token. I checkpoint finali (passo 29.296) sono in
  `E:/SiliconLLM_Artifacts/sparse_capacity/f4/<braccio>/last.pt`, con questo SHA-256:
  - e2k: `677fe0a7d27f341cf1bcdfa307931441e9cb45d043a9e465d9daf229f21ccdb4` (1,27 GB);
  - e8k: `7902950768aa8b0760c0d4f9cef3ab017b81ce5919421fcbcf9f1061846480be` (4,89 GB);
  - e32k: `d61083d2b7a87730574818f0ffad1932e6a64a808bced317629507cb917a6389` (19,4 GB).
- D-R resta "non mostrato" a questa scala: le letture di questa fase sono registrate. Una sonda di ragionamento che
  non saturi va disegnata, ma non blocca la fase 5.

**Cosa la smentirebbe:** se un secondo seed di e8k ed e32k desse un guadagno sotto 0,005. Ma K16384 (0,054 → 0,160)
sta molto fuori dal rumore e indica la stessa direzione.
