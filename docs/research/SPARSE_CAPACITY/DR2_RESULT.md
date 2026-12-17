# D-R a D256: la prova in due tempi, il risultato

2026-12-17. Domanda **D-R** del [piano](PLAN.md). Protocollo: [DR2_PROTOCOL.md](DR2_PROTOCOL.md) (registrato
`5ee98d0`). Numeri: `results/sparse_capacity/dr2_t2_e2k_s0/` (`result.json`, `train.jsonl`, `plog.npy`), dry in
`dr2_*_dry/`, verdetto in `results/sparse_capacity/dr2_verdict_measurable.txt`, catena in `dr2_chain.jsonl` e
`results/sparse_capacity/dr2_logs/`.

## 1. Verdetto: NON MISURABILE (POSITIVO), la catena si ferma prima di e32k

| Lettura, e2k s0 a fine tempo 2 | Valore | Regola |
|---|---|---|
| Dry 300 passi: esplicita aff | 0,526 | ≥ 0,5: la catena prosegue |
| Passi, ore | 5.500 su 5.500, 9,63 h (tetto 16 h non toccato) | - |
| Esplicita aff (2.048 coppie mai allenate) = c | **0,929** | ≥ 0,5: l'esecuzione resta |
| Esplicita della fase 4 | 0,981 | lettura |
| Positivo con nome (256), domande nuove, esatte | **0,001** ± 0,001 | sopra 0,023 + 0,10 e 4 SE: **no** |
| Controllo piu forte (esclusione con parita) | 0,023 | - |
| Rubriche 1.024 / 2.048 / 4.096, domande nuove | 0,003 / 0,003 / 0,001 | banda [0,05; 0,465]: nessuna dentro |

- La causa e POSITIVO: anche con 172 righe per nome, il modello non applica la mappa con nome alle cifre mai viste.
  Per regola la catena si ferma qui, e i tempi di e32k non si spendono.
- **Conduzione.** Dry ~3,2 h, tempo 2 di e2k 10,7 h con le letture finali. In tutto ~14 h contro le ~45-62 della catena
  intera.
- La curva delle domande nuove resta a 0,000-0,006 su tutte le rubriche a ogni lettura (1.000-5.000 passi). L'esplicita
  aff sale da 0,66 a 0,87.

## 2. Visti contro nuovi: ha imparato le coppie, non la regola

| Rubrica | Righe per nome | Visti, esatte | Visti, per cifra | Nuovi, per cifra | Quota di uscite gia viste |
|---|---|---|---|---|---|
| 256 | 172 | 0,237 | 0,72 / 0,67 / 0,67 / 0,68 | 0,19 / 0,23 / 0,25 / 0,31 | 0,53 |
| 1.024 | 102 | 0,077 | 0,52 / 0,45 / 0,52 / 0,53 | 0,19 / 0,22 / 0,26 / 0,28 | 0,49 |
| 4.096 | 25 | 0,005 | 0,25 / 0,23 / 0,25 / 0,24 | 0,19 / 0,19 / 0,20 / 0,18 | 0,43 |

Basi calcolate per cifra sulle domande nuove: tabella 0,10, esclusione 0,195, esclusione con parita ~0,39. Nomi mai
visti: 0,10-0,11.

- **Sui visti il modello ricorda le coppie**, e il ricordo scala con le esposizioni: esatte da 0,005 a 0,237, cifre da
  0,25 a 0,72.
- **Sui nuovi sta all'altezza dell'esclusione e sotto la parita.** Le cifre fanno 0,19-0,31, contro 0,195 di chi
  sceglie a caso fra le uscite mai viste. Solo la quarta cifra della rubrica 256 sale a 0,31.
- **La firma e quella del memorizzatore:** circa meta delle risposte nuove ripete un'uscita gia vista in quella
  posizione, che non puo mai essere giusta. Chi esegue la regola avrebbe quota 0.
- **Nello stesso modello la regola scritta e eseguita al 93%.** Quindi manca il passaggio da esempi a mappa, non
  l'aritmetica.

## 3. Cosa dice

- **L'esito registrato (§6):** a D256, mappe con nome imparate da esempi su meta delle cifre per posizione non si
  applicano all'altra meta, anche quando il nucleo esegue la regola scritta. D-R a D256 e chiusa in questo ambito e
  va alla fase 6 con questa famiglia.
- **La predizione era questa** ("sul positivo piu vicina al fallimento"): nel flusso niente premia la regola sopra una
  tabella di ~20 coppie per nome. Il fallimento non separa quindi "il nucleo non puo indurre la mappa" da "il flusso
  non la chiede". Resta una sola cosa nota: con questo flusso la banca riceve coppie, non procedure.
- **Lettura di contorno:** dopo altri 5.500 passi l'esplicita aff passa da 0,566 a 0,929. Il tempo 1 della v2 si fermava
  a meta salita.

## 4. Raccomandazione

Passare al confronto dei nuclei della fase 6, gia deciso: ibrido di oggi, sola attenzione e SSM tipo Mamba-2. Accanto al
testo, per ogni nucleo, la rubrica con nome 256 come lettura, con la ricetta di queste due prove. Su e2k i due tempi
costano ~20 h per nucleo: il costo vero va stimato nel protocollo.

Va con la pagina sulla leva dello scan: ciclo sequenziale con ricalcolo per blocco, e le ore che toglie alla fase 6.

**Cosa la smentirebbe:** un nucleo che sulla rubrica 256 sta sopra l'esclusione con parita sulle cifre nuove. Allora
il limite era del nucleo D256, non del flusso, e D-R andrebbe misurata con quel nucleo prima della scelta.
