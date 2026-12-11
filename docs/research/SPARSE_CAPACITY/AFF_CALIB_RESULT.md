# Taratura dell'esplicita a D256: risultato

2026-12-11. Protocollo: [AFF_CALIB_PROTOCOL.md](AFF_CALIB_PROTOCOL.md) (registrato 07c0f5b, emendamento c55ee91).
Numeri: `results/sparse_capacity/aff_calib/` (`result.json`, `train.jsonl`, `diag.txt`), verdetto in
`results/sparse_capacity/aff_calib_verdict.txt`. Fase 5 del PLAN, domanda D-R.

## 1. Verdetto: NON SA, D-R a D256 chiusa

| Lettura | Valore | Regola |
|---|---|---|
| Passi, ore | 5.500 su 5.500, 9,92 h (tetto 11 h non toccato) | - |
| Controllo: esplicita della fase 4 (2.048 coppie) | **0,958** | > 0,7: lo strumento legge |
| affperm, esatte su 2.048 coppie mai allenate | **0,007** | ≥ 0,5: non passa |
| aff, esatte su 2.048 coppie mai allenate | **0,007** | ≥ 0,5: non passa |
| Curve, ultimo quarto (y a 4.000 → fine) | affperm 0,000 → 0,007, aff 0,000 → 0,007 | Δ +0,007 < M = 0,033: piatte |

- M e 3 volte la deviazione standard dell'esplicita della fase 4 fra le curve 2.500-5.000 (0,011). Il pavimento 0,02 e
  i 3 errori standard (0,005) sono piu piccoli.
- Le esatte sono piatte dal passo 1.500 in poi: fra 0 e 0,02 a ogni curva da 256 coppie, per tutte e due le varianti.
- Nomi sbagliati e copia stanno a 0,000: non c'e una scorciatoia.
- **Per la regola registrata: niente altre sonde D-R su questo nucleo.**

## 2. Cosa sa fare il nucleo (diagnosi, non condizione)

`sc_aff_diag.py`, sul checkpoint finale, 512 coppie di test per variante, cifre lette una per una (teacher forcing):

| Cifra della risposta | 1ª | 2ª | 3ª | 4ª |
|---|---|---|---|---|
| affperm, cifra giusta | 0,207 | 0,219 | 0,207 | **1,000** |
| aff, cifra giusta | 0,203 | 0,205 | 0,227 | **1,000** |

- **L'ultima cifra e sempre giusta, anche con la permutazione.** Il nucleo esegue a·x[π(i)] + b sulle coppie mai viste,
  ma solo per l'ultima posizione della risposta.
- Sulle prime tre il caso vale 0,1. Il nucleo sta a ~0,21 e spesso somma b senza moltiplicare per a (~22% delle cifre
  sono compatibili con x + b).
- Esempio (aff): `lin_7_0_7_4_7_7_7_6("3 4 9 9")`, vero "1 2 0 9", predetto "9 8 8 9".
- **Lettura:** la difficolta non e l'aritmetica, ne l'indirezione di posizione, ne la lunghezza del nome. E legare la
  coppia (a_i, b_i) giusta alla cifra i quando ce ne sono quattro. Il nucleo lo fa per una posizione sola. E una
  descrizione dei numeri, non un meccanismo verificato.

## 3. Letture di contorno

- **La lettura per token** sale da 0,63 a 0,76: 6 dei 10 token della risposta sono di formato, e l'ultima cifra vale
  un altro 0,1. Per questo la metrica primaria e l'esatta, non i token.
- **Il resto della fase 4 perde un po'**, perche il replay e al 37,5%:
  - K2048 da 0,917 a 0,754, K16384 0,002;
  - BPB di validazione da 0,923 a 0,955 (top-1 0,637).

  Non entra nella regola.

## 4. Cosa dice per la tesi

- D-R non si misura a D256: il nucleo da 4,6 M non esegue una procedura scritta con funzioni uniche per nome.
- Senza questa esecuzione, una rubrica grande non misura la memoria della banca. Lo dice la lezione del PLAN §6.
- La fase 6 (nucleo piu grande, D-R dall'inizio) resta la strada per D-R.
- Da questo run la sua taratura prende due cose:
  - legge le esatte per posizione, non solo per risposta;
  - il segnale da cercare e la seconda posizione che si accende, non l'ultima.

## 5. Raccomandazione (una)

- **Proposta:** prima del protocollo della fase 6, le due leve d'ingegneria della bozza:
  - il backward del calcolo sparso senza il buffer per coppia, deterministico, con il selftest bit a bit della fase 4;
  - l'accumulo dei gradienti con la banca sull'host.

  Poi una seconda cella di taglia (~2 h) da cui escono le ore vere, e solo allora il protocollo con la taratura per
  posizione.
- **Cosa la smentirebbe:** se con le leve D512 L12 con la banca grande resta sotto ~350 tok/s, la fase 6 a tre bracci
  supera i ~30 giorni. In quel caso si propone D384 L10, che con le leve si misura nella stessa cella.
