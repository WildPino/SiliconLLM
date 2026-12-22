# F6, emendamento 1: il seed 1 del tempo 2 dell'ibrido

2026-12-22. Emendamento di [F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md), dopo [F6_CORES_RESULT](F6_CORES_RESULT.md), con il
si del 2026-12-22. E una lettura per la scelta del nucleo della fase 6, alla domanda D-R.

**Cosa.** Il tempo 2 dell'ibrido si ripete con `--seed 1`, tag `f6c_t2_hybrid_s1`. Resta tutto uguale:
- il checkpoint di partenza `f6c_t1_hybrid.pt`;
- le rubriche EX, DEMO e UNDEMO, con i pool, le cifre tenute, i nomi mai visti e i contesti delle letture: dipendono
  da seed fissi, non dal seed del run;
- la ricetta, 5.500 passi, lr 3e-4 costante, e le quote del flusso;
- il tetto di 14 h.

Cambia solo l'ordine dei dati: il flusso della fase 4 (60 + seed), lo stream aff (7400 + seed), gli usi (6100 + seed),
le definizioni (6200 + seed) e l'estrazione delle quote (8400 + seed).

**Codice:**
- `sc_dr3_named.py`: `--seed` accetta 0 o 1, e il seed 1 vale solo per l'ibrido;
- `sc6_verdict.py --induce_s1`: la stessa regola di INDUCE del protocollo. EX sulle cifre mai viste deve stare sopra il
  piu alto dei suoi controlli (copia, 64 regole alla cieca, nomi mai visti, esclusione con parita) di almeno 0,10 e 4 SE
  per funzione, con l'esplicita aff >= 0,5. Selftest 21/21.

**Lettura.** Il verdetto stampa REGGE o NON REGGE e tutte le letture per nucleo del protocollo, accanto allo s0
(0,161 contro 0,023).

**Regola della scelta (cambia §4 del protocollo).** La riga "se INDUCE regge, ibrido" non si applica da sola. La scelta
del nucleo della fase 6 torna all'utente, e aspetta due cose:
- questo seed;
- la pagina sulle leve del passo (kernel di scan fuso, sblocco dei tensor core, `torch.compile`), su Windows e su Linux.

Se il seed 1 regge e le leve non chiudono il divario delle ore fra ibrido e m2h, la scelta si presenta con le ore della
fase 6 e i token al mese che ogni nucleo darebbe al modello finale.

**Conduzione.** Prima il dry del tempo 2 (20 passi), poi il run e il verdetto, con la riga in PRENOTAZIONI. Circa 9 h di
GPU. La GPU resta all'ibrido s1 per tutto il run; i timing della pagina sulle leve vengono dopo.

**Cosa toglie.** Un seed solo in piu, e solo per l'ibrido: m2h (0,001, con il 57% di uscite gia viste) e attn (0,051)
non si ripetono. Lo s1 non separa le due cause possibili (decadimento su `A_log` tolto, usi raddoppiati rispetto a DR2).
Misura solo se il segnale regge a un altro ordine dei dati.

## Risultato (2026-12-22)

**INDUCE REGGE.** Verdetto in `results/sparse_capacity/f6c_logs/induce_s1_verdict.log`; run in
`results/sparse_capacity/f6c_t2_hybrid_s1/` (5.500 passi, 8,35 h, non al tetto).

| Lettura | s0 | s1 | controllo |
|---|---|---|---|
| esplicita aff (2.048 coppie) | 0,973 | 0,958 | soglia 0,5 |
| **EX, cifre mai viste** | **0,161** (8,8 SE) | **0,160** (8,8 SE) | 0,023 (esclusione con parita) |
| cifre di EX | 0,59-0,64 | 0,59-0,64 | 0,39 |
| uscite gia viste (EX) | 0,23 | 0,23 | |
| DEMO meno EX | +0,028 (1,3 SE) | −0,022 (−1,0 SE) | porta ≥ 0,10 e 4 SE: no |
| UNDEMO richiamo | 0,992 | 0,996 | 0,000 |
| UNDEMO solo nome | 0,000 | 0,000 | |

L'induzione dell'ibrido si ripete a un altro ordine dei dati con lo stesso valore. La scelta del nucleo torna
all'utente, come registrato.
