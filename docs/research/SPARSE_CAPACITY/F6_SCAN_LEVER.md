# F6: la leva dello scan (ricalcolo a blocchi al posto della memoria B·L·2D·N)

2026-12-17. Pagina chiesta con il si del 2026-12-17. Serve alla fase 6: dice quante ore costa la bozza a D512 con
l'ibrido.

**La leva.** Lo scan di Mamba-1 (`phase55_ssm.SSMBlock`) tiene per il backward gli stati di ogni passo, cioe
B·L·2D·N valori per strato. La leva (`sc6_cores.m1_forward_chunked`) fa lo stesso ciclo sequenziale a blocchi di
T = 64 passi, sotto `torch.utils.checkpoint`. Tiene solo lo stato all'inizio di ogni blocco e nel backward ricalcola
il blocco. La matematica e la stessa:
- in avanti le uscite sono identiche bit a bit;
- i gradienti differiscono al massimo di 9,5e-8 relativo, per l'ordine delle somme (selftest di `sc6_cores.py`).

**Misura** (`sc6_time.py`; 3 passi di riscaldamento e 12 misurati, mediana; passo di 16 x 512 token; RTX 3060 al 97%
della memoria; PC in uso, carico CPU 1-6%). File: `results/sparse_capacity/f6_cores_time.json` e
`f6_cores_time_e16k.json`; l'attenzione a parametri pari in `f6_cores_time_attnw.json`.

| Configurazione | Oggi: micro-batch, passo, picco GPU | Con la leva: micro-batch, passo, picco GPU | Passo con la leva / oggi |
|---|---|---|---|
| D256 L8 e2k, banca su GPU (fase 4) | 8 x 2, 5,91 s, 6,8 GB | 16, 4,94 s, 3,6 GB | 0,84 |
| D512 L12 e2k, banca sull'host | 8 x 2, 17,39 s, 10,8 GB | 16, 18,18 s, 4,1 GB | 1,05 |
| D512 L12 e16k, banca sull'host | 4 x 4 (8 e 16 OOM), 38,52 s, 7,8 GB | 16, 30,98 s, 6,8 GB | 0,80 |

- La leva toglie la memoria dello scan: a ogni taglia il micro-batch arriva a 16 senza accumulo.
- Il ricalcolo costa un secondo scan in avanti nel backward. A D512 e2k quel costo supera il risparmio dell'accumulo, e
  la leva e piu lenta del 5%.
- A D256 e a e16k la leva vince, rispettivamente del 16% e del 20%.
- Questa ripartizione fra scan e accumulo e una lettura dei tre numeri, non una misura per parti.

**Ore della fase 6.** I tre bracci della bozza a D512 (e2k s0, e2k s1, e16k) fanno 240 M token ciascuno, cioe 29.296
passi.

| | e2k (x2) | e16k | Ore |
|---|---|---|---|
| Ibrido, oggi | 17,39 s | 38,52 s | ~597 |
| Ibrido, il meglio per braccio (oggi su e2k, la leva su e16k) | 17,39 s | 30,98 s | ~535 |
| m2h | 9,26 s | 21,65 s | ~327 |
| attn (13 D/8, parametri pari) | 8,80 s | 21,62 s | ~319 |

- **Guadagno della leva sulla bozza:** ~62 h su ~597, cioe il 10%, tutto sul braccio e16k (da ~313 a ~252 h).
- **Sul confronto dei nuclei a D256** porta il run dell'ibrido da ~48 h a ~40 h di passi.
- **La leva non cambia l'ordine dei nuclei.** A D512 il passo dell'ibrido resta circa il doppio di quello di m2h
  (17,4 contro 9,3 s su e2k), perche il limite e il ciclo sequenziale in Python. Lo scan a blocchi T x T e stato provato
  nell'emendamento 1 del test di meccanismo ed e 10 volte piu lento.
- **Il 2x si recupera con un nucleo che lo scan non lo fa in sequenza** (SSD di m2h), non con la memoria. E la domanda
  di [F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md).

**Uso.** La ricetta f6 accende la leva per l'ibrido (`sc6_cores.apply_core`). Alla fase 6 si sceglie per braccio il
modo piu veloce: e la regola delle ore nel verdetto (`sc6_verdict.phase6_hours`).
