# Test di meccanismo, emendamento 1: gli ibridi non leggono l'ingresso, anche con norme sane

2026-12-14 (aggiornato a sera). Protocollo: [ATTN_MECH_PROTOCOL](ATTN_MECH_PROTOCOL.md) §9. Run del 2026-12-12 sul commit fe95df4.

**Registrato INCOMPLETO** (2026-12-14): il test non separa una o due attenzioni e non cambia il nucleo della pista.
Prima viene la taratura AFF v2 ([AFF_CALIB2_PROTOCOL](AFF_CALIB2_PROTOCOL.md)). Il confronto dei nuclei sul testo si fa
alla scelta del nucleo della fase 6, dopo la v2: ibrido di oggi, sola attenzione e un SSM in stile Mamba-2.

## 1. Cosa dice il run

| Braccio | Esatte aff (2.048 coppie) | Per cifra | Ore | Stato |
|---|---|---|---|---|
| rope (porta) | 1,000 | 1,0 / 1,0 / 1,0 / 1,0 | 0,27 | esegue |
| attn | 0,007 | ~0,27 | 0,25 | non ancora |
| a2 | 0,000 | 0,105 / 0,104 / 0,106 / 0,236 | 2,62 | no |
| a1 | 0,000 | ~0,10 | 2,78 | no |
| a4 | 0,000 | ~0,10 | 1,76 | no |

- **Verdetto dello script:** INCOMPLETO. Per la regola serviva big1 (D512), che si e fermato per memoria nelle letture
  (MICRO 16 a D512). Riga D-R dello script: "chiusura confermata" (a1 non esegue).
- Gli ibridi hanno la loss piatta a ~0,72 dal passo 100 e danno una cifra costante per posizione: lo stesso
  punteggio con il nome giusto e con quello sbagliato.

## 2. Diagnosi (non misure: `attn_mech_em1/diag/`)

- **Per parte** (`sc_attn_mech_em1_parts.py`): a1 e a4 non sanno nemmeno copiare. La nll della risposta e 2,303 =
  ln 10 su copia, b = 0, a = 1 e regola piena. rope fa 1,0 su tutte; attn copia a ~0,4.
- **Con RoPE negli ibridi** (a1r e a2r, 1.500 passi, `rope_pilots.log`): esatte 0,000, cifre ~0,10. Non e la
  posizione.
- **Norme per strato** (`sc_attn_mech_em1_norms.py`): negli ibridi le uscite SSM esplodono strato per strato.
  - Il residuo all'ultimo strato arriva a 1e7-3e8 (a1 7,8e7; a2 3,2e8; a4 4,2e7).
  - L'attenzione aggiunge ~70-4.100: in bf16 il suo contributo sta sotto l'arrotondamento, e alla testa non
    arriva.
  - Con sola attenzione il residuo resta fra 500 e 2.200 (rope, attn).
- **Il nucleo della fase 4 e sano** (`sc_attn_mech_core_norms.py`).
  - Su e2k s0 e sul checkpoint della taratura AFF il residuo all'ultimo strato ha media sotto 80 (massimo ~150 per
    posizione), su codice, esplicita e righe aff.
  - Sulle righe aff della taratura, pero, l'SSM dopo l'attenzione (strato 6) aggiunge 72 contro 1,9
    dell'attenzione: uno squilibrio, non una cancellazione. La chiusura D-R a D256 non si spiega con questa causa.
- **Piloti di 400 passi su a1, lr costante** (`blowup_pilots_aff_mix.log`, `blowup_pilot_norm.log`):

| Flusso / nucleo | Residuo al passo 100 / 200 / 400 | Ultimo SSM contro attenzione al passo 400 |
|---|---|---|
| solo aff (registrato) | 575 / 2.746 / 6,0e5 (salto fra 225 e 250) | 5,4e5 contro 223 |
| meta codice, meta aff | 147 / 264 / 583 | 454 contro 16 |
| solo aff, RMSNorm prima di out_proj | 115 / 159 / 317 | 27 contro 31 |

- La norma prima della proiezione d'uscita e quella di Mamba-2 (Dao e Gu 2024, arXiv 2405.21060, §7.1, letto):
  "instabilities were prone to arising in larger models", corrette con "an extra normalization layer ... right before
  the final output projection". Anche Jamba (Lieber et al. 2024, arXiv 2403.19887, §6) scrive che "Mamba layers
  necessitate special normalization to stabilize training at large scale".
- Mescolare testo rallenta l'esplosione ma non la toglie: l'ultimo SSM pesa gia 28 volte l'attenzione.
- Con la norma, al passo 400 c'e un picco (norma del gradiente 7,8, loss 1,05): da guardare nel pilota lungo.

## 3. Pilota con la norma e tempi dello scan (14-12, `diag/norm_pilot.log`, `diag/scan_time.log`)

- **a1 con RMSNorm prima di out_proj, 1.500 passi:** esatte 0,000 su 2.048 coppie, cifre 0,094-0,100, nome sbagliato
  uguale. La norma toglie l'esplosione ma non il fallimento: l'ibrido non legge l'ingresso nemmeno con norme sane.
  Un primo lancio era stato fermato al passo 500 (forward con indicizzazione per passo, backward ~40 volte piu lento).
- **Quadro:** da zero, a questo budget, eseguono solo i nuclei di sola attenzione (rope 1,000, attn 0,27 per cifra);
  ogni ibrido con SSM resta al caso, con o senza RoPE e norma. rope fa 3.000 passi in 0,27 h, a1 in 2,78 h.
- La regola D-R registrata stampa "chiusura confermata"; a1 non ha imparato nemmeno a copiare, quindi la riga dice
  che l'ibrido non impara da zero qui, non quanto vale il nucleo dopo la fase 4.
- **Scan a blocchi con ricalcolo (forma con somma segmentata T x T):**

| Misura (mediana di 5) | Ciclo di oggi | Blocchi T 8 | Blocchi T 16 |
|---|---|---|---|
| Passo a1 completo, 16 x 512 token | 3,50 s, 9,4 GiB | | 33,8 s, 4,6 GiB |
| Scan da solo B16 Dn512 (ciclo con indicizzazione) | 20,2 s, 9,1 GiB | 2,9 s, 2,4 GiB | 3,9 s, 4,3 GiB |

  - Nel passo completo la forma a blocchi e ~10 volte piu lenta: il peso T x T per canale e stato (B, T, T, Dn, N)
    non diventa un prodotto di matrici, perche in Mamba-1 il decadimento e per canale. Mamba-2 lo rende scalare per
    testa, e per questo la sua forma a blocchi usa le matmul.
  - Il ciclo da solo e lento per lo stesso difetto di indicizzazione: non e il riferimento; lo e il passo completo.
  - Le righe senza checkpoint di blocco (15 e 22 GiB) traboccano nella memoria condivisa: non valgono.
  - Non provata: il ciclo sequenziale di oggi con ricalcolo per blocco (stessa memoria ridotta, tempo atteso ~uguale).

## 4. File

- Run: `results/sparse_capacity/attn_mech_em1/` (bracci, `mech.log`) e `attn_mech_em1_verdict.txt`.
- Diagnosi: gli script `sc_attn_mech_em1_*.py` e `sc_attn_mech_core_norms.py`, con i log in `attn_mech_em1/diag/`.
- Leva dello scan (prototipo): `sc_scan_chunk.py` (uguale al ciclo entro 1,4e-6 relativo, uscite e
  gradienti) e `sc_scan_time.py`.
