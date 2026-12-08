# F5: nel motore, il risultato

2026-12-08. Fase 5 del [piano](PLAN.md), domanda **D-M**. Protocollo: [`F5_ENGINE_PROTOCOL.md`](F5_ENGINE_PROTOCOL.md)
(registrato in `c6d064b`, prima delle celle su e8k ed e32k e della cella di tempo). RAM di e32k:
[`F5_RAM_E32K.md`](F5_RAM_E32K.md).

**Esito: D-M, fase 5 PASS.** Le banche della fase 4 girano nel motore C con gli stessi logit del riferimento fp32,
entro il rumore di un riordino delle somme. Il costo di un token non cambia quando la banca cresce 4 volte: e32k fa
0,992 dei tok/s di e8k a 1 thread.

Numeri: `results/sparse_capacity/f5_parity_{e2k,e8k,e32k}.json`, `f5_time.json`, `f5_verdict.txt`.

## 1. Gate

| Gate | Misura | Soglia | Esito |
|---|---|---|---|
| G-P e8k | top-1 diverso 0,056%, ΔBPB 0,000010; 1 e 6 thread uguali bit a bit | 0,165%, 0,000020 | PASS |
| G-P e32k | top-1 diverso 0,032%, ΔBPB 0,000008; 1 e 6 thread uguali bit a bit | 0,100%, 0,000051 | PASS |
| Controllo piantato (A2 saltato) | e8k 0,623% e 0,000047; e32k 0,604% e 0,000033 | deve fallire | fallisce su tutti e due i criteri |
| G-T, 1 thread | e32k / e8k: mediana 0,992, caso peggiore 0,991 | ≥ 0,8 e > 0,75 | PASS |
| Controllo banale di G-T | e2k contro se stesso: 1,001 (peggiore 1,000) | - | il rapporto ha dispersione ~0,1% |

Gemello nullo (riferimento con le somme riordinate): top-1 diverso 0,055% su e8k e 0,027% su e32k. Il motore sta poco
sopra il nullo: e il rumore degli scatti di A1 e A2 al confine di un arrotondamento, non un errore.

## 2. Tempi

Cella a PC libero il 2026-12-08 10:05-10:28, run D-R in pausa, carico di fondo 2-10%. 4.096 token di validazione uno
alla volta, 5 ripetizioni.

| Braccio | Parametri della banca | File | RAM residente | tok/s, 1 thread | tok/s, 6 thread |
|---|---|---|---|---|---|
| e2k | 101 M | 63 MB | 0,069 GB | 66,7 (66,6-66,7) | 209,6 (209,4-211,1) |
| e8k | 403 M | 192 MB | 0,198 GB | 66,3 (66,2-66,3) | 204,6 (203,5-205,6) |
| e32k | 1,61 G | 708 MB | 0,715 GB | 65,7 (65,7-65,8) | 198,7 (198,2-199,5) |

- A 6 thread il rapporto e32k / e8k e 0,971 (lettura).
- La RAM del motore e il file: codici a 2 bit, scale fp32 e nucleo, nient'altro.

## 3. Letture

- **BPB del motore** sui primi 65.536 token di validazione: e2k 0,9143, e8k 0,9058, e32k 0,8999. Top-1 0,644, 0,647,
  0,648. La fase 4 misurava 2 M token in bf16 (0,9230, 0,9139, 0,9087): l'insieme e diverso e il livello non si
  confronta. I distacchi sono simili: e2k-e8k 0,0085 qui contro 0,0091; e8k-e32k 0,0059 contro 0,0052.
- **Codici:** l'export usa i codici di `w_q`, gli stessi del riferimento. Per e32k il kernel di allenamento ne da 14
  byte diversi su ~403 M. La causa non e stata cercata; la parita e misurata contro `w_q`.
- **Indici a 64 bit** (`88456e3`): la parita di e32k e girata prima del controllo, che non ha trovato trabocchi. Il
  motore ricompilato da logit di e32k uguali bit a bit.

## 4. Predizioni

| Predizione | Esito |
|---|---|
| G-P passa su tutti e due i bracci | si |
| G-T fra 0,85 e 1,0 | 0,992 |
| tok/s a 1 thread fra 60 e 200 | 65,7-66,7, in fondo all'intervallo |

## 5. Cosa dice e cosa non dice

- **Riga sulla tesi.** Un token costa uguale con 2 k, 8 k o 32 k esperti per strato, e la banca occupa in RAM i suoi
  2 bit per peso. A parametri attivi fissi, in questo motore, la capacita cresce senza pagare tempo: e la proprieta che la tesi chiede, ora
  misurata sul modello vero.
- **Non dice:**
  - quanto pesa la banca nel tempo di un token. Il nucleo D256 in fp32 e la testa da 2.048 token sono gran parte del
    costo, e la quota della banca non e stata misurata. Un rapporto piatto vale meno se la banca e una parte piccola;
  - niente su banche oltre la cache L3 con un nucleo piu grande: 708 MB stanno gia molto sopra i 32 MB di L3, ma per
    token si leggono ~200 KB per strato;
  - niente sulla qualita a scala piu grande (D-R e il run in corso).
- **Raccomandazione:** la fase 5 chiude D-M a questa scala. Il prossimo passo e il run D-R gia lanciato
  ([`DR_PROC_BIG_PROTOCOL.md`](DR_PROC_BIG_PROTOCOL.md)). La quota della banca nel tempo di un token si misura solo se
  una decisione ne dipende.
