# F6: lo scan fuso di Mamba-1 e la scelta del nucleo

2026-12-22. Fase 6 del [piano](PLAN.md). Pagina chiesta con il si al seed 1. Dice:
- se il 2x dell'ibrido, che viene dal ciclo Python ([F6_SCAN_LEVER](F6_SCAN_LEVER.md)), si recupera;
- le ore della fase 6 e i token al mese per nucleo, con la leva migliore di ciascuno;
- la scelta del nucleo con la regola del piano: ibrido se le sue ore stanno entro il 15% di quelle di m2h.

**Esito: il 2x si recupera e la regola sceglie l'ibrido.** Con lo scan fuso in Triton, a D512 il passo dell'ibrido
sta al 2% da m2h con `torch.compile`. Le ore della fase 6 sono ~331 contro ~323 (+2,7%). I numeri di Linux
([F6_LINUX](F6_LINUX.md)) rifanno il conto se la sessione si fa.

## 1. Cosa esiste e cosa gira qui

| Kernel | Su questo PC (Windows, RTX 3060) | Stato |
|---|---|---|
| `mamba_ssm.selective_scan_fn` (CUDA, Gu e Dao) | wheel solo per Linux; compilarlo qui chiede il toolkit CUDA e MSVC, assenti | non provato qui: e una leva della pagina Linux |
| Triton (`triton-windows` 3.7.1) | gira con torch 2.11 cu128, installato isolato in `E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1` (niente nel sistema; il compilatore e il `tcc` incluso) | **scritto e misurato**: `sc6_scan_triton.py` (`adad3df`) |
| `torch.compile` dei mixer | gira con lo stesso Triton | misurato per tutti e tre i nuclei |

**Lo scan fuso** fa la stessa matematica di `phase55_ssm.SSMBlock` e di `mamba_ssm.selective_scan_ref`:
a = exp(Δ A), h = a h + Δ x B, y = C·h + D x.
- **In avanti:** un programma per (batch, 32 canali), con lo stato in registro; lo stato si salva ogni 64 passi.
- **All'indietro:** blocchi a ritroso; si ricalcolano gli stati del blocco, poi la ricorrenza inversa.

**Parita** (selftest 10/10):
- contro il ciclo di oggi, 1e-7 in fp64;
- su un `SSMBlock` in fp32, gradienti entro 2,5e-7;
- in bf16 lo scarto e uguale a quello della leva a blocchi (1,9e-3): e l'arrotondamento bf16, non il kernel.

## 2. Tempi

`sc6_time.py --kernel`, come la cella di F6_SCAN_LEVER: 3 passi di riscaldamento e 12 misurati, mediana, passo di
16 x 512 token, carico CPU 0-9%. Le colonne "oggi" e "leva" sono di F6_SCAN_LEVER (17-12). File:
`results/sparse_capacity/f6_cores_time_kernel.json`.

| Configurazione | Nucleo | Oggi | Leva a blocchi | **Scan fuso** | compile |
|---|---|---|---|---|---|
| D256 L8 e2k, banca su GPU | ibrido | 5,91 s | 4,94 s | **1,86 s** | 2,66 s |
| | attn | 1,81 s | | | **1,68 s** |
| | m2h | 1,87 s | | | **1,76 s** |
| D512 L12 e2k, banca sull'host | ibrido | 17,39 s | 18,18 s | **9,28 s** | 11,50 s |
| | attn | 8,80 s | | | **8,72 s** |
| | m2h | 9,26 s | | | **9,09 s** |
| D512 L12 e16k, banca sull'host | ibrido | 38,52 s | 30,98 s | **22,15 s** | 24,36 s |
| | attn | 21,62 s | | | **21,37 s** |
| | m2h | 21,65 s | | | **21,48 s** |

- **Il 2x era il ciclo Python.** A D512 e2k l'ibrido passa da 17,39 a 9,28 s, cioe da 1,9 a 1,02 volte m2h. A D256 lo
  scan fuso fa 1,86 s, contro 1,76 di m2h con compile e 1,87 di oggi.
- **compile da poco a tutti** (1-7%). Sull'ibrido compila lo scan a blocchi di 64 passi e resta dietro lo scan fuso.
- A e16k il passo e dominato dalla banca sull'host. I tre nuclei stanno entro il 4%.

## 3. Ore della fase 6 e token al mese

La bozza fa tre run a D512 da 240 M token (e2k s0, e2k s1, e16k), cioe 29.296 passi ciascuno.
Ore = 29.296 x (2 x passo e2k + passo e16k) / 3.600. Token al mese = 8.192 / passo x 2.592.000 (30 giorni pieni).

| Nucleo, leva migliore | Ore della fase 6 | Token al mese, D512 e2k | D512 e16k | D256 e2k |
|---|---|---|---|---|
| **ibrido, scan fuso** | **~331** (prima ~535) | 2,29 G | 0,96 G | 11,4 G |
| m2h, compile | ~323 (prima ~327) | 2,34 G | 0,99 G | 12,1 G |
| attn, compile | ~316 (prima ~319) | 2,44 G | 0,99 G | 12,6 G |

**Regola del piano:** ore dell'ibrido / ore di m2h = 331 / 323 = 1,027, dentro il 15%. **Nucleo: ibrido.**
- Sul testo i due sono pari ([F6_CORES_RESULT](F6_CORES_RESULT.md): 0,9215 contro 0,9154, sotto δ = 0,010).
- L'induzione da esempi (EX 0,161 e 0,160 su due seed) e un vantaggio in piu, non il criterio.
- **Lavoro sul motore:** il motore C della fase 5 esegue gia l'ibrido (Mamba-1 e attenzione a finestra), quindi la
  riga "passo di decodifica tipo Mamba-2" del verdetto di F6_CORES cade.

## 4. Cosa non dice, e una condizione

- **Lo scan fuso non ha mai allenato un modello.** La parita e per blocco; nel motore la parita del kernel non bastava
  per quella del sistema (fase 60). Prima di usarlo in un run lungo serve un controllo di allenamento: 2.000 passi
  dell'ibrido D256 e2k con lo scan fuso, dallo stesso seed e con lo stesso ordine dei dati del run di F6_CORES, contro
  la sua curva (scarto del BPB delle curve entro 0,010, come G0 della fase 4). Costa ~1 h di GPU e va nel protocollo
  del confronto Engram, che usa questo nucleo.
- **Un PC in uso, una cella sola.** Le differenze sotto il 5% fra nuclei non pesano: la regola guarda il 15%.
- **Linux puo spostare il conto:** gpu-unlock accelera i matmul bf16, non lo scan fuso in fp32. mamba_ssm puo
  accelerare l'ibrido. Se la sessione si fa, la regola si riapplica con quei tempi.
