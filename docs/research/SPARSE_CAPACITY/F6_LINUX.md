# F6: le leve del passo in una sessione Linux (pagina da approvare prima di ogni cambio di sistema)

2026-12-22. Per la scelta del nucleo della fase 6 ([F6_CORES_EM1](F6_CORES_EM1.md)): ore della fase 6 e token al mese
per nucleo, con le leve che su Windows non ci sono. Accanto c'e [F6_SCAN_KERNEL](F6_SCAN_KERNEL.md), che copre il
kernel fuso su Windows.

**Stato:** script pronti, niente eseguito. **Nessun cambio di sistema** (installazione di gpu-unlock, riga di comando
del kernel, impostazioni di Windows) finche questa pagina non e approvata.

## Le leve, ognuna da sola

| Leva | Cos'e (dalle fonti lette) | Dove agisce nel nostro passo |
|---|---|---|
| **gpu-unlock** (Zagitta/gpu-unlock) | Modulo del kernel Linux, "neither a UEFI application nor a patched NVIDIA driver": al boot, prima del driver, scrive i selettori di velocita ("SS0 `0x88888888` ... full BF16 rate"), poi un FLR. Solo Linux. Ampere "Stable, 100+ user reports". Issue #193 (3060 12 GB LHR, 10de:2504, driver 580.178.04): BF16 23,93 -> 44,39 TFLOPS (+85,5%), FP16 +86,4%, TF32 +91,0%, FP32 di controllo +4,0%. L'autore: "Outputs are bit-identical before and after; only the speed changes", senza un test | Le matmul sotto autocast bf16 (accumulo FP32): proiezioni, attenzione, MLP, banda. Non lo scan di Mamba-1, che e elementwise in fp32 |
| **mamba_ssm** (state-spaces/mamba 2.3.2.post1) | `selective_scan_fn` CUDA. "Core requirements: Linux"; wheel `cu12torch2.10 ... cp312 linux_x86_64` pubblicato (con causal-conv1d 1.7.0) | Lo scan dell'ibrido (stessa matematica di oggi: `selective_scan_ref` ha la stessa discretizzazione) |
| **torch.compile** | Inductor con Triton (su Linux nel wheel di torch) | I mixer di tutti e tre i nuclei; per l'ibrido lo scan compilato a blocchi di 64 passi |
| scan fuso in Triton (`sc6_scan_triton.py`) | Scritto qui, parita in [F6_SCAN_KERNEL](F6_SCAN_KERNEL.md) | Lo scan dell'ibrido |
| leva a blocchi | [F6_SCAN_LEVER](F6_SCAN_LEVER.md) | Lo scan dell'ibrido |

## Cosa misura lo script

`benchmarks/sparse_capacity/sc6_linux_setup.sh` prepara un venv in `$HOME/.venvs/sc6`:
- torch 2.10.0 cu128 e i due wheel di mamba_ssm e causal-conv1d;
- niente nel sistema.

Poi lancia `sc6_linux.py`, che scrive tutto su `results/sparse_capacity/linux/<stock|unlock>/` del disco comune. Ogni
stadio riprende da dove era rimasto.

1. **info:**
   - driver, clock, limite di potenza, versioni;
   - la riga di comando del kernel e lo stato del modulo `gpu_unlock` (`/sys/module`, `journalctl -k`), che danno
     l'etichetta del boot.
2. **matmul:** GEMM 8192^3 in FP16, BF16, TF32 e FP32 (3 di riscaldamento, mediana di 5), come nell'issue #193. Dice se
   lo sblocco e attivo e quanto da su questa scheda.
3. **parita** (il controllo dello sblocco):
   - 20 passi di addestramento di ogni nucleo a D256, con seme e dati fissi;
   - per ogni passo, loss esatte in esadecimale e sha256 di tutti i parametri;
   - due processi per boot: il pavimento dello stesso boot.
   - Il report confronta i due boot bit a bit. Se gia due processi dello stesso boot differiscono, il confronto fra i
     boot si legge contro quel pavimento.
   - Leve dello scan contro lo scan di oggi, su un SSMBlock D256 (stessa prova di Windows: fp32 entro 1e-5, bf16 entro
     il pavimento della leva):
     - Triton fuso;
     - mamba_ssm;
     - compile.
4. **tempi:** il passo di 16 x 512 token (`sc6_time.one`, lo stesso di Windows) per ogni nucleo e leva:
   - ibrido: oggi, a blocchi, Triton, compile, mamba_ssm;
   - attn e m2h: oggi, compile;
   - a D256 e2k, D512 e2k e D512 e16k (banca sull'host, ~60 GB di RAM).
5. **report** (`--report`, dopo i due boot):
   - le ore della fase 6 sui tre bracci della bozza: 29.296 x (2 t_e2k + t_e16k);
   - i token al mese per nucleo e leva, a D512 e2k e e16k;
   - l'identita bit a bit fra i boot.

## Procedura

**0. Requisiti della sessione Linux.**
- Driver NVIDIA proprietario della distribuzione, `gcc`, `python3.12` oppure `uv`.
- I dischi D: ed E: montati in scrittura. Se Windows ha l'avvio rapido o l'ibernazione, NTFS si monta in sola lettura
  e lo script si ferma. Togliere l'avvio rapido e un cambio di sistema: si decide tu.

**1. Boot senza sblocco (`stock`):**

```
bash benchmarks/sparse_capacity/sc6_linux_setup.sh
```

Circa 3 h: e16k e compile sono i pezzi lunghi.

**2. Solo dopo il si a questa pagina, lo sblocco.** I comandi sono quelli del README di gpu-unlock:
- `git clone https://github.com/Zagitta/gpu-unlock`, `cd gpu-unlock`, `make install`;
- `gpu_unlock.targets=all` nella riga di comando del kernel;
- riavvio, poi la verifica con `journalctl -k -b | grep gpu_unlock`.

Dopo, lo stesso comando del punto 1 (~3 h, etichetta `unlock` rilevata da sola).

**3. Il report:**

```
bash benchmarks/sparse_capacity/sc6_linux_setup.sh --report
```

**Per tornare indietro** (dal README): togliere `gpu_unlock.targets=` dalla riga di comando; disinstallare il pacchetto
toglie modulo e drop-in dell'initramfs.

**Rischi dichiarati dall'autore:**
- il modulo e fuori albero e "taints kernel";
- se il firmware non si ferma, "Power off before trying again";
- danni alla GPU "very unlikely", con throttling e gestione della potenza intatti.

Garanzia e Secure Boot non sono trattati nel README. Nell'issue #193 la stessa scheda va, con Secure Boot attivo e il
modulo firmato con una chiave MOK propria.

## Cosa toglie

- **Versioni diverse.** Torch e 2.10 su Linux contro 2.11 su Windows. Ogni leva si confronta con lo scan di oggi nello
  stesso boot Linux, non con i numeri di Windows.
- **La qualita.** La parita e di 20 passi, non un run: dice se lo sblocco cambia i numeri, non se cambia il risultato.
- **Il compile** prende solo i mixer, non banca, router e testa. E la parte che separa i nuclei.
- **Le combinazioni.** Le leve si misurano una per volta. Nel boot `unlock` ogni leva e misurata sopra lo sblocco, e la
  combinazione migliore per nucleo esce dal report.
- **I token al mese** sono del passo di addestramento alle taglie della bozza (D512 e2k e e16k), non di una taglia
  finale, che non e fissata.
- **Tempi indicativi.** Il PC e dedicato alla sessione, ma non e un benchmark sotto controllo.
