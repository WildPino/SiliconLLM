# F5: la RAM dell'host di e32k, la causa

2026-12-07. Primo punto della fase 5 del [piano](PLAN.md) (domanda **D-M**). Nella fase 4 il trainer di e32k occupava
molto piu dei 25,8 GB di stato stimati, e la memoria impegnata cresceva di circa 1 GB l'ora. Qui si spiega perche, e
quanta RAM serve davvero.

**Strumento.** `benchmarks/sparse_capacity/sc4_memprof.py` ricostruisce e32k come `sc4_train.py`, carica il
checkpoint finale e fa:
- 150 passi di allenamento;
- una curva (uso degli esperti, val, letture);
- un salvataggio su un percorso di prova;
- altri 60 passi, e poi 60 con l'host saltato.

A ogni tappa registra i contatori del processo (memoria impegnata privata e working set), le regioni impegnate per
allocazione, i thread e gli allocatori di torch. Dati: `results/sparse_capacity/f5_memprof_{legacy,new,first_legacy}.jsonl` e `f5_equiv.log`.

## 1. Le due cause, corrette senza cambiare la matematica (`9e0bf4b`)

1. **Un thread nuovo a ogni passo.**
   - L'aggiornamento dell'host della fase 4 partiva in un `threading.Thread` nuovo a ogni passo.
   - Il kernel e in OpenMP (libgomp di MinGW), che crea un pool di 5 worker per ogni thread chiamante nuovo e non lo
     libera quando quel thread finisce.
   - Con l'aggiornamento della fase 4 il profilo misura, per passo, +4,99 thread e +2,75 MB di memoria impegnata. A
     ~9,3 s per passo sono circa 1,1 GB l'ora: e la crescita osservata nel run.
   - Con un solo thread che vive per tutto il run: 37 thread fissi, +0,05 MB per passo (rumore).
   - Con l'host saltato la crescita sparisce anche nell'aggiornamento vecchio (0,03 MB per passo): la perdita sta
     nella chiamata al kernel.
2. **Il caricamento del checkpoint.**
   - Un `torch.load` normale lascia impegnati +21,8 GB dopo il ritorno, poco piu della dimensione del file (19,4 GB).
     Sono memoria che l'allocatore tiene per riusarla.
   - Con `mmap=True` il file e mappato: il picco e transitorio e dopo il caricamento restano +0,04 GB.
   - e32k nella fase 4 non e mai stato ripreso, quindi questa causa non c'era nel suo run. Pesa a ogni ripresa.

**Equivalenza della correzione** (`f5_equiv.log`): EQUIV PASS 13/13. L'aggiornamento in pipeline e uguale bit a bit a
quello sincrono su 30 passi, e la ripresa da checkpoint e uguale bit a bit.

## 2. Dove va la memoria di e32k, corretto

Banca di 1,61 G pesi. Valori a regime, dopo 150 passi:

| Voce | Impegnata (GB) | Spiegazione |
|---|---|---|
| Processo, CUDA, librerie | 1,6 | Prima della costruzione del modello |
| Master, momenti AdamW (12 B a peso) | 19,6 | 19,3 attesi; 9 allocazioni da 2-2,6 GB |
| Gradienti pinned (4 B a peso) | 6,4 | 24 allocazioni da 256 MiB, esatte |
| Codici e scale pinned sull'host | 1,9 | 0,69 attesi: l'allocatore pinned arrotonda i blocchi da ~17 MB |
| Allocazioni piccole (1-64 MB) | 1,5 | Temporanei della costruzione, parametri del nucleo |
| Memoria della GPU riservata (WDDM) | 14,7 | Windows la conta nella memoria impegnata, ma non occupa RAM |
| **Totale impegnato** | **46,9** | Piatto per 270 passi, una curva e un salvataggio |

- **Residente (working set):** fra 27,3 e 31,6 GB a regime. Il resto della memoria impegnata e quella della GPU.
- **I dati** (4,6 GB) sono un file mappato: non sono memoria privata.
- **La curva** aggiunge 0,03 GB, **il salvataggio** niente (118 s).
- **Il picco** e alla ripresa: 46,6 GB residenti e 50,7 impegnati per un momento. Sono le pagine del checkpoint
  mappato (19,4 GB). Sono pagine di un file, che il sistema puo togliere sotto pressione, ma questo non e stato provato
  su una macchina con poca RAM.

**Il run della fase 4, rifatto con le due cause.** 46,9 GB di partenza piu 2,75 MB per passo danno ~107 GB impegnati
verso il passo 22.000 e ~127 GB alla fine. Una parte delle pagine perse resta residente: nel profilo con
l'aggiornamento vecchio, il working set sale di 7 MB per passo finche il sistema non lo riduce.

## 3. Quanta RAM serve

Residente ≈ 3,6 GB fissi + 17,4 B per peso della banca (stato da 16 B, codici e arrotondamenti). La memoria impegnata
aggiunge ~15 GB per la GPU riservata. Il limite di Windows (RAM piu file di paging) deve coprirla, ma la RAM no.

| Caso | Residente a regime | Picco alla ripresa | Impegnata |
|---|---|---|---|
| e32k (1,61 G pesi, stato 25,8 GB) | ~32 GB | ~47 GB (pagine del file) | ~47 GB |
| Banca con 40 GB di stato (2,5 G pesi) | ~47 GB, stimati | ~77 GB, stimati | ~62 GB, stimati |
| La banca piu grande in 40 GB di RAM | 2,1 G pesi, ~33 GB di stato, stimati, senza margine per il sistema | | |

Le righe stimate scalano linearmente le voci della banca misurate in e32k; non sono state misurate.

## 4. Cosa resta

- **Nella fase 5** si allena con l'aggiornamento corretto e il caricamento mappato.
- Un numero di RAM entra in un documento pubblico solo con questa pagina accanto.
- **Una leva non usata:** la ripresa potrebbe caricare il checkpoint per tensore. Toglierebbe il picco, che pero e
  fatto di pagine di un file e non blocca un run.
