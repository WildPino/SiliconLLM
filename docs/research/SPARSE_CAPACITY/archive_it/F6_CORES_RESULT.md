# F6: la scelta del nucleo, il risultato

2026-12-22. Protocollo: [F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md) (`a4dc0f9`).
- **Catena:** dal 17-12 16:19 al 22-12 08:49, ~112 h, nessun passo VOID.
- **Righe:** `results/sparse_capacity/f6c_chain.jsonl`.
- **Verdetti:** `f6c_logs/pilot_verdict.log`, `text_verdict.log`, `dr_verdict.log`.

**Verdetto registrato.**
- **Nucleo: m2h.** E pari con l'ibrido entro δ sul BPB, e vince per le ore della fase 6 (~327 contro ~535). attn e fuori
  dai pari, quindi nessun conflitto attn.
- **Lavoro sul motore:** il passo di decodifica tipo Mamba-2, accanto all'attenzione a finestra, con la parita dei logit.
- **D-R:** riga 3 (TIENE). Le definizioni si tengono e non si usano; le rubriche da esempi sono misurabili con l'ibrido.

## Testo (D256 e2k, 240 M token, lr 3e-3 per tutti dai piloti)

| Nucleo | BPB | top-1 | K256 | K2048 | K16384 | esplicita fase 4 | ore di run |
|---|---|---|---|---|---|---|---|
| ibrido (ricetta f6, leva) | 0,9215 | 0,6449 | 1,000 | 0,923 | 0,006 | 0,868 | 41,5 |
| attn (13 D/8) | 0,9462 | 0,6400 | 1,000 | 0,938 | 0,005 | 0,949 | 15,4 |
| m2h | **0,9154** | **0,6455** | 0,996 | 0,955 | 0,011 | 0,887 | 15,4 |

- **Piloti:** 3e-3 vince per tutti e tre i nuclei (loss media dei passi 900-999):
  - ibrido 2,294 contro 2,328;
  - attn 2,605 contro 2,653;
  - m2h 2,311 contro 2,373.
- **Controllo della temperatura:** la temperatura stimata e 1,0 per tutti e tre, quindi la calibrazione non prende
  niente.
- **m2h contro l'ibrido:** −0,0061 BPB, sotto δ = 0,010, e +0,0006 di top-1. Un pari.
- **attn contro m2h:** +0,031 BPB, fuori sia da δ sia da 2 δ, e −0,0055 di top-1.
- **Il difetto del decadimento era reale ma non pesava sul testo.** Con la ricetta f6 `A_log` resta all'inizio (3,60 e
  3,67 di media negli strati 0 e 7), e l'ibrido scende da 0,9230 (fase 4) a 0,9215. La differenza, −0,0015, sta dentro
  lo scarto fra seed (0,003).

## D-R per nucleo (tempo 1 dalla ricetta v2, poi il tempo 2 da 5.500 passi)

| Lettura (esatte; per EX e DEMO su cifre mai viste per posizione) | ibrido | attn | m2h | controllo |
|---|---|---|---|---|
| esplicita aff a fine tempo 2 (2.048 coppie) | 0,973 | 1,000 | 0,987 | soglia 0,5 |
| **EX, da esempi** (348 usi per nome) | **0,161** (8,8 SE) | 0,051 (2,9 SE) | 0,001 | 0,023 (esclusione con parita) |
| cifre di EX | 0,59-0,64 | 0,38-0,46 | 0,18-0,21 | 0,39 (esclusione) |
| uscite gia viste, quota (EX) | 0,23 | 0,43 | 0,57 | |
| DEMO, esempi e definizione | 0,189 | 0,045 | 0,000 | 0,023 |
| porta DEMO meno EX | +0,028 (1,3 SE): no | −0,006: no | −0,001: no | ≥ 0,10 e 4 SE |
| UNDEMO, solo il nome | 0,000 (NON MISURABILE) | 0,000 (NON MISURABILE) | 0,000 (NON MISURABILE) | |
| **UNDEMO richiamo** (definizioni, come in allenamento) | **0,992** | **0,996** | **0,996** | nomi mai visti 0,000 |
| UNDEMO richiamo fra righe d'uso (lettura) | 0,957 | 0,004 | 0,898 | 0,000 |
| UNDEMO in contesto (definizione subito prima; lettura) | 0,000 | 0,000 | 0,000 | |
| UNDEMO gemella esplicita (lettura) | 0,999 | 0,970 | 0,968 | |
| UNDEMO catena scritta = richiamo x gemella (lettura) | 0,956 | 0,004 | 0,870 | |

Etichette: ibrido INDUCE e TIENE; attn TIENE; m2h TIENE.

## Cosa dice

1. **I tre nuclei tengono la definizione con il nome** (~0,99 di richiamo esatto delle 8 cifre) ed eseguono la regola
   scritta (~0,97-1,00), ma nessuno applica il nome. Applicazione per nome 0,000, cifre al caso (~0,10). Il risultato
   resta 0,000 anche con la definizione nella riga subito prima della domanda.
   - E la forma del two-hop curse di Balesni et al.: i due fatti ci sono, la composizione latente no, quella scritta
     si (0,87-0,96 per ibrido e m2h).
   - La porta USA LE DEFINIZIONI non passa in nessun nucleo, quindi "non sa applicare per nome" e NON MISURABILE e non
     un no.
2. **Il richiamo di attn dipende dal contesto:** 0,996 fra definizioni, 0,004 fra righe d'uso. I due SSM lo tengono
   anche fuori contesto (0,96 e 0,90).
3. **Solo l'ibrido induce: e il primo segnale da esempi della pista.**
   - 0,161 esatte su cifre mai viste in quella posizione, contro 0,023 dell'esclusione con parita.
   - Cifre 0,59-0,64 contro 0,39, e meno uscite gia viste (0,23 contro 0,57 di m2h).
   - In DR2 lo stesso nucleo, con la ricetta della fase 4 e 172 usi per nome, dava 0,001. Sono cambiate due cose
     insieme, il decadimento su `A_log` tolto e gli usi raddoppiati, e questa prova non le separa.
   - E un seed solo.
4. **m2h vince il testo per le ore, ma e il nucleo che induce meno** (0,001, con il 57% di uscite gia viste: ricorda le
   coppie). La regola registrata non lo vede come conflitto: il conflitto guarda la riga della tabella (TIENE, che m2h
   ha), non la riga in piu sulle rubriche da esempi.

## Contro la tesi

- **D-R a D256.** La banca puo tenere procedure con nome solo come fatti: nessun nucleo le applica per nome. D-R da
  esempi diventa misurabile solo con l'ibrido.
- **Fase 6.** Con m2h la prova D-R della fase 6 si riduce al richiamo di fatti. Con l'ibrido si puo misurare anche il
  guadagno della banca sulle regole indotte. Costa ~208 h in piu sulla bozza (535 contro 327).

## Raccomandazione

**Prima di scegliere, un secondo seed del tempo 2 dell'ibrido.**
- **Cosa:** dallo stesso checkpoint del tempo 1 (`--seed 1`; oggi `sc_dr3_named.py` accetta solo il seed 0, serve un
  emendamento di una riga), con le stesse rubriche e le stesse soglie. Circa 9 h di
  GPU.
- **Se INDUCE regge** (EX sopra il controllo di almeno 0,10 e 4 SE): la fase 6 si fa con l'ibrido, perche e l'unico
  nucleo con cui D-R da esempi si misura, al prezzo di ~208 h.
- **Se non regge:** m2h, come da verdetto, e D-R della fase 6 sul richiamo.

**Cosa la smentirebbe:** un s1 dell'ibrido sotto la soglia, oppure una ragione per cui la fase 6 non userebbe le
rubriche da esempi nemmeno con l'ibrido. 9 h sono poche contro le ~208 h che la scelta sposta.
