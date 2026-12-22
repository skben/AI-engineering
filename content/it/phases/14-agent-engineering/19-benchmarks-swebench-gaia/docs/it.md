# Benchmark: SWE-bench, GAIA, AgentBench

> Tre benchmark fanno da ancora alla valutazione degli agent nel 2026. SWE-bench testa la correzione del codice con patch. GAIA testa l'uso generalista degli strumenti. AgentBench testa il ragionamento in più ambienti. Conosci la loro composizione, la loro storia di contaminazione e ciò che non misurano.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 06 (Tool Use)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare l'harness di test di SWE-bench (FAIL_TO_PASS) e spiegare perché fa da gate sugli unit test.
- Spiegare perché esiste SWE-bench Verified (OpenAI, 500 task) e cosa elimina.
- Descrivere il design di GAIA: semplice per gli umani, difficile per l'AI; tre livelli di difficoltà.
- Nominare gli otto ambienti di AgentBench e il suo principale ostacolo per gli LLM open source.
- Riassumere il risultato di SWE-bench+ sulla contaminazione e le sue implicazioni.

## Il problema

Le classifiche ti dicono quale modello vince su un benchmark. Non ti dicono:

- Se il benchmark è contaminato (soluzioni nei dati di addestramento, fughe dal test set).
- Se il benchmark misura ciò che ti interessa (codice, navigazione o generalista).
- Se il valutatore è robusto (confronto AST, controlli di stato, revisione umana).

Conosci i tre benchmark di riferimento e le loro modalità di fallimento prima di citare un numero.

## Il concetto

### SWE-bench (Jimenez et al., ICLR 2024 oral)

- 2,294 issue reali di GitHub da 12 repository Python popolari.
- L'agent riceve: il codebase al commit precedente alla correzione + la descrizione dell'issue in linguaggio naturale.
- L'agent produce: una patch.
- Valutatore: applica la patch, esegue la test suite del repository. La patch deve far passare i test FAIL_TO_PASS (prima fallivano, ora passano) senza rompere i test PASS_TO_PASS.

SWE-agent (Yang et al., 2024) ha raggiunto il 12.5% al rilascio puntando sulle interfacce agent-computer (comandi dell'editor di file, sintassi di ricerca che il modello comprende).

### SWE-bench Verified

OpenAI, ago 2024. Sottoinsieme di 500 task curato da umani. Rimuove le issue ambigue, i test inaffidabili e i task in cui la correzione non era chiara. Benchmark principale per "il tuo agent rilascia patch vere?"

### Contaminazione

- Oltre il 94% delle issue di SWE-bench precede la maggior parte dei cutoff dei modelli.
- **SWE-bench+** ha trovato che il 32.67% delle patch riuscite aveva soluzioni trapelate nel testo dell'issue (il modello vedeva la correzione nella descrizione) e il 31.08% era sospetto a causa di una copertura dei test debole.
- Verified è più pulito ma non privo di contaminazione.

Implicazione pratica: un modello che totalizza il 50% su SWE-bench può totalizzare il 35% su SWE-bench+. Riporta sempre entrambi se dichiari prestazioni su SWE-bench.

### GAIA (Mialon et al., nov 2023)

- 466 domande; 300 trattenute per la classifica privata su huggingface.co/gaia-benchmark.
- Filosofia di design: "concettualmente semplice per gli umani (92%) ma difficile per l'AI (GPT-4 con plugin: 15%)."
- Testa ragionamento, multimodalità, web, uso degli strumenti.
- Tre livelli di difficoltà; il Livello 3 richiede lunghe catene di strumenti attraverso più modalità.

GAIA è ciò che esegui per misurare la "capacità generalista." Non confonderlo con i benchmark specifici per il codice.

### AgentBench (Liu et al., ICLR 2024)

- 8 ambienti tra codice (Bash, DB, KG), giochi (Alfworld, LTP), web (WebShop, Mind2Web) e generazione aperta.
- Multi-turn, ~4k-13k turni per split.
- Risultato principale: ragionamento a lungo termine, presa di decisioni e rispetto delle istruzioni sono gli ostacoli che impediscono agli LLM OSS di raggiungere quelli commerciali.

### Cosa non misurano

- Il costo operativo nel mondo reale (token, tempo reale).
- Il comportamento di sicurezza in condizioni avversarie.
- Le prestazioni sul tuo dominio (usa le tue eval, Lezione 30).
- I fallimenti di coda (i benchmark fanno la media; chi gestisce la produzione si preoccupa dell'1% peggiore).

### Dove il benchmarking va storto

- **Fissazione su un solo numero.** SWE-bench al 50% ti dice meno della distribuzione P50/P75/P95 di costo + passi.
- **Affermazioni contaminate.** Riportare SWE-bench senza menzionare Verified o SWE-bench+ è fuorviante.
- **Benchmark come obiettivo di sviluppo.** Ottimizzare per il benchmark diverge dall'utilità in produzione.

```figure
ae-swebench-gate
```

## Costruiscilo

`code/main.py` implementa un harness giocattolo simile a SWE-bench:

- Task sintetici di correzione di bug (3 task).
- Un "agent" scriptato che propone patch.
- Un test runner che controlla FAIL_TO_PASS (il bug ora è corretto) e PASS_TO_PASS (nulla si è rotto).
- Un classificatore di difficoltà in stile GAIA basato sulla profondità di scomposizione della domanda.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

L'output mostra il tasso di risoluzione per task e per difficoltà e rende concrete le regole del valutatore.

## Usalo

- **SWE-bench Verified** per gli agent di codice. Riporta sempre i punteggi Verified.
- **GAIA** per gli agent generalisti. Usa lo split privato della classifica.
- **AgentBench** per il confronto multi-ambiente.
- **Eval personalizzate** (Lezione 30) per la forma reale del tuo prodotto.

## Mettilo in produzione

`outputs/skill-benchmark-harness.md` costruisce un harness in stile SWE-bench per qualsiasi coppia codebase-task con gating FAIL_TO_PASS / PASS_TO_PASS.

## Esercizi

1. Porta l'harness giocattolo a girare su un repository vero (scegline uno tuo). Scrivi 3 test FAIL_TO_PASS per bug noti.
2. Aggiungi una metrica del numero di passi. Sui tuoi 3 task, quanti passi dell'agent servono per risoluzione?
3. Leggi il paper di SWE-bench+. Implementa un controllo di fuga della soluzione (confronta per pattern il testo dell'issue con il diff).
4. Scarica una domanda GAIA dallo split pubblico. Traccia cosa farebbe un agent di classe GPT-4. Di quali strumenti ha bisogno?
5. Leggi la ripartizione per ambiente di AgentBench. Quale ambiente rispecchia la superficie del tuo prodotto? Che aspetto ha lo "SOTA" lì?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| SWE-bench | "Benchmark per agent di codice" | 2,294 issue di GitHub; la patch deve far passare i test FAIL_TO_PASS |
| SWE-bench Verified | "SWE-bench pulito" | 500 task curati da umani, OpenAI |
| FAIL_TO_PASS | "Gate della correzione" | Test che prima fallivano e devono passare dopo la patch |
| PASS_TO_PASS | "Gate anti-regressione" | Test che passavano e devono continuare a passare |
| GAIA | "Benchmark generalista" | 466 domande multi-strumento facili per gli umani / difficili per l'AI |
| AgentBench | "Benchmark multi-ambiente" | 8 ambienti; multi-turn a lungo orizzonte |
| Contamination | "Fuga dal training set" | Task del benchmark presenti nell'addestramento del modello |
| SWE-bench+ | "Audit di contaminazione" | 32.67% di fuga della soluzione trovata nelle patch riuscite di SWE-bench |

## Letture consigliate

- [Jimenez et al., SWE-bench (arXiv:2310.06770)](https://arxiv.org/abs/2310.06770) — il benchmark originale
- [OpenAI, SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) — il sottoinsieme curato
- [Mialon et al., GAIA (arXiv:2311.12983)](https://arxiv.org/abs/2311.12983) — benchmark generalista
- [Liu et al., AgentBench (arXiv:2308.03688)](https://arxiv.org/abs/2308.03688) — suite multi-ambiente
