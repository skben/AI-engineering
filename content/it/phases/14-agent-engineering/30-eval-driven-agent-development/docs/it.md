# Sviluppo di agent guidato dalle eval

> L'indicazione di Anthropic: "start with simple prompts, optimize them with comprehensive evaluation, and add multi-step agentic systems only when needed." La valutazione non è l'ultimo passo. È il ciclo esterno che guida ogni altra scelta nella Phase 14.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** All of Phase 14.
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare i tre livelli di valutazione (benchmark statici, offline personalizzate, online in produzione) e a che cosa serve ciascuno.
- Spiegare il ciclo stretto evaluator-optimizer.
- Descrivere la best practice del 2026: le eval vivono accanto al codice, girano in CI, fanno da gate sulle PR.
- Collegare ogni lezione della Phase 14 al caso di eval che genera.

## Il problema

Gli agent superano le demo. In produzione falliscono in modi che le demo non sanno prevedere. I benchmark rispondono a "questo modello è capace in generale?", non a "questo agent sta rilasciando le patch giuste per il mio prodotto?". La risposta: valutazione su tre livelli, in esecuzione continua, con ogni guardrail e ogni regola appresa associati a un caso di eval.

## Il concetto

### Tre livelli di valutazione

1. **Benchmark statici**: SWE-bench Verified per il codice (Lezione 19), WebArena/OSWorld per navigazione / desktop (Lezione 20), GAIA per l'agent generalista (Lezione 19), BFCL V4 per l'uso degli strumenti (Lezione 06). Si usano per il confronto tra modelli e come gate sulle regressioni. La contaminazione è reale: SWE-bench+ ha trovato il 32.67% di fuga delle soluzioni. Riporta sempre gli score su SWE-bench Verified o su un set verificato contro le fughe come SWE-bench+.

2. **Eval offline personalizzate**: la forma del tuo prodotto:
   - LLM-as-judge (Langfuse, Phoenix, Opik, Lezione 24).
   - Basate sull'esecuzione (esegui la patch, controlla i test).
   - Basate sulla traiettoria (confronta le sequenze di azioni con quelle gold; OSWorld-Human mostra che i migliori agent sono 1.4-2.7x oltre il gold).

3. **Eval online**: in produzione:
   - Session replay (Langfuse).
   - Alert attivati dai guardrail (Lezioni 16, 21).
   - Tracciamento di costo / latenza per passo (span OTel, Lezione 23).

### Evaluator-optimizer (Anthropic)

Il ciclo stretto:

1. Il proponente genera un output.
2. Il valutatore giudica.
3. Si raffina finché il valutatore approva.

È Self-Refine (Lezione 05) generalizzato. Qualsiasi flusso di agent che ti interessa può essere avvolto in un evaluator-optimizer per renderlo affidabile.

### Best practice del 2026

- Le eval vivono accanto al codice.
- Girano in CI a ogni PR.
- Il merge dipende dagli score di eval (ad es. "nessuna regressione > 5% rispetto a main").
- Ogni guardrail corrisponde a un caso di eval.
- Ogni regola appresa (Reflexion, learn-rule di pro-workflow) corrisponde a un caso di fallimento.

### Legare insieme la Phase 14

La maggior parte delle lezioni della Phase 14 genera casi di eval. La tabella elenca le lezioni con il caso più chiaro:

| Lezione | Caso di eval che genera |
|--------|------------------------|
| 01 Agent Loop | Budget esaurito, protezione dal ciclo infinito |
| 02 ReWOO | Il planner ripianifica correttamente quando uno strumento fallisce |
| 03 Reflexion | Le riflessioni apprese si applicano al retry |
| 05 Self-Refine/CRITIC | Il giudice approva l'output raffinato |
| 06 Tool Use | La coercizione degli argomenti funziona; gli strumenti sconosciuti vengono rifiutati |
| 07-10 Memory | Le citazioni del retrieval corrispondono alle fonti; i fatti obsoleti vengono invalidati |
| 12 Workflow Patterns | Ogni pattern produce l'output corretto |
| 13 LangGraph | La ripresa riproduce esattamente lo stato |
| 14 AutoGen Actors | La DLQ cattura gli handler andati in crash |
| 16 OpenAI Agents SDK | Il guardrail scatta sugli input giusti |
| 17 Claude Agent SDK | I risultati dei subagent tornano all'orchestratore |
| 19-20 Benchmarks | Score su SWE-bench Verified, tasso di successo su WebArena, efficienza su OSWorld |
| 21 Computer Use | La sicurezza per passo intercetta il DOM iniettato |
| 23 OTel | Gli span emettono gli attributi richiesti |
| 26 Failure Modes | I detector etichettano i fallimenti noti |
| 27 Prompt Injection | Il PVE rifiuta i recuperi avvelenati |
| 28 Orchestration | Il supervisor instrada verso lo specialista giusto |
| 29 Runtime Shapes | La DLQ gestisce un N% di fallimenti |

Se la tua suite di eval ha un caso per ogni riga, hai coperto il cuore della Phase 14.

### Dove lo sviluppo guidato dalle eval fallisce

- **Nessuna baseline.** Le eval senza un ultimo stato noto come buono sono illeggibili. Conserva le baseline.
- **LLM-judge senza ancoraggio.** Anche i giudici allucinano. Pattern CRITIC (Lezione 05): il giudice si ancora a strumenti esterni.
- **Overfitting alle eval.** Ottimizzare per l'eval diverge dall'utilità in produzione. Ruota i casi.
- **Eval instabili (flaky).** I casi non deterministici causano falsi allarmi. Fissa i seed, fai snapshot dello stato.

```figure
ae-eval-three-layers
```

## Costruiscilo

`code/main.py` è un harness di eval in stdlib:

- Registro dei casi con categorie (benchmark, personalizzato, online).
- Un agent da copione sotto test.
- Ciclo evaluator-optimizer: proponi, giudica, raffina fino all'approvazione o al massimo di round.
- Gate di CI: tasso di successo aggregato + regressione rispetto alla baseline.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: esito pass/fail per caso, flag di regressione, verdetto del gate di CI.

## Usalo

- Scrivi i casi di eval nello stesso repo del codice del tuo agent.
- Eseguili a ogni PR tramite CI.
- Fai fallire la build in caso di regressione.
- Monitora il tasso di successo nel tempo.
- Lega ogni fallimento in produzione a un nuovo caso.

## Mettilo in produzione

`outputs/skill-eval-suite.md` costruisce una suite di eval a tre livelli per un prodotto basato su agent, con gate di CI e tracciamento delle regressioni.

## Esercizi

1. Prendi uno dei tuoi fallimenti in produzione. Scrivi un caso di eval che lo riproduca. Il tuo agent lo supera adesso?
2. Costruisci una rubrica LLM-judge per il tuo dominio con tre dimensioni (fattuale, tono, ambito). Assegna uno score a 50 sessioni.
3. Collega la suite di eval alla CI. Fai fallire la build con una regressione >=5%.
4. Aggiungi una metrica di efficienza della traiettoria: quanti passi ha fatto l'agent rispetto a una traiettoria gold?
5. Mappa ogni lezione della Phase 14 su un caso di eval nella tua suite. Ne manca qualcuna? È una lacuna da colmare.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Benchmark statico | "Eval pronta all'uso" | SWE-bench, GAIA, AgentBench, WebArena, OSWorld |
| Eval offline personalizzata | "Eval di dominio" | LLM-as-judge / esecuzione / traiettoria sulla forma del tuo prodotto |
| Eval online | "Eval di produzione" | Session replay, alert dei guardrail, tracciamento di costo/latenza |
| Evaluator-optimizer | "Proponi-giudica-raffina" | Si itera finché il giudice approva |
| Gate di CI | "Blocco del merge" | Far fallire la build in caso di regressione delle eval |
| Baseline | "Ultimo stato noto come buono" | Score di riferimento per rilevare la regressione |
| Efficienza della traiettoria | "Passi oltre il gold" | Numero di passi dell'agent diviso per il minimo di un esperto umano |

## Letture consigliate

- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — "start simple, optimize with evals"
- [OpenAI, SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) — il benchmark curato
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) — benchmark sull'uso degli strumenti
- [Langfuse docs](https://langfuse.com/) — eval + session replay in pratica
