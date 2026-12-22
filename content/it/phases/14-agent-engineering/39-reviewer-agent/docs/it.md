# Reviewer agent: separare chi costruisce da chi valuta

> L'agent che ha scritto il codice non può valutarlo. Un reviewer è un secondo ciclo con un system prompt diverso, un obiettivo diverso e accesso in sola lettura a tutto ciò che il builder ha prodotto. Il divario tra builder e reviewer è dove vive la maggior parte dell'affidabilità.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 38 (Verification Gate)
**Time:** ~55 minutes

## Obiettivi di apprendimento

- Spiegare perché lo stesso agent non può rivedere in modo affidabile il proprio lavoro.
- Costruire un ciclo di reviewer agent che consuma gli artefatti del builder ed emette un report di review strutturato.
- Scrivere una rubrica del reviewer che valuta dimensioni specifiche, non impressioni.
- Collegare il reviewer al workbench, così il passaggio di revisione umana parte da un artefatto reale.

## Il problema

Chiedi all'agent di correggere un bug. Modifica quattro file, esegue i test e dichiara di aver finito. Il gate di verifica (Phase 14 · 38) conferma che l'accettazione è stata eseguita e che lo scope ha tenuto. Il gate dice `passed: true`. Fai il merge. Due giorni dopo scopri che la correzione ha risolto la metà sbagliata del bug.

L'accettazione è necessaria, non sufficiente. Il reviewer pone le domande che l'accettazione non può porre: questo ha risolto il problema giusto? Ha ampliato lo scope senza segnalarlo? Ha documentato assunzioni che andavano messe in discussione? Ha lasciato il workbench in uno stato da cui la sessione successiva può ripartire?

## Il concetto

```mermaid
flowchart LR
  Builder[Builder Agent] --> Artifacts[diff + state + feedback + verdict]
  Artifacts --> Reviewer[Reviewer Agent]
  Reviewer --> Rubric[reviewer_checklist.md]
  Reviewer --> Report[review_report.json]
  Report --> Human[Human Sign-Off]
```

### Rubrica del reviewer

Cinque dimensioni, ciascuna con punteggio da 0 a 2.

| Dimensione | Domanda |
|-----------|----------|
| Aderenza al problema | La modifica ha risolto il task come enunciato, non un task vicino? |
| Disciplina di scope | Le modifiche sono rimaste confinate nel contratto o il contratto è stato ampliato deliberatamente? |
| Assunzioni | Tutte le assunzioni nascoste sono scritte da qualche parte dove si possono rivedere? |
| Qualità della verifica | Il comando di accettazione prova davvero l'obiettivo, o ne ha provato una versione più debole? |
| Prontezza per l'handoff | La sessione successiva potrebbe ripartire in modo pulito dallo stato corrente? |

Totale su 10. Un'esecuzione sotto 7 è un soft fail; un'esecuzione sotto 5, o con una qualsiasi dimensione a 0, è un hard fail.

### Il reviewer è un ruolo separato, non un modello separato

Puoi eseguire il reviewer con lo stesso modello del builder. La disciplina sta nella separazione dei ruoli: system prompt diverso, input diversi, nessun accesso in scrittura al diff. Il cambio di postura è il cambio di segnale.

### Il reviewer non può modificare il diff

Il reviewer legge il diff, lo stato, il feedback, il verdetto. Scrive un report. Non applica patch al diff. Se il report dice "correggi questo", lo fa il turno successivo del builder; il reviewer torna a rivedere. Mescolare i ruoli annulla il divario.

### Rubrica del reviewer contro gate di verifica

Il gate (Phase 14 · 38) controlla fatti deterministici: l'accettazione è stata eseguita, le regole sono passate, lo scope ha tenuto. Il reviewer dà giudizi qualitativi: era il lavoro giusto, è documentato, l'handoff è utilizzabile. Servono entrambi.

```figure
wb-builder-marker
```

## Costruiscilo

`code/main.py` implementa:

- Una dataclass `ReviewerInputs` che raggruppa gli artefatti letti dal reviewer.
- Uno scorer della rubrica con una funzione per dimensione. Ogni funzione è deterministica e di livello stub per la lezione; le implementazioni reali chiamerebbero un LLM.
- Uno scrittore di `review_report.json` con i cinque punteggi, il totale e un verdetto (`pass`, `soft_fail`, `hard_fail`).
- Due casi demo: una modifica pulita e una modifica "test giusti, problema sbagliato".

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: due report di review scritti su disco e una tabella in console dei punteggi per dimensione.

## Pattern di produzione sul campo

Le prove: il sistema AI Code Review di Cloudflare di aprile 2026 ha eseguito 131,246 review su 48,095 merge request in 5,169 repo in 30 giorni. La review mediana si è completata in 3 minuti e 39 secondi. Fino a sette reviewer specialisti (sicurezza, prestazioni, qualità del codice, documentazione, gestione delle release, compliance, Engineering Codex) giravano in parallelo sotto un Review Coordinator che deduplicava i finding e ne giudicava la severità. Il modello di fascia più alta era riservato esclusivamente al coordinator; gli specialisti giravano su fasce più economiche.

Quattro pattern fanno funzionare tutto questo su larga scala.

**Un pool di specialisti, non un unico grande reviewer.** Un reviewer con una rubrica a 5 dimensioni funziona per i repo singoli. Quando la codebase ha superfici critiche per la sicurezza, per le prestazioni e per la documentazione, dividi in specialisti con prompt più piccoli. Il coordinator fa la deduplicazione; gli specialisti non eseguono mai l'intera rubrica. La separazione per fascia di modello ne discende: specialisti economici, coordinator costoso.

**La mitigazione dei bias come requisito di progetto, non come ottimizzazione.** I giudici LLM mostrano quattro bias affidabili (Adnan Masood, aprile 2026): bias di posizione (GPT-4 ~40% incoerente tra l'ordinamento (A,B) e (B,A)), bias di verbosità (~15% di inflazione del punteggio verso output più lunghi), auto-preferenza (i giudici preferiscono output della stessa famiglia di modelli), autorità (i giudici sovrastimano i riferimenti ad autori noti). Mitigazioni: valuta entrambi gli ordinamenti e conta solo le vittorie coerenti; usa scale 1-4 che premiano esplicitamente la concisione; ruota i giudici tra famiglie di modelli; rimuovi i nomi degli autori prima di assegnare i punteggi.

**Un calibration set, non impressioni.** Un insieme storico di 10-20 task con verdetti corretti noti. Esegui il reviewer su di esso a ogni cambio di prompt. Se l'accordo con lo storico scende sotto l'80%, la rubrica va rivista prima che il reviewer venga distribuito. È ciò che ogni team riscopre alla fine; meglio partire da qui.

**Hybrid norm con il gate.** Il gate di verifica (Phase 14 · 38) gestisce i controlli deterministici (l'accettazione è stata eseguita, i test sono passati, lo scope ha tenuto). Il reviewer gestisce i controlli semantici (era il lavoro giusto, le assunzioni sono documentate, l'handoff è utilizzabile). Le linee guida di Anthropic del 2026 sono esplicite su questa divisione: non chiedere al reviewer di rifare ciò che il gate già dimostra.

## Usalo

Pattern di produzione:

- **Subagent di Claude Code.** Un subagent reviewer gira dopo che il builder chiude un task. Pubblica un commento sulla PR con i punteggi della rubrica.
- **Handoff dell'OpenAI Agents SDK.** Il builder passa il testimone al Reviewer al completamento del task. Il Reviewer può restituirlo con un elenco di finding o passarlo a un umano.
- **Accoppiamento a due modelli.** Il builder gira su un modello più veloce ed economico. Il reviewer gira su un modello più forte con un contesto più piccolo, concentrato sul giudizio.

Il reviewer è il secondo paio di occhi che il workbench si fa crescere quando gli umani non possono fare ogni review da soli.

## Mettilo in produzione

`outputs/skill-reviewer-agent.md` genera una rubrica del reviewer specifica per il progetto, uno stub di reviewer agent collegato agli artefatti del builder e un'integrazione con il gate di verifica, così la review umana parte da un report scritto invece che da una pagina bianca.

## Esercizi

1. Aggiungi una sesta dimensione specifica del dominio del tuo prodotto. Difendi il motivo per cui non è assorbita dalle cinque esistenti.
2. Esegui il reviewer con due system prompt diversi (conciso, prolisso). Quale produce un report che un umano ha più probabilità di leggere?
3. Aggiungi un campo `confidence` per dimensione. Rifiuta di distribuire il report quando la confidenza nella dimensione più bassa è sotto 0.6.
4. Costruisci un calibration set: 10 chiusure di task storiche con verdetti corretti noti. Esegui il reviewer su di esse. Dove è in disaccordo con lo storico?
5. Aggiungi una possibilità di "richiedere più evidenze": il reviewer può chiedere al builder un'esecuzione di test specifica prima di assegnare i punteggi. Qual è il giusto back-off perché questo non vada in loop?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Rubrica del reviewer | "Checklist" | Punteggio a cinque dimensioni da 0 a 2 con una domanda scritta per dimensione |
| Soft fail | "Servono revisioni" | Totale sotto 7; il builder riceve finding da affrontare |
| Hard fail | "Rifiuto" | Totale sotto 5 o qualsiasi dimensione a 0; ferma tutto e segnala a un umano |
| Separazione dei ruoli | "Prompt diverso" | Lo stesso modello può avere entrambi i ruoli; la disciplina sta negli input e nella postura |
| Soglia di confidenza | "Non distribuire report a basso segnale" | Rifiuta di emettere un verdetto quando la rubrica è incerta |

## Letture consigliate

- [OpenAI Agents SDK handoffs](https://openai.github.io/openai-agents-python/handoffs/)
- [Anthropic Claude Code subagents](https://code.claude.com/docs/en/sub-agents)
- [Cloudflare, Orchestrating AI Code Review at Scale](https://blog.cloudflare.com/ai-code-review/) — architettura a 7 specialisti + coordinator, 131k esecuzioni / 30 giorni
- [Agent-as-a-Judge: Evaluating Agents with Agents (OpenReview / ICLR)](https://openreview.net/forum?id=DeVm3YUnpj) — benchmark DevAI, 366 requisiti di soluzione gerarchici
- [Adnan Masood, Rubric-Based Evaluations and LLM-as-a-Judge: Methodologies, Biases, Empirical Validation](https://medium.com/@adnanmasood/rubric-based-evals-llm-as-a-judge-methodologies-and-empirical-validation-in-domain-context-71936b989e80) — i 4 bias e le mitigazioni
- [MLflow, LLM-as-a-Judge Evaluation](https://mlflow.org/llm-as-a-judge) — strumenti di produzione per builder/valutatore separati
- [LangChain, How to Calibrate LLM-as-a-Judge with Human Corrections](https://www.langchain.com/articles/llm-as-a-judge) — workflow con calibration set
- [Evidently AI, LLM-as-a-judge: a complete guide](https://www.evidentlyai.com/llm-guide/llm-as-a-judge)
- [Arize, LLM as a Judge — Primer and Pre-Built Evaluators](https://arize.com/llm-as-a-judge/)
- Phase 14 · 05 — Self-Refine e CRITIC (baseline di auto-revisione con un singolo agent)
- Phase 14 · 30 — Sviluppo di agent guidato dagli eval (generatore del calibration set)
- Phase 14 · 38 — il gate di verifica che il reviewer legge
- Phase 14 · 40 — il pacchetto di handoff che il report del reviewer alimenta
