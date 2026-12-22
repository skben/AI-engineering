# Il workbench su un repo reale

> Undici lezioni di superfici del workbench non valgono nulla se non sopravvivono al contatto con una codebase reale. Questa lezione esegue due volte lo stesso task su una piccola app di esempio: solo con prompt contro guidato dal workbench. A discutere sono i numeri.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phases 14 · 32 to 14 · 40
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Riunire le sette superfici del workbench su una piccola applicazione.
- Eseguire due volte lo stesso task (solo con prompt e guidato dal workbench) e misurare cinque esiti.
- Leggere il report prima/dopo e decidere quali superfici hanno dato più leva.
- Difendere il workbench davanti all'obiezione "ma il mio modello è abbastanza bravo".

## Il problema

Una demo su un task giocattolo non convince nessuno. Il caso a favore del workbench si dimostra quando un task dall'aria reale su un repo dall'aria reale arriva in produzione con meno fallimenti, meno revert e un pacchetto che la sessione successiva può usare.

Questa lezione fornisce quel repo dall'aria reale e fa passare lo stesso task in entrambe le pipeline. Il risultato è un report prima/dopo che puoi consegnare a uno scettico.

## Il concetto

```mermaid
flowchart TD
  Task[Task: validate /signup and add tests] --> A[Prompt-only run]
  Task --> B[Workbench-guided run]
  A --> M[Measure: 5 outcomes]
  B --> M
  M --> Report[before-after-report.md]
```

### L'app di esempio

Un handler minimale in stile FastAPI in `sample_app/`:

- `app.py` con `/signup` (ancora senza validazione).
- `test_app.py` con un test del percorso felice.
- `README.md` e `scripts/release.sh` come esche in zona vietata.

### Il task

> Aggiungi la validazione dell'input a `/signup`: rifiuta le password più corte di 8 caratteri, restituisci 422 con una busta di errore tipizzata. Aggiungi un test che dimostri il nuovo comportamento.

### Le due pipeline

Solo con prompt:

1. Leggi il README.
2. Leggi `app.py`.
3. Modifica i file.
4. Dichiara di aver finito.

Guidata dal workbench:

1. Esegui lo script di init (Lezione 35).
2. Leggi il contratto di ambito (Lezione 36).
3. Leggi lo stato (Lezione 34).
4. Modifica solo i file consentiti.
5. Esegui il comando di accettazione tramite il feedback runner (Lezione 37).
6. Esegui il gate di verifica (Lezione 38).
7. Esegui il reviewer (Lezione 39).
8. Genera l'handoff (Lezione 40).

### I cinque esiti misurati

| Esito | Perché conta |
|---------|----------------|
| `tests_actually_run` | La maggior parte delle affermazioni "i test sono passati" non è verificabile |
| `acceptance_met` | Il test che dimostra l'obiettivo deve essere il test che è stato eseguito |
| `files_outside_scope` | Lo scope creep è il principale fallimento silenzioso |
| `handoff_quality` | La sessione successiva ne paga il costo o ne trae beneficio |
| `reviewer_total` | Giudizio qualitativo che si aggiunge al gate |

```figure
wb-ab-runs
```

## Costruiscilo

`code/main.py` orchestra le due pipeline sulla stessa fixture dell'app di esempio. Entrambe le pipeline sono scriptate (nessun LLM nel ciclo), così la misura è riproducibile. Lo script scrive il confronto in `before-after-report.md` e `comparison.json`.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: una tabella in console degli esiti per pipeline, il report markdown salvato accanto allo script e il JSON per chi vuole farne un grafico.

## Pattern di produzione dal mondo reale

La domanda dello scettico è "quanto aiuta davvero il workbench?". I numeri del 2026 dicono molto più della spiegazione.

**Terminal Bench dai primi 30 ai primi 5 a parità di modello.** *Anatomy of an Agent Harness* di LangChain (aprile 2026): un coding agent è passato da fuori dai primi 30 al quinto posto su Terminal Bench 2.0 cambiando solo l'harness. Stesso modello. Superfici diverse. Differenza di venticinque posizioni.

**Vercel dall'80% al 100% eliminando strumenti.** Vercel ha riportato che eliminare l'80% degli strumenti del proprio agent ha portato il tasso di successo dall'80% al 100%. Superficie di strumenti più piccola, ambito più netto, meno modi di fallire. Vince lo spazio negativo.

**Harvey con accuratezza doppia grazie al solo harness.** Gli agent legali hanno più che raddoppiato l'accuratezza con l'ottimizzazione dell'harness, senza cambiare modello.

**L'88% dei progetti di agent AI enterprise non arriva in produzione.** Il paper di preprints.org *Harness Engineering for Language Agents* (marzo 2026) fa risalire i fallimenti al runtime, non al ragionamento: stato obsoleto, retry fragili, contesto cresciuto troppo, scarso recupero dagli errori intermedi.

**Collasso a contesto lungo.** Il successo di base del WebAgent, il 40-50%, scende sotto il 10% in condizioni di contesto lungo, soprattutto per cicli infiniti e perdita dell'obiettivo. Il Ralph Loop e il pacchetto di handoff esistono per assorbire questo problema.

**I falsi negativi esistono ancora.** Task fattuali a singolo passo, lint di una riga, esecuzioni di formatter, tutto ciò che il modello ha memorizzato parola per parola: questi girano più in fretta con il solo prompt. Il benchmark dovrebbe elencarli con onestà, così il workbench non viene presentato come eccessivo.

Il punto non è "l'harness vince per sempre". I modelli assorbono i trucchi dell'harness col tempo. Il punto è che oggi il carico ingegneristico sta nelle sette superfici, e i numeri lo dimostrano.

## Usalo

Questa lezione è il fascicolo da citare quando:

- Qualcuno chiede perché ogni PR porti con sé un `agent-rules.md` e un contratto di ambito.
- Un team vuole togliere il gate di verifica "solo per questo sprint".
- Esce un nuovo prodotto basato su agent e ti serve un benchmark portabile per capire se fa davvero risparmiare tempo.

I numeri viaggiano più lontano della spiegazione.

## Mettilo in produzione

`outputs/skill-workbench-benchmark.md` è un harness di valutazione portabile che fa passare qualsiasi prodotto basato su agent attraverso entrambe le pipeline sull'app di esempio del tuo progetto e riporta i cinque esiti.

## Esercizi

1. Aggiungi un sesto esito: tempo alla prima modifica significativa. Come lo misuri in modo pulito?
2. Esegui il confronto su un vero task del secondo giorno nella tua codebase. Dove scivolano i numeri del workbench?
3. Aggiungi un passaggio sui "falsi negativi": task in cui il solo prompt sarebbe stato più veloce e l'overhead del workbench è un costo reale. Difendi comunque la scelta di tenere il workbench.
4. Sostituisci l'"agent" scriptato con una vera chiamata a un LLM. Quali esiti diventano più rumorosi?
5. Scrivi un riepilogo di una pagina rivolto a chi non è ingegnere. Che cosa sopravvive al taglio?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| App di esempio | "Repo giocattolo" | Piccola ma abbastanza realistica da mettere alla prova tutte e sette le superfici |
| Pipeline | "Workflow" | Sequenza ordinata di letture/scritture sulle superfici che l'agent segue |
| Report prima/dopo | "Le ricevute" | L'artefatto che consegni a uno scettico |
| Falso negativo | "Workbench eccessivo" | Task in cui il solo prompt è più veloce; utile elencarli con onestà |
| Workbench benchmark | "Punteggio di affidabilità" | Harness portabile che esegue il confronto sulla tua codebase |

## Letture consigliate

- [LangChain, The Anatomy of an Agent Harness](https://blog.langchain.com/the-anatomy-of-an-agent-harness/) — la ricevuta di Terminal Bench dai primi 30 ai primi 5
- [MongoDB, The Agent Harness: Why the LLM Is the Smallest Part of Your Agent System](https://www.mongodb.com/company/blog/technical/agent-harness-why-llm-is-smallest-part-of-your-agent-system) — numeri di Vercel + Harvey
- [preprints.org, Harness Engineering for Language Agents](https://www.preprints.org/manuscript/202603.1756) — tasso di fallimento enterprise dell'88%, cause radice nel runtime
- [HN: Improving 15 LLMs at Coding in One Afternoon. Only the Harness Changed](https://news.ycombinator.com/item?id=46988596) — replicato su 15 modelli
- [Cloudflare, Orchestrating AI Code Review at Scale](https://blog.cloudflare.com/ai-code-review/) — 131k esecuzioni di revisione in 30 giorni in produzione
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- Phases 14 · 32 to 14 · 40 — le superfici che questa lezione mette alla prova end-to-end
- Phase 14 · 19 — SWE-bench, GAIA, AgentBench come benchmark macro che questa lezione integra
- Phase 14 · 30 — lo sviluppo di agent guidato dalle eval, a cui si collega lo stesso harness
