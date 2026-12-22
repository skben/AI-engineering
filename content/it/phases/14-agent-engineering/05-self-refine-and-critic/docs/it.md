# Self-Refine e CRITIC: miglioramento iterativo dell'output

> Self-Refine (Madaan et al., 2023) usa un solo LLM in tre ruoli (generare, dare feedback, raffinare) in un loop. Guadagno medio: +20 assoluti su 7 task. CRITIC (Gou et al., 2023) irrobustisce il passo di feedback instradando la verifica attraverso strumenti esterni. Nel 2026 questo pattern è presente in ogni framework come "evaluator-optimizer" (Anthropic) o come loop di guardrail (OpenAI Agents SDK).

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 03 (Reflexion)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Enunciare i tre prompt di Self-Refine (generate, feedback, refine) e spiegare perché la cronologia conta per il prompt di raffinamento.
- Spiegare l'intuizione cruciale di CRITIC: gli LLM sono inaffidabili nell'auto-verifica senza un ancoraggio esterno.
- Implementare con la sola libreria standard un loop Self-Refine con cronologia e un verificatore esterno opzionale.
- Associare questo pattern al workflow "evaluator-optimizer" di Anthropic e ai guardrail di output di OpenAI Agents SDK.

## Il problema

Un agent produce una risposta quasi giusta. Magari una riga di codice ha un errore di sintassi. Magari un riepilogo è troppo lungo. Magari un piano non considera un caso limite. Quello che vuoi è che l'agent critichi il proprio output e poi lo corregga.

Self-Refine mostra che questo funziona con un solo modello, senza dati di addestramento e senza RL. Ma c'è un inconveniente: gli LLM sono scarsi nell'auto-verifica sui fatti difficili. CRITIC indica la correzione: instradare il passo di verifica attraverso strumenti esterni (ricerca, interprete di codice, calcolatrice, test runner).

Insieme, questi due paper definiscono il default del 2026 per il miglioramento iterativo: genera, verifica (esternamente quando possibile), raffina, fermati quando il verificatore passa.

## Il concetto

### Self-Refine (Madaan et al., NeurIPS 2023)

Un LLM, tre ruoli:

```
generate(task)            -> output_0
feedback(task, output_0)  -> critique_0
refine(task, output_0, critique_0, history) -> output_1
feedback(task, output_1)  -> critique_1
refine(task, output_1, critique_1, history) -> output_2
...
stop when feedback says "no issues" or budget exhausted.
```

Dettaglio chiave: `refine` vede l'intera cronologia (tutti gli output e le critiche precedenti), così non ripete gli errori. Il paper lo verifica con un'ablazione: eliminando la cronologia la qualità cala nettamente.

Risultato principale: +20 di miglioramento assoluto in media su 7 task (matematica, codice, acronimi, dialogo), compreso GPT-4. Nessun addestramento, nessuno strumento esterno, un solo modello.

### CRITIC (Gou et al., arXiv:2305.11738, v4 feb 2024)

La debolezza di Self-Refine: il passo di feedback è un LLM che valuta se stesso. Per le affermazioni fattuali questo è inaffidabile (un'allucinazione spesso appare convincente al modello che l'ha prodotta). CRITIC sostituisce `feedback(task, output)` con `verify(task, output, tools)` dove `tools` include:

- Un motore di ricerca per le affermazioni fattuali.
- Un interprete di codice per la correttezza del codice.
- Una calcolatrice per l'aritmetica.
- Verificatori specifici del dominio (unit test, type checker, linter).

Il verificatore produce una critica strutturata ancorata ai risultati degli strumenti. Il raffinatore poi si condiziona su questa critica.

Risultato principale: CRITIC supera Self-Refine sui task fattuali perché la critica è ancorata. Sui task senza verificatori esterni (scrittura creativa, formattazione), CRITIC si riduce a Self-Refine.

### La condizione di arresto

Due forme comuni:

1. **Il verificatore passa.** Un test esterno restituisce successo. Preferibile quando disponibile (unit test, type checker, asserzione di guardrail).
2. **Nessun feedback emesso.** Il modello dice "l'output va bene". Più economico ma inaffidabile; abbinalo a un limite massimo di iterazioni.

Default del 2026: combinarle. "Fermati se il verificatore passa OPPURE il modello dice che va bene E le iterazioni >= 2 OPPURE le iterazioni >= max_iterations."

### Evaluator-Optimizer (Anthropic, 2024)

Il post di Anthropic di dicembre 2024 lo indica come uno dei cinque pattern di workflow. Due ruoli:

- Evaluator: valuta l'output e produce una critica.
- Optimizer: rivede l'output data la critica.

Si ripete finché l'evaluator non passa. È Self-Refine/CRITIC nell'inquadramento di Anthropic. Il dettaglio ingegneristico critico che Anthropic aggiunge: i prompt di evaluator e optimizer dovrebbero essere sostanzialmente diversi, così il modello non si limita ad approvare a timbro.

### Guardrail di output di OpenAI Agents SDK

OpenAI Agents SDK include questo pattern come "output guardrails". Un guardrail è un validatore che gira sull'output finale di un agent. Se il guardrail scatta (solleva `OutputGuardrailTripwireTriggered`), l'output viene rifiutato e l'agent può riprovare. I guardrail possono chiamare strumenti (in stile CRITIC) o essere funzioni pure (in stile Self-Refine).

### Trappole del 2026

- **Loop a timbro.** Lo stesso modello che genera e critica con lo stesso stile di prompt converge su "a me sembra a posto". Usa prompt strutturalmente diversi, oppure un modello più piccolo ed economico per la critica.
- **Iper-raffinamento.** Ogni passaggio di raffinamento aggiunge latenza e token. Prevedi 1-3 passaggi; oltre, passa alla revisione umana.
- **CRITIC su task banali.** Se non c'è un verificatore esterno, CRITIC degenera in Self-Refine; non pagare la latenza per un verificatore fittizio.

```figure
self-refine
```

## Costruiscilo

`code/main.py` implementa Self-Refine e CRITIC su un task giocattolo: produrre un breve elenco puntato dato un argomento. Il verificatore controlla il formato (3 punti, ciascuno sotto i 60 caratteri). CRITIC aggiunge un "verificatore di fatti" esterno che penalizza le allucinazioni note.

Componenti:

- `generate`: produttore a script.
- `feedback`: auto-critica in stile LLM.
- `verify_external`: verificatore ancorato in stile CRITIC.
- `refine`: riscrive l'output data la cronologia.
- Condizione di arresto: il verificatore passa oppure al massimo 4 iterazioni.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Confronta le esecuzioni di Self-Refine e CRITIC. CRITIC individua un errore fattuale che Self-Refine ha mancato, perché il verificatore esterno ha un ancoraggio che l'auto-critico non ha.

## Usalo

L'evaluator-optimizer di Anthropic è questo pattern in linguaggio amico di Claude. I guardrail di output di OpenAI Agents SDK hanno la forma di CRITIC (i guardrail possono chiamare strumenti). LangGraph include un nodo di riflessione che si legge come Self-Refine. Gemini 2.5 Computer Use di Google aggiunge un valutatore di sicurezza per passo che è una variante di CRITIC: ogni azione viene verificata prima del commit.

## Mettilo in produzione

`outputs/skill-refine-loop.md` configura un loop evaluator-optimizer data la forma del task, la disponibilità di un verificatore e il budget di iterazioni. Emette i prompt per generatore, evaluator/verificatore e optimizer, più una policy di arresto.

## Esercizi

1. Esegui il giocattolo con max_iterations=1. CRITIC aiuta ancora?
2. Sostituisci il verificatore esterno con uno rumoroso (30% di falsi positivi casuali). Che cosa fa il loop? Questa è la realtà del 2026 di buona parte degli stack di guardrail.
3. Implementa una variante "generatore-critico su modelli diversi": il modello grande genera, quello piccolo critica. Batte lo stesso modello?
4. Leggi la Sezione 3 di CRITIC (arXiv:2305.11738 v4). Nomina le tre categorie di strumenti di verifica e fai un esempio per ciascuna.
5. Associa gli `output_guardrails` di OpenAI Agents SDK al ruolo di verificatore di CRITIC. Che cosa sbaglia l'SDK e che cosa fa bene?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Self-Refine | "LLM che si corregge da solo" | Loop generate -> feedback -> refine in un solo modello, con cronologia |
| CRITIC | "Verifica ancorata agli strumenti" | Sostituire il feedback con un verificatore esterno (ricerca, codice, calcolo, test) |
| Evaluator-Optimizer | "Pattern di workflow di Anthropic" | Due ruoli (l'evaluator valuta, l'optimizer rivede) ripetuti fino alla convergenza |
| Output guardrail | "Controllo a posteriori" | Validatore di OpenAI Agents SDK che gira dopo che un agent ha prodotto l'output |
| Verify step | "Fase di critica" | La decisione portante: ancorata o auto-valutata |
| Refine history | "Ciò che il modello ha già provato" | Output + critiche precedenti anteposti al prompt di refine; se li togli la qualità crolla |
| Rubber-stamp loop | "Fallimento da auto-accordo" | La critica con lo stesso prompt restituisce "va bene"; si corregge con prompt strutturalmente diversi |
| Stop condition | "Test di convergenza" | Il verificatore passa OPPURE nessun feedback E limite di iterazioni; mai una condizione sola |

## Letture consigliate

- [Madaan et al., Self-Refine (arXiv:2303.17651)](https://arxiv.org/abs/2303.17651): il paper canonico
- [Gou et al., CRITIC (arXiv:2305.11738)](https://arxiv.org/abs/2305.11738): verifica ancorata agli strumenti
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents): pattern di workflow evaluator-optimizer
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/): guardrail di output come verificatori in forma CRITIC
