# Uso degli strumenti e function calling

> Toolformer (Schick et al., 2023) ha dato il via all'annotazione autosupervisionata degli strumenti. Il Berkeley Function Calling Leaderboard V4 (Patil et al., 2025) fissa l'asticella del 2026: 40% agentic, 30% multi-turn, 10% live, 10% non-live, 10% hallucination. Il single-turn è risolto. La memoria, il processo decisionale dinamico e le catene di strumenti a lungo orizzonte no.

**Type:** Build
**Languages:** Python (stdlib)
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 13 · 01 (Function Calling Deep Dive)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare il segnale di addestramento autosupervisionato di Toolformer: tenere le annotazioni degli strumenti solo quando l'esecuzione riduce la loss sul token successivo.
- Nominare le cinque categorie di valutazione di BFCL V4 e cosa misura ciascuna.
- Implementare un registro di strumenti in stdlib con validazione dello schema, coercizione degli argomenti e sandboxing dell'esecuzione.
- Diagnosticare i tre problemi aperti del 2026: concatenazione di strumenti a lungo orizzonte, processo decisionale dinamico e memoria.

## Il problema

Il primo uso degli strumenti si chiedeva: il modello sa prevedere una chiamata di funzione corretta? L'uso moderno si chiede: il modello sa concatenare strumenti su 40 passi, con memoria, con osservabilità parziale, con recupero dai fallimenti degli strumenti, senza allucinare strumenti che non esistono?

Toolformer ha stabilito il riferimento di base: i modelli possono imparare quando chiamare gli strumenti con l'autosupervisione. BFCL V4 definisce l'obiettivo di valutazione del 2026. Il divario tra i due è lo spazio in cui vivono gli agent in produzione.

## Il concetto

### Toolformer (Schick et al., NeurIPS 2023)

L'idea: lascia che il modello annoti il proprio corpus di pretraining con chiamate API candidate. Per ogni candidata, eseguila. Tieni l'annotazione solo se includere il risultato dello strumento riduce la loss sul token successivo. Fai il fine-tuning sul corpus filtrato.

Strumenti coperti: calcolatrice, sistema di QA, motori di ricerca, traduttore, calendario. Il segnale di autosupervisione riguarda solo se lo strumento aiuta a prevedere il testo, senza etichette umane.

Risultato sulla scala: l'uso degli strumenti emerge con la scala. I modelli più piccoli peggiorano con le annotazioni degli strumenti; quelli più grandi ne traggono vantaggio. Ecco perché i modelli di frontiera del 2026 hanno l'uso degli strumenti ben radicato, mentre la maggior parte dei modelli da 7B ha bisogno di un fine-tuning esplicito sull'uso degli strumenti per essere affidabile.

### Berkeley Function Calling Leaderboard V4 (Patil et al., ICML 2025)

BFCL è la valutazione de facto del 2026. Composizione della V4:

- **Agentic (40%)**: traiettorie complete dell'agent, con memoria, multi-turn e decisioni dinamiche.
- **Multi-Turn (30%)**: conversazioni interattive con catene di strumenti.
- **Live (10%)**: prompt reali inviati dagli utenti (distribuzione più difficile).
- **Non-Live (10%)**: casi di test sintetici.
- **Hallucination (10%)**: rilevare quando non va chiamato alcuno strumento.

La V3 ha introdotto la valutazione basata sullo stato: dopo una sequenza di strumenti, si controlla lo stato effettivo dell'API (per esempio "il file è stato creato?") invece di confrontare l'AST delle chiamate agli strumenti. La V4 ha aggiunto le categorie di ricerca web, memoria e sensibilità al formato.

Risultato chiave del 2026: il function calling single-turn è quasi risolto. I fallimenti si concentrano nella memoria (portare il contesto attraverso i turni), nel processo decisionale dinamico (scegliere gli strumenti in base ai risultati precedenti), nelle catene a lungo orizzonte (deriva dopo 20+ passi) e nel rilevamento delle allucinazioni (rifiutarsi di chiamare quando nessuno strumento è adatto).

### Schema dello strumento

Ogni provider ha uno schema. Differiscono nei dettagli ma condividono la stessa forma:

```
name: string
description: string (what it does, when to use it)
input_schema: JSON Schema (properties, required, types, enums)
```

Anthropic usa direttamente `input_schema`. OpenAI usa `function.parameters`. Entrambi accettano JSON Schema. Le descrizioni sono portanti: il modello le legge per scegliere lo strumento giusto. Le descrizioni scadenti degli strumenti sono la causa radice n. 1 dei fallimenti per strumento sbagliato.

### Validazione degli argomenti

Non fidarti di nessuna chiamata a strumento. Valida:

1. **Coercizione dei tipi.** Il modello può restituire la stringa "5" dove lo schema dice int. Forza il tipo se non è ambiguo; rifiuta se lo è.
2. **Validazione degli enum.** Se lo schema dice `status in {"open", "closed"}` e il modello emette `"in_progress"`, rifiuta con un errore descrittivo.
3. **Campi obbligatori.** Un campo obbligatorio mancante -> un'osservazione di errore immediata restituita al modello, non un crash.
4. **Validazione del formato.** Date, email, URL: valida con parser concreti, non con regex.

Ogni fallimento di validazione dovrebbe restituire un'osservazione strutturata, in modo che il modello possa riprovare con la forma corretta.

### Chiamate parallele agli strumenti

I provider moderni supportano le chiamate parallele agli strumenti in un solo turno dell'assistente. Il ciclo:

1. Il modello emette 3 chiamate a strumenti con `tool_use_id` distinti.
2. Il runtime le esegue (in parallelo se indipendenti).
3. Ogni risultato torna indietro come blocco `tool_result` correlato tramite `tool_use_id`.

Regola di ingegneria: tratta gli ID di correlazione come portanti. Scambiali e otterrai l'instradamento dello strumento sbagliato verso il risultato sbagliato.

### Sandboxing

L'esecuzione dello strumento è il confine della sandbox. Vedi Phase 13 · 26 per i dettagli. Versione breve: ogni strumento dovrebbe specificare superficie di lettura/scrittura, accesso alla rete, timeout, limite di memoria. Un generico `run_shell(cmd)` è un campanello d'allarme; uno specifico `git_status()` è più sicuro.

```figure
tool-routing
```

## Costruiscilo

`code/main.py` implementa un registro di strumenti in forma da produzione:

- Validatore di un sottoinsieme di JSON Schema (solo stdlib).
- Registrazione degli strumenti con descrizione, schema di input, timeout ed executor.
- Coercizione degli argomenti e validazione degli enum.
- Dispatch parallelo degli strumenti con ID di correlazione.
- Osservazioni di errore come stringhe strutturate.

Eseguilo:

```
python3 code/main.py
```

La traccia mostra un mini agent che chiama tre strumenti in un turno, con una chiamata deliberatamente malformata che viene rifiutata con un errore descrittivo su cui il modello può agire.

## Usalo

Ogni provider ha il proprio schema degli strumenti: Anthropic, OpenAI, Gemini, Bedrock. Usa un livello di traduzione (OpenAI Agents SDK, Vercel AI SDK, adattatore di strumenti di LangChain) se ti serve il multi-provider. BFCL è il benchmark di riferimento: eseguilo sul tuo agent prima del rilascio se l'uso degli strumenti è centrale per il prodotto.

## Mettilo in produzione

`outputs/skill-tool-registry.md` genera un catalogo di strumenti, lo schema e un registro per un dato dominio di compiti. Include controlli sulla qualità delle descrizioni (la descrizione di ogni strumento dice al modello quando usarlo?).

## Esercizi

1. Aggiungi uno strumento "no-op" che permette al modello di rifiutare esplicitamente di usare qualsiasi altro strumento. Misuralo su un test di hallucination in stile BFCL.
2. Implementa la coercizione degli argomenti per int-come-stringa e float-come-stringa. Dove la coercizione inizia a nascondere bug reali?
3. Aggiungi un timeout per strumento e un circuit breaker (rifiuta lo strumento per 60s dopo 3 fallimenti consecutivi). Cosa cambia nel modo in cui il modello si riprende?
4. Leggi la descrizione di BFCL V4. Scegli una categoria (per esempio "multi-turn") ed esegui 10 prompt di esempio attraverso il tuo agent. Riporta il tasso di successo.
5. Porta il validatore stdlib su Pydantic o Zod. Cosa hanno intercettato Pydantic/Zod che il giocattolo ha mancato?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Function calling | "Uso degli strumenti" | Invocazione di strumenti con output strutturato e schema validato |
| Toolformer | "Annotazione autosupervisionata degli strumenti" | Schick 2023: tieni le chiamate agli strumenti i cui risultati riducono la loss sul token successivo |
| BFCL | "Berkeley Function Calling Leaderboard" | Benchmark del 2026: 40% agentic, 30% multi-turn, 10% live, 10% non-live, 10% hallucination |
| Tool schema | "Firma di funzione per il modello" | name, description, JSON Schema degli argomenti |
| tool_use_id | "ID di correlazione" | Lega una chiamata a strumento al suo risultato; essenziale per il dispatch parallelo |
| Hallucination detection | "Sapere quando non chiamare" | Categoria V4: rifiutarsi di chiamare quando nessuno strumento è adatto |
| Argument coercion | "Riparazione stringa-in-int" | Correzioni mirate per disallineamenti di schema prevedibili; rifiuta se ambiguo |
| Sandboxing | "Confine di esecuzione dello strumento" | Superficie di lettura/scrittura, rete, timeout e limite di memoria per strumento |

## Letture consigliate

- [Schick et al., Toolformer (arXiv:2302.04761)](https://arxiv.org/abs/2302.04761) — annotazione autosupervisionata degli strumenti
- [Berkeley Function Calling Leaderboard (V4)](https://gorilla.cs.berkeley.edu/leaderboard.html) — benchmark di valutazione del 2026
- [Anthropic, Tool use documentation](https://platform.claude.com/docs/en/agent-sdk/overview) — schema degli strumenti in produzione nel Claude Agent SDK
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) — tipo di strumento a funzione e Guardrails
