# OpenAI Agents SDK: handoff, guardrail, tracing

> OpenAI Agents SDK è il framework multi-agent leggero costruito sulla Responses API. Cinque primitive: Agent, Handoff, Guardrail, Session, Tracing. Gli handoff sono strumenti chiamati `transfer_to_<agent>`. I guardrail scattano su input o output. Il tracing è attivo di default.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 06 (Tool Use)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Nominare le cinque primitive di OpenAI Agents SDK.
- Spiegare gli handoff: perché sono modellati come strumenti, quale forma di nome vede il modello e come si trasferisce il contesto.
- Distinguere guardrail di input, di output e di strumento; spiegare `run_in_parallel` rispetto alla modalità bloccante.
- Implementare un runtime con la sola stdlib con handoff + guardrail + tracing in stile span.

## Il problema

Gli agent che non sanno delegare in modo pulito finiscono per infilare tutto in un unico prompt. Gli agent senza guardrail rilasciano PII, output che viola le policy, oppure girano in loop all'infinito. L'SDK di OpenAI codifica le tre primitive che rendono gestibile il lavoro multi-agent.

## Il concetto

### Cinque primitive

1. **Agent.** LLM + istruzioni + strumenti + handoff.
2. **Handoff.** Delega a un altro agent. Al modello viene rappresentato come uno strumento chiamato `transfer_to_<agent_name>`.
3. **Guardrail.** Validazione sull'input (solo il primo agent), sull'output (solo l'ultimo agent) o sull'invocazione di uno strumento (per ogni function tool).
4. **Session.** Cronologia della conversazione automatica tra i turni.
5. **Tracing.** Span integrati per generazioni LLM, tool call, handoff, guardrail.

### Handoff come strumenti

Il modello vede `transfer_to_billing_agent` nella sua lista di strumenti. Chiamarlo segnala al runtime di:

1. Copiare il contesto della conversazione (o comprimerlo tramite la beta `nest_handoff_history`).
2. Inizializzare l'agent di destinazione con le sue istruzioni.
3. Proseguire l'esecuzione con l'agent di destinazione.

È il pattern supervisor (Lezione 13 / Lezione 28) reso prodotto.

### Guardrail

Tre varianti:

- **Guardrail di input.** Girano sull'input del primo agent. Rifiutano richieste non sicure o fuori ambito prima di qualsiasi chiamata LLM.
- **Guardrail di output.** Girano sull'output dell'ultimo agent. Intercettano fughe di PII, violazioni di policy, risposte malformate.
- **Guardrail di strumento.** Girano per ogni function tool. Validano gli argomenti, controllano i permessi, tracciano l'esecuzione per audit.

Modalità:

- **Parallel** (predefinita). L'LLM del guardrail gira insieme all'LLM principale. Latenza di coda più bassa. Se il guardrail scatta, il lavoro dell'LLM principale viene scartato (spreco di token).
- **Blocking** (`run_in_parallel=False`). L'LLM del guardrail gira per primo. Se scatta, nessun token viene sprecato sulla chiamata principale.

I tripwire sollevano `InputGuardrailTripwireTriggered` / `OutputGuardrailTripwireTriggered`.

### Tracing

Attivo di default. Ogni generazione LLM, tool call, handoff e guardrail emette uno span. `OPENAI_AGENTS_DISABLE_TRACING=1` lo disattiva. `add_trace_processor(processor)` inoltra gli span al tuo backend oltre a quello di OpenAI.

### Session

`Session` salva la cronologia della conversazione in un backend (SQLite, Redis, personalizzato). `Runner.run(agent, input, session=session)` carica e accoda in automatico.

### Dove questo pattern va storto

- **Deriva degli handoff.** L'Agent A passa all'Agent B che ripassa all'Agent A. Aggiungi un contatore di salti.
- **Bypass dei guardrail.** I guardrail di strumento scattano solo sui function tool; gli strumenti integrati (lettore di file, web fetch) richiedono una policy separata.
- **Troppo tracing.** Contenuti sensibili negli span. Abbina le regole di cattura dei contenuti di OTel GenAI (Lezione 23) — salva all'esterno, riferisci per ID.

```figure
ae-agent-handoff
```

## Costruiscilo

`code/main.py` implementa la forma dell'SDK con la sola stdlib:

- `Agent`, `FunctionTool`, `Handoff` (come function tool con semantica di trasferimento).
- `Runner` con guardrail di input/output/strumento, dispatch degli handoff e contatore di salti.
- Un semplice emettitore di span per mostrare la forma della traccia.
- Un agent di triage che passa a billing o support in base alla richiesta dell'utente; il guardrail scatta su un input.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra due handoff riusciti, uno scatto di un guardrail di input e un albero di span che rispecchia ciò che emette il vero SDK.

## Usalo

- **OpenAI Agents SDK** per prodotti OpenAI-first.
- **Claude Agent SDK** (Lezione 17) per prodotti Claude-first.
- **LangGraph** (Lezione 13) quando vuoi stato esplicito e ripresa durevole.
- **Personalizzato** quando ti serve un controllo esatto (voce, multi-provider, deployment federati).

## Mettilo in produzione

`outputs/skill-agents-sdk-scaffold.md` prepara uno scheletro di app Agents SDK con un agent di triage, handoff, guardrail di input/output/strumento, session store e un trace processor.

## Esercizi

1. Aggiungi un contatore di salti per gli handoff: rifiuta dopo N trasferimenti. Traccia il comportamento.
2. Implementa `nest_handoff_history` come opzione — comprimi i messaggi precedenti in un unico riepilogo prima di trasferire.
3. Scrivi un guardrail di output bloccante. Confronta la latenza sui prompt che lo farebbero scattare con quella dei prompt che passano.
4. Collega `add_trace_processor` a un logger JSON. Quale forma emette per ogni span?
5. Leggi la documentazione dell'SDK. Porta il tuo toy stdlib su `openai-agents-python`. Cosa hai modellato male?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Agent | "LLM + istruzioni" | Tipo Agent nell'SDK; possiede strumenti e handoff |
| Handoff | "Trasferimento" | Strumento che il modello chiama per delegare a un altro agent |
| Guardrail | "Controllo di policy" | Validazione su input / output / invocazione di strumento |
| Tripwire | "Scatto del guardrail" | Eccezione sollevata quando il guardrail rifiuta |
| Session | "Archivio della cronologia" | Memoria della conversazione persistita tra le esecuzioni |
| Tracing | "Span" | Osservabilità integrata su LLM + strumento + handoff + guardrail |
| Blocking guardrail | "Controllo sequenziale" | Il guardrail gira per primo; nessuno spreco di token se scatta |
| Parallel guardrail | "Controllo concorrente" | Il guardrail gira in parallelo; latenza più bassa, spreca token se scatta |

## Letture consigliate

- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) — primitive, handoff, guardrail, tracing
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview) — controparte in versione Claude
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — quando ricorrere agli handoff, se serve
- [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — lo standard a cui si mappano gli span dell'Agents SDK
