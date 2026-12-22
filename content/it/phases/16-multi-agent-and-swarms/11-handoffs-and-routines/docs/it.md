# Handoff e routine — Orchestrazione senza stato

> Swarm di OpenAI (ottobre 2024) ha ridotto l'orchestrazione multi-agent a due primitive: le **routine** (istruzioni + strumenti come prompt di sistema) e gli **handoff** (uno strumento che restituisce un altro Agent). Niente macchina a stati, niente DSL di ramificazione: è l'LLM a instradare, chiamando lo strumento di handoff giusto. L'OpenAI Agents SDK (marzo 2025) è il successore pensato per la produzione. Swarm resta il riferimento concettuale più pulito: l'intero sorgente sta in poche centinaia di righe. Il pattern si è diffuso così in fretta perché la superficie dell'API si riassume in "agent = prompt + strumenti; handoff = funzione che restituisce un agent". Il limite: è senza stato, quindi la memoria è un problema di chi chiama.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model)
**Time:** ~60 minutes

## Problema

Ogni framework multi-agent vuole che tu impari il suo DSL: nodi e archi di LangGraph, crew e task di CrewAI, GroupChat e manager di AutoGen. I DSL sono astrazioni reali, ma fanno sembrare la cosa più pesante di quanto serva.

Swarm spinge nella direzione opposta: usa la capacità di tool calling che il modello ha già. Gli handoff diventano chiamate a strumenti. L'orchestratore è l'agent che in quel momento tiene la conversazione. La macchina a stati è implicita nei prompt di sistema degli agent.

## Concetto

### Due primitive

**Routine.** Un prompt di sistema che definisce il ruolo di un agent e gli strumenti a sua disposizione. Pensala come un insieme di istruzioni circoscritto: "sei un agent di triage; se l'utente chiede dei rimborsi, passalo all'agent dei rimborsi".

**Handoff.** Uno strumento che l'agent può chiamare e che restituisce un nuovo oggetto Agent. Il runtime di Swarm riconosce il valore di ritorno di tipo Agent e cambia l'agent attivo per il turno successivo.

Questa è l'intera astrazione.

```
def transfer_to_refunds():
    return refund_agent  # Swarm sees Agent return → switch active agent

triage_agent = Agent(
    name="triage",
    instructions="Route the user to the right specialist.",
    functions=[transfer_to_refunds, transfer_to_sales, transfer_to_support],
)
```

Il prompt di sistema dell'agent di triage lo porta a scegliere l'handoff giusto in base al messaggio dell'utente. L'instradamento lo fa il tool calling dell'LLM.

### Perché si è diffuso

- **API piccola.** Due concetti da imparare.
- **Usa ciò che il modello già fa.** Il tool calling è già di livello produzione presso tutti i provider.
- **Nessun peso di una macchina a stati.** Non descrivi il grafo: sono i prompt degli agent a dire a chi passano il controllo.

### Il compromesso dell'assenza di stato

Swarm è esplicitamente senza stato tra un'esecuzione e l'altra. Il framework mantiene una cronologia dei messaggi durante l'esecuzione, ma non rende persistente nulla. Memoria, continuità, attività di lunga durata: tutto a carico di chi chiama.

In produzione (OpenAI Agents SDK, marzo 2025) questo è stato uno dei cambiamenti principali: l'SDK aggiunge gestione delle sessioni, guardrail e tracing, mantenendo la primitiva dell'handoff.

### Quando Swarm e gli handoff funzionano

- **Pattern di triage.** Un agent di prima linea instrada l'utente verso uno specialista.
- **Handoff basati sulle competenze.** "Se il compito richiede codice, chiama il programmatore; se richiede ricerca, chiama il ricercatore."
- **Conversazioni brevi e circoscritte.** Assistenza clienti, da FAQ a ticket, flussi semplici.

### Quando Swarm fatica

- **Sessioni lunghe con memoria condivisa.** Gli handoff riportano lo stato della conversazione al prompt del nuovo agent più la cronologia. Nessuno stato persistente tra agent senza una memoria gestita da chi chiama.
- **Esecuzione parallela.** L'handoff è uno alla volta: l'agent attivo cambia. Il parallelismo richiede che sia chi chiama a orchestrare più esecuzioni di Swarm.
- **Audit e replay.** Le esecuzioni senza stato sono difficili da riprodurre esattamente; la scelta dell'handoff da parte dell'LLM non è deterministica.

### OpenAI Agents SDK (marzo 2025)

Il successore per la produzione aggiunge:

- **Stato di sessione.** Un thread persistente tra le esecuzioni.
- **Guardrail.** Hook di validazione di input e output.
- **Tracing.** Ogni chiamata a strumenti e ogni handoff viene registrata.
- **Filtri di handoff.** Controllano quale contesto viene trasferito durante l'handoff.

La primitiva dell'handoff sopravvive; attorno a essa si aggiunge l'ergonomia per la produzione.

### Swarm contro GroupChat

Entrambi usano un instradamento guidato dall'LLM, ma differiscono su **chi sceglie il prossimo**:

- GroupChat: un selettore (funzione o LLM) sceglie dall'esterno il prossimo a parlare.
- Swarm: l'agent corrente sceglie il successore chiamando uno strumento di handoff.

Swarm è "l'agent decide cosa viene dopo"; GroupChat è "il manager decide cosa viene dopo". In Swarm la decisione sta nella chiamata allo strumento dell'agent attivo; in GroupChat sta nel `GroupChatManager`.

```figure
sw-handoff-routing
```

## Costruiscilo

`code/main.py` implementa Swarm da zero: una dataclass Agent, un meccanismo di handoff (lo strumento restituisce un Agent) e un ciclo di esecuzione che rileva i cambi di agent.

Demo: un agent di triage instrada verso gli specialisti di rimborsi, vendite o supporto. Ogni specialista ha i propri strumenti. Il ciclo di esecuzione stampa ogni handoff.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

## Usalo

`outputs/skill-handoff-designer.md` progetta una topologia di handoff per un compito dato: quali agent esistono, quali handoff possono chiamare, quale contesto viene trasferito.

## Mettilo in produzione

Checklist:

- **Logging degli handoff.** Ogni handoff scrive un evento di trace con agent di partenza, agent di arrivo e snapshot del contesto.
- **Regole di trasferimento del contesto.** Decidi cosa si sposta con l'handoff: la cronologia completa (costoso), gli ultimi N messaggi o un riassunto.
- **Guardrail sull'handoff.** Un handoff verso uno specialista con permessi diversi sugli strumenti deve essere autenticato: altrimenti una prompt injection può forzare handoff indesiderati.
- **Rilevamento dei cicli.** Due agent che si rimpallano il controllo sono un guasto comune; rilevalo con un semplice controllo ad anello sugli ultimi K passaggi.
- **Agent di ripiego.** Se la destinazione di un handoff non esiste, ripiega su un default sicuro.

## Esercizi

1. Esegui `code/main.py`, dal triage all'agent dei rimborsi. Verifica che l'agent attivo al secondo turno sia quello dei rimborsi.
2. Aggiungi una regola di rilevamento dei cicli: se gli stessi due agent si sono passati il controllo 3 volte di fila, forza l'uscita. Progetta il ripiego.
3. Leggi la documentazione dell'OpenAI Agents SDK sui filtri di handoff. Implementa una versione "riassumi all'handoff": l'agent uscente comprime il contesto in un riassunto a punti prima che subentri l'agent entrante.
4. Confronta l'handoff di Swarm con un selettore di GroupChatManager. Quale pattern peggiora la prompt injection, e perché?
5. Leggi il cookbook di Swarm (https://developers.openai.com/cookbook/examples/orchestrating_agents). Individua una scelta di progetto esplicita fatta da Swarm che l'OpenAI Agents SDK ha cambiato o mantenuto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Routine | "Il prompt dell'agent" | Prompt di sistema + elenco degli strumenti. Definisce il ruolo e gli handoff disponibili. |
| Handoff | "Passaggio a un altro agent" | Uno strumento che l'agent attivo può chiamare e che restituisce un nuovo Agent. Il runtime cambia l'agent attivo. |
| Senza stato (stateless) | "Nessuna memoria tra le esecuzioni" | Swarm non rende persistente nulla; la memoria è responsabilità di chi chiama. |
| Agent attivo | "Chi sta parlando adesso" | L'agent che in quel momento tiene la conversazione. L'handoff lo cambia. |
| Trasferimento del contesto | "Cosa si sposta con l'handoff" | Politica su quale cronologia vede l'agent entrante: completa, ultimi N messaggi o riassunta. |
| Ciclo di handoff | "Gli agent si rimpallano" | Modalità di guasto in cui due agent continuano a restituirsi il controllo a vicenda. |
| OpenAI Agents SDK | "Swarm per la produzione" | Successore di marzo 2025; aggiunge sessioni, guardrail e tracing sopra la primitiva dell'handoff. |
| Filtro di handoff | "Controllo sul passaggio" | Funzionalità dell'SDK per ispezionare e modificare il contesto al confine dell'handoff. |

## Letture consigliate

- [OpenAI cookbook — Orchestrating Agents: Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — la formulazione di riferimento
- [OpenAI Swarm repo](https://github.com/openai/swarm) — implementazione originale, mantenuta come riferimento concettuale
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) — successore per la produzione con sessioni e tracing
- [Anthropic handoff-in-Claude notes](https://docs.anthropic.com/en/docs/claude-code) — come i subagent di Claude Code usano un pattern simile all'handoff tramite `Task`
