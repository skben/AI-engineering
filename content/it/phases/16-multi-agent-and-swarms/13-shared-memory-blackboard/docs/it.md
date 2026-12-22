# Memoria condivisa e pattern blackboard

> Nei sistemi multi-agent del 2026 convivono due approcci: il **message pool** (tutti vedono i messaggi di tutti, come in AutoGen GroupChat o MetaGPT) e il **blackboard con sottoscrizione** (gli agent si iscrivono agli eventi rilevanti, come in Context-Aware MCP o nel framework Matrix). Entrambi sono l'unica parte con stato di un sistema multi-agent, e quindi è lì che si nascondono i bug più interessanti. Il caso di guasto di riferimento è il **memory poisoning**: un agent allucina un "fatto", gli altri agent lo trattano come verificato e l'accuratezza decade lentamente, in un modo molto più difficile da debuggare di un crash immediato. In questa lezione costruisci entrambe le strutture con la sola libreria standard, inietti un attacco di poisoning e vedi le tre mitigazioni che funzionano davvero in produzione.

**Type:** Learn + Build
**Languages:** Python (stdlib, `threading`), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model), Phase 16 · 09 (Parallel Swarm Networks)
**Time:** ~75 minutes

## Problema

I sistemi multi-agent hanno bisogno di un posto dove gli agent condividano fatti. Un'opzione letterale è "passa tutto nei messaggi", ma così si reinventa lo stato condiviso con copie in più. Un'altra è "dai a tutti un log globale", ma i log globali crescono senza limiti e si avvelenano facilmente. Una terza è "proietta una vista per ogni agent": scala bene, ma richiede uno schema pesante.

Quando uno degli agent allucina e scrive l'allucinazione nello stato condiviso, ogni agent a valle che legge quello stato la adotta come un fatto. Quando l'umano se ne accorge, la catena di ragionamento è lunga cinque passi e la causa radice è il terzo messaggio mai scritto. Fare il debug del decadimento di accuratezza in un sistema multi-agent è più difficile che fare il debug di un crash.

Questo è il memory poisoning. È la seconda famiglia di guasti più documentata nella tassonomia MAST (Cemri et al., arXiv:2503.13657) ed è strutturale: qualsiasi design di memoria condivisa senza provenienza e senza un verificatore non scrivibile prima o poi lo manifesterà.

## Concetto

### Le due topologie principali

**Message pool completo.** Ogni agent legge ogni messaggio. Lo usano AutoGen GroupChat e MetaGPT. È semplice, trasparente e ispezionabile, ma non scala oltre i ~10 agent, perché il contesto di ciascun agent si riempie del lavoro degli altri.

```
agent-A ──write──▶ ┌────────────────┐ ◀──read── agent-D
                   │ message pool   │
agent-B ──write──▶ │                │ ◀──read── agent-E
                   │ (global log)   │
agent-C ──write──▶ └────────────────┘ ◀──read── agent-F
```

**Blackboard con sottoscrizione.** Gli agent dichiarano interesse per certi topic e il substrato instrada solo i messaggi rilevanti. Lo usano CA-MCP (arXiv:2601.11595) e il framework decentralizzato Matrix (arXiv:2511.21686). Scala di più, ma richiede di progettare lo schema in anticipo perché le sottoscrizioni abbiano senso.

```
                   ┌─ topic: prices ──┐
agent-A ──pub────▶ │                  │ ──▶ agent-D (subscribed)
                   ├─ topic: orders ──┤
agent-B ──pub────▶ │                  │ ──▶ agent-E (subscribed)
                   ├─ topic: alerts ──┤
agent-C ──pub────▶ │                  │ ──▶ agent-F (subscribed)
                   └──────────────────┘
```

### Quando vince ciascuno

- Il **pool completo** vince quando gli agent sono pochi (< 10), eterogenei e la conversazione ha un orizzonte breve. Capire chi ha detto cosa è banale quando tutti vedono tutto.
- Il **blackboard** vince quando gli agent sono tanti, omogenei nel ruolo ma numerosi come istanze (swarm), e la conversazione dura a lungo. L'instradamento fa risparmiare costo in token e riduce l'inquinamento del contesto.

I sistemi di produzione spesso li combinano: un piccolo pool completo in alto (livello di pianificazione), blackboard sotto (livello dei worker).

### Memory poisoning, in uno scenario

Tre agent lavorano su un compito di ricerca. L'agent A è un agent di retrieval. L'agent B è un summarizer. L'agent C è un analista.

1. A scarica una pagina e scrive un messaggio nello stato condiviso: "The study reports a 42% accuracy improvement."
2. La pagina scaricata in realtà diceva "4.2% improvement." A ha allucinato una cifra decimale.
3. B, leggendo lo stato condiviso, scrive: "Large 42% accuracy gain reported (source: A)."
4. C, leggendo lo stato condiviso, scrive: "Recommend adoption — 42% lift is transformative."
5. Il report finale cita un 42% che non è mai esistito.

Nessun agent è andato in crash. Nessun test è fallito. Il sistema "ha funzionato". L'allucinazione è passata dal contesto di un agent al ragionamento di ogni agent a valle attraverso lo stato condiviso.

### Perché è un problema strutturale

Senza stato condiviso, l'allucinazione dell'agent A resta nel contesto di A. Gli agent a valle riscaricherebbero o ricaverebbero il dato e potrebbero accorgersi dell'errore. Con uno stato condiviso ingenuo, il contesto di A diventa il contesto di tutti e l'allucinazione viene "riciclata" come fatto.

Il problema non è lo stato condiviso in sé, ma lo stato condiviso **senza provenienza e senza un verificatore indipendente**. Tre mitigazioni lo affrontano:

1. **Attribuisci la provenienza a ogni scrittura.** Ogni voce nello stato condiviso registra chi l'ha scritta, quando, con quale prompt e (se applicabile) quale fonte ha citato l'agent. Gli agent a valle leggono con uno scetticismo calibrato sulla provenienza.
2. **Versiona le scritture e trattale come append-only.** Una correzione è una nuova voce che sostituisce la vecchia, non un aggiornamento sul posto. La traccia di audit si conserva.
3. **Tieni almeno un agent che non può scrivere nello stato condiviso.** Un agent verificatore in sola lettura campiona le voci, riscarica le fonti e segnala le incoerenze. Legge comunque il pool, quindi una voce sbagliata può ingannarlo, ma controlla ogni voce contro la fonte originale e non può scrivere, quindi i suoi verdetti non rimettono mai un fatto avvelenato nello stato condiviso.

### Il precedente del blackboard (Hayes-Roth, 1985)

Il pattern blackboard precede gli agent LLM di quattro decenni. Hayes-Roth (1985, "A Blackboard Architecture for Control") descrisse specialisti, i Knowledge Source, che osservano una blackboard globale, contribuiscono con soluzioni parziali e attivano altre fonti. Il blackboard del 2026 (CA-MCP, Matrix) è lo stesso pattern, con gli agent LLM come Knowledge Source e blob JSON come soluzioni parziali. La letteratura più vecchia documenta soluzioni a contesa di scrittura, controllo opportunistico e consistenza che i sistemi moderni riscoprono.

### Proiezione contro vista completa

Un blackboard puro dà a ogni sottoscrittore la stessa proiezione (limitata al topic). Un design più spinto è la **proiezione per agent**: ogni agent riceve una vista personalizzata sul proprio ruolo. I reducer di stato di LangGraph sono l'implementazione canonica del 2026: la funzione reducer riduce lo stato globale a una porzione specifica per ruolo.

La proiezione per agent scala di più ma richiede uno schema. Senza, finisci per ricostruire una proiezione ad hoc nel prompt di ogni agent.

### Pattern per la contesa di scrittura

Più agent che scrivono nello stesso momento sono un problema di concorrenza, non solo un problema degli LLM. Tre pattern funzionano:

- **Writer sequenziale (singolo produttore).** Tutte le scritture passano da un agent coordinatore che le serializza. Semplice, ma è un collo di bottiglia.
- **Concorrenza ottimistica con versionamento.** Ogni voce ha una versione. I writer falliscono se la versione non corrisponde e ritentano. È una tecnica classica dei database.
- **Partizionamento per topic.** Agent diversi possiedono topic diversi. Nessuna contesa tra topic. Richiede confini di partizione progettati.

La maggior parte dei framework del 2026 usa di default il writer sequenziale, perché le chiamate agli LLM sono abbastanza lente da rendere rara la contesa, e il collo di bottiglia non pesa.

### Il verificatore non scrivibile

La mitigazione che regge più peso è il verificatore in sola lettura. Regole di implementazione:

- Il verificatore condivide lo stato con il team (legge la blackboard o il pool).
- Il verificatore non ha un handle di scrittura sullo stato condiviso, solo su un canale di verifica separato.
- Il verificatore scarica in modo indipendente le fonti citate nelle scritture. Segnala i disaccordi.
- Gli output del verificatore vanno a un umano o a un agent decisionale separato, mai di nuovo nel pool.

Senza questa separazione, gli output del verificatore diventano nuove voci nel pool: un pool avvelenato avvelena il verificatore, che a sua volta avvelena le proprie verifiche.

```figure
swarm-blackboard
```

## Costruiscilo

`code/main.py` implementa entrambe le topologie in Python con la sola libreria standard, più un attacco di poisoning giocattolo e le tre mitigazioni.

- `MessagePool` — log append-only thread-safe con lettura completa.
- `Blackboard` — pub/sub per topic con sottoscrizioni per agent.
- `ProvenanceEntry` — ogni scrittura registra (writer, timestamp, prompt_hash, source_uri).
- `PoisoningScenario` — esegue un compito di ricerca con tre agent in cui l'agent A allucina una cifra decimale. Stampa il report finale.
- `Verifier` — un agent in sola lettura che riscarica le fonti e segnala le incoerenze. Esegue lo stesso scenario con il verificatore presente.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso:
- Esecuzione 1 (senza verificatore): il 42% allucinato si propaga fino al report finale.
- Esecuzione 2 (con verificatore): il verificatore segnala l'incoerenza, il pool viene etichettato "flagged" e il report finale include una ritrattazione.

## Usalo

`outputs/skill-memory-auditor.md` è una skill che esamina il design di memoria condivisa di qualsiasi sistema multi-agent per verificare provenienza, versionamento e separazione del verificatore. Eseguila sulle nuove architetture multi-agent prima di andare in produzione.

## Mettilo in produzione

Per qualsiasi design di memoria condivisa:

- Registra la provenienza a ogni scrittura: `(writer, timestamp, prompt_hash, tool_calls_cited, source_uri)`.
- Rendi il log append-only. Le correzioni sono nuove voci che fanno riferimento a quella sostituita.
- Metti in campo almeno un agent verificatore in sola lettura, con accesso indipendente alle fonti.
- Instrada l'output del verificatore su un canale separato, non di nuovo nel pool condiviso.
- Registra la percentuale di scritture che sono sostituzioni: un rapporto in crescita è un indizio precoce di pattern di allucinazione.

## Esercizi

1. Esegui `code/main.py`. Conferma che l'esecuzione 1 propaga l'allucinazione e che l'esecuzione 2 la intercetta.
2. Aggiungi una seconda allucinazione: l'agent B inventa la dimensione di un dataset. Il verificatore dovrebbe intercettarle entrambe senza essere stato messo a punto a mano per nessuna delle due.
3. Passa dal pool completo a un blackboard con partizioni per topic (`prices`, `summaries`, `analyses`). Quali scenari di poisoning il partizionamento per topic rende più difficili da realizzare, e per quali non serve a nulla?
4. Leggi Hayes-Roth (1985, "A Blackboard Architecture for Control"). Individua due pattern di controllo del paper non trattati in questa lezione da cui i sistemi del 2026 trarrebbero vantaggio.
5. Leggi CA-MCP (arXiv:2601.11595). Mappa il suo Shared Context Store sulla classe MessagePool o Blackboard in `code/main.py`. Quali primitive aggiunge CA-MCP sopra?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Message pool | "Chat history condivisa" | Log append-only che ogni agent legge. Trasparenza totale, scalabilità scarsa. |
| Blackboard | "Spazio di lavoro condiviso" | Pub/sub organizzato per topic. Gli agent si iscrivono ai topic rilevanti. Scala di più. |
| Provenance | "Chi ha scritto cosa" | Metadati su ogni scrittura: writer, timestamp, prompt, fonti. |
| Memory poisoning | "Allucinazioni che si diffondono" | L'errore di un agent entra nello stato condiviso e gli agent a valle lo adottano come fatto. |
| Append-only | "Nessun aggiornamento sul posto" | Le correzioni sono nuove voci che sostituiscono le vecchie. Preserva la traccia di audit. |
| Unwritable verifier | "Auditor indipendente" | Agent in sola lettura che riscarica le fonti e segnala le incoerenze. |
| Projection | "Vista limitata" | Vista per agent calcolata dallo stato globale. I reducer di LangGraph ne sono il caso canonico. |
| Knowledge Source | "Agent specialista" | Il termine di Hayes-Roth (1985) per un partecipante al blackboard. |

## Letture consigliate

- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — tassonomia MAST; il memory poisoning è una sottofamiglia dei guasti di coordinamento
- [CA-MCP — Context-Aware Multi-Server MCP](https://arxiv.org/abs/2601.11595) — Shared Context Store per server MCP coordinati
- [Matrix — decentralized multi-agent framework](https://arxiv.org/abs/2511.21686) — blackboard basato su code di messaggi senza orchestratore centrale
- [LangGraph state and reducers](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — il pattern di proiezione per agent in produzione
- [Anthropic — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — note su provenienza e verifica da un deploy in produzione
