# Group chat e selezione dello speaker

> L'orchestrazione a conversazione condivisa mette N agent in un'unica conversazione, e una funzione selettore (LLM, round-robin o personalizzata) sceglie chi parla dopo. È l'archetipo della conversazione multi-agent emergente: gli agent non conoscono il proprio ruolo in un grafo statico, reagiscono semplicemente al pool condiviso. AutoGen GroupChat e AG2 GroupChat sono le implementazioni di riferimento: la semantica di GroupChat di AutoGen v0.2 è stata mantenuta nel fork AG2, mentre AutoGen v0.4 l'ha riscritta come modello ad attori guidato dagli eventi. Microsoft ha messo AutoGen in modalità di manutenzione a febbraio 2026 e l'ha fuso con Semantic Kernel in Microsoft Agent Framework (RC di febbraio 2026). La primitiva GroupChat sopravvive sia in AG2 sia in Microsoft Agent Framework: la impari una volta e la usi ovunque.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model)
**Time:** ~60 minutes

## Problema

I grafi statici (LangGraph) vanno benissimo quando il flusso è noto. Le conversazioni reali non sono statiche: a volte il programmatore interpella il revisore, a volte il ricercatore, a volte lo scrittore. Codificare a mano ogni possibile passaggio di consegne produce un'esplosione di archi. Vuoi *agent che reagiscono a un pool condiviso*, con una funzione che decide chi parla dopo.

È esattamente ciò che fa AutoGen GroupChat.

## Concetto

### La forma

```
              ┌─── shared pool ────┐
              │   m1  m2  m3  ...  │
              └─────────┬──────────┘
                        │ (everyone reads all)
      ┌───────┬─────────┼─────────┬───────┐
      ▼       ▼         ▼         ▼       ▼
    Agent A  Agent B  Agent C  Agent D  Selector
                                           │
                                           ▼
                                  "next speaker = C"
```

Ogni agent vede ogni messaggio. A ogni turno viene invocata una funzione selettore che sceglie chi parla dopo.

### I tre tipi di selettore

**Round-robin.** Ciclo fisso. Deterministico. Scala in modo lineare in N ma ignora il contesto: un coder prende la parola anche quando il tema è la revisione legale.

**Selezionato da un LLM.** Una chiamata a un LLM che legge il pool recente e restituisce il miglior prossimo speaker. Tiene conto del contesto ma è lento: ogni turno aggiunge una chiamata all'LLM. È il default di AutoGen.

**Personalizzato.** Una funzione Python con la logica che vuoi. Tipico: selezione tramite LLM con regole di ripiego (per esempio "dai sempre il turno al verificatore dopo il coder").

### L'API di ConversableAgent

```
agent = ConversableAgent(
    name="coder",
    system_message="You write Python.",
    llm_config={...},
)
chat = GroupChat(agents=[coder, reviewer, tester], messages=[])
manager = GroupChatManager(groupchat=chat, llm_config={...})
```

`GroupChatManager` custodisce il selettore. Quando un agent completa un turno, il manager chiama il selettore, che restituisce l'agent successivo. Il ciclo continua fino a una condizione di terminazione.

### Terminazione

Tre pattern comuni:

- **Numero massimo di round.** Tetto rigido ai turni totali.
- **Token "TERMINATE".** Gli agent possono emettere un messaggio sentinella, e il manager si ferma quando ne compare uno.
- **Controllo di obiettivo raggiunto.** Un verificatore leggero gira a ogni turno e interrompe la chat quando ha finito.

### Genealogia: fork e fusioni

All'inizio del 2025 Microsoft ha avviato una riscrittura importante di AutoGen (v0.4) intorno a un modello ad attori guidato dagli eventi. La community ha fatto un fork della semantica di GroupChat di AutoGen v0.2 come AG2, preservando l'API che i primi utilizzatori avevano integrato.

A febbraio 2026 Microsoft ha annunciato che AutoGen sarebbe passato alla modalità di manutenzione, con il modello ad attori guidato dagli eventi fuso in **Microsoft Agent Framework** (RC di febbraio 2026, ora fuso con Semantic Kernel). Il concetto di GroupChat sopravvive in entrambi i filoni, mentre i dettagli di implementazione differiscono. AG2 è l'upstream preferito per il codice compatibile con la v0.2.

### Quando GroupChat si adatta

- **Conversazioni emergenti.** Non vuoi collegare in anticipo ogni possibile prossimo speaker.
- **Task con ruoli misti.** Il coder interpella il ricercatore, il ricercatore l'archivista, l'archivista di nuovo il coder. Il flusso non è un DAG.
- **Risoluzione esplorativa dei problemi.** Pensa a una "riunione di brainstorming", non a una "catena di montaggio".

### Quando fallisce

- **Determinismo rigoroso.** Il selettore LLM può essere incoerente. Stesso prompt, esecuzioni diverse, prossimi speaker diversi.
- **Cascate di piaggeria (sycophancy).** Gli agent si adeguano a chi ha parlato con più sicurezza. Contrasta con un prompt esplicito.
- **Rigonfiamento del contesto.** Ogni agent legge ogni messaggio, e dopo 10 turni il contesto è enorme. Usa le proiezioni (Lesson 15) per delimitare le viste.
- **Speaker dominanti.** Un agent domina la conversazione perché il selettore favorisce le sue specialità. Introduci l'equilibrio tra gli speaker come funzione del selettore.

### Group chat contro supervisor

Stesse primitive, default diversi:

- Supervisor: un agent pianifica e gli altri eseguono. Il selettore è "chiedi al pianificatore che cosa fare".
- Group chat: tutti gli agent sono pari, e il selettore è una funzione sul pool condiviso.

Entrambi usano le quattro primitive della Lesson 04. Il group chat usa per impostazione predefinita un'orchestrazione selezionata dall'LLM e uno stato condiviso a pool completo.

```figure
swarm-speaker
```

## Costruiscilo

`code/main.py` implementa da zero un GroupChat con la sola stdlib. Tre agent (coder, reviewer, manager), varianti round-robin e selezionata dall'LLM, e una terminazione su un token `TERMINATE`.

La demo stampa la trascrizione della conversazione e la traccia delle decisioni del selettore per entrambe le varianti.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

## Usalo

`outputs/skill-groupchat-selector.md` configura un selettore di GroupChat per un dato task: round-robin, selezionato dall'LLM o personalizzato, e quali input del selettore usare (messaggi recenti, specialità degli agent, conteggio dei turni).

## Mettilo in produzione

Checklist:

- **Tetto al numero di round.** Sempre. 10-20 per i task tipici.
- **Metrica di equilibrio tra speaker.** Traccia i turni per agent e avvisa quando lo squilibrio supera una soglia.
- **Token di terminazione.** `TERMINATE` o un agent verificatore dedicato.
- **Proiezione o memoria delimitata.** Dopo circa 10 messaggi, valuta di dare a ogni agent solo una vista delimitata, per evitare il rigonfiamento del contesto.
- **Logging del selettore.** Per le varianti selezionate dall'LLM, registra sia l'input del selettore sia la sua scelta. Altrimenti il debugging è impossibile.

## Esercizi

1. Esegui `code/main.py`. Confronta la conversazione con round-robin e con selezione tramite LLM. Quale agent domina in ciascun caso?
2. Aggiungi nel selettore una regola "max-speaks-per-agent". Come influisce sulla trascrizione?
3. Implementa una terminazione per obiettivo raggiunto: fermati quando il reviewer risponde "approved". Quanto spesso scatta prima del tetto ai round?
4. Leggi la documentazione stabile di AutoGen su GroupChat (https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html). Individua il selettore predefinito usato da `GroupChatManager`.
5. Leggi il repo di AG2 (https://github.com/ag2ai/ag2) e confronta il suo GroupChat v0.2 con la versione v0.4 guidata dagli eventi. Quale proprietà concreta (throughput, tolleranza ai guasti, componibilità) aggiunge la v0.4?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| GroupChat | "Agent in un'unica chat room" | Pool di messaggi condiviso più una funzione selettore. Primitiva di AutoGen / AG2. |
| Selezione dello speaker | "Chi parla dopo" | La funzione che sceglie l'agent successivo. Round-robin, selezionata dall'LLM o personalizzata. |
| GroupChatManager | "Il conduttore della riunione" | Componente di AutoGen che possiede il selettore e cicla sui turni. |
| ConversableAgent | "L'agent di base" | Classe base di AutoGen: un agent che può inviare e ricevere messaggi. |
| Token di terminazione | "La parola di stop" | Stringa sentinella (di solito `TERMINATE`) che chiude la chat. |
| Hot speaker | "Un agent domina" | Modalità di fallimento in cui il selettore continua a scegliere lo stesso agent. |
| Rigonfiamento del contesto | "Il pool cresce senza limiti" | Ogni agent legge tutti i messaggi precedenti, e il contesto cresce con i turni. |
| Proiezione | "Vista delimitata" | Vista specifica per ruolo sul pool condiviso, per evitare il rigonfiamento del contesto. |

## Letture consigliate

- [AutoGen group chat docs](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html): l'implementazione di riferimento
- [AG2 repo](https://github.com/ag2ai/ag2): la continuazione della community di AutoGen v0.2
- [Microsoft Agent Framework docs](https://learn.microsoft.com/en-us/agent-framework/): il successore fuso, RC di febbraio 2026
- [AutoGen v0.4 release notes](https://microsoft.github.io/autogen/stable/): dettagli della riscrittura a modello ad attori guidato dagli eventi
