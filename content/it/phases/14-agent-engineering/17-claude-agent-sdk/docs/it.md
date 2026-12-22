# L'harness come libreria — subagent e session store

> Un harness che puoi importare: strumenti integrati, subagent per l'isolamento del contesto, hook, propagazione delle trace W3C, persistenza delle sessioni. Il Claude Agent SDK è l'esempio di riferimento — la forma in libreria dell'harness di Claude Code — e Claude Managed Agents è l'alternativa ospitata per il lavoro asincrono di lunga durata.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 01 (Agent Loop), Phase 14 · 10 (Skill Libraries)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiegare la differenza tra l'Anthropic Client SDK (API grezza) e il Claude Agent SDK (forma da harness).
- Descrivere i subagent — parallelizzazione e isolamento del contesto — e quando ricorrervi.
- Nominare la superficie del session store dell'SDK Python (`append`, `load`, `list_sessions`, `delete`, `list_subkeys`) e il ruolo di `--session-mirror`.
- Implementare con la sola stdlib un harness con strumenti integrati, creazione di subagent con contesto isolato, hook del ciclo di vita e un session store.

## Il problema

Un'API LLM grezza ti dà un solo round-trip. Un agent di produzione ha bisogno di esecuzione degli strumenti, server MCP, hook del ciclo di vita, creazione di subagent, persistenza delle sessioni, propagazione delle trace. Il Claude Agent SDK fornisce questa forma come libreria — lo stesso harness che usa Claude Code, esposto per agent personalizzati.

## Il concetto

### Client SDK e Agent SDK a confronto

- **Client SDK (`anthropic`).** Messages API grezza. Tu possiedi il loop, gli strumenti, lo stato.
- **Agent SDK (`claude-agent-sdk`).** Esecuzione degli strumenti integrata, connessioni MCP, hook, creazione di subagent, session store. Il loop di Claude Code come libreria.

### Strumenti integrati

L'SDK include oltre 10 strumenti di serie: lettura/scrittura di file, shell, grep, glob, web fetch e altri. Gli strumenti personalizzati si registrano tramite l'interfaccia standard dello schema degli strumenti.

### Subagent

Due scopi documentati da Anthropic:

1. **Parallelizzazione.** Eseguire in concorrenza lavoro indipendente. "Trova il file di test per ciascuno di questi 20 moduli" sono 20 task di subagent in parallelo.
2. **Isolamento del contesto.** I subagent usano la propria finestra di contesto; all'orchestratore tornano solo i risultati. Il budget dell'orchestratore viene preservato.

Aggiunte recenti all'SDK Python: `list_subagents()`, `get_subagent_messages()` per leggere le trascrizioni dei subagent.

### Session store

Parità di protocollo con TypeScript:

- `append(session_id, message)` — aggiunge un turno.
- `load(session_id)` — ripristina la conversazione.
- `list_sessions()` — enumera.
- `delete(session_id)` — con cascata alle sessioni dei subagent.
- `list_subkeys(session_id)` — elenca le chiavi dei subagent.

`--session-mirror` (flag CLI) rispecchia la trascrizione su un file esterno mentre viene trasmessa, per il debug.

### Hook

Hook del ciclo di vita che puoi registrare:

- `PreToolUse`, `PostToolUse` — bloccano o tracciano per audit le tool call.
- `SessionStart`, `SessionEnd` — configurano e smontano.
- `UserPromptSubmit` — agisce sull'input dell'utente prima che lo veda il modello.
- `PreCompact` — gira prima della compattazione del contesto.
- `Stop` — pulizia all'uscita dell'agent.
- `Notification` — avvisi su canale laterale.

Gli hook sono il modo in cui pro-workflow (riferimento del curriculum della Fase 14) e sistemi simili aggiungono comportamento trasversale.

### Contesto di trace W3C

Gli span OTel attivi nel chiamante si propagano nel sottoprocesso CLI tramite gli header W3C trace context. L'intera trace multi-processo compare come un'unica trace nel tuo backend.

### Claude Managed Agents

L'alternativa ospitata (header beta `managed-agents-2026-04-01`). Lavoro asincrono di lunga durata, prompt caching integrato, compattazione integrata. Cedi controllo in cambio di infrastruttura gestita.

### Dove questo pattern va storto

- **Eccesso di subagent.** Creare 100 subagent per 100 task minuscoli. L'overhead domina. Raggruppa invece.
- **Proliferazione di hook.** Ogni team aggiunge hook; il tempo di avvio esplode. Rivedi gli hook ogni trimestre.
- **Gonfiore delle sessioni.** Le sessioni si accumulano; la dimensione cresce. Usa `list_sessions` + una policy di scadenza.

```figure
ae-subagent-isolation
```

## Costruiscilo

`code/main.py` implementa la forma dell'SDK con la sola stdlib:

- `Tool`, `ToolRegistry` con `read_file`, `write_file`, `list_dir` integrati.
- `Subagent` — contesto privato, esecuzione isolata, risultati restituiti.
- `SessionStore` — append, load, list, delete, list_subkeys.
- `Hooks` — `pre_tool_use`, `post_tool_use`, `session_start`, `session_end`.
- Una demo: l'agent principale crea 3 subagent in parallelo (ognuno isolato), aggrega i risultati, persiste la sessione.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La traccia mostra l'isolamento del contesto dei subagent (la dimensione del contesto dell'orchestratore resta limitata), l'esecuzione degli hook e la persistenza della sessione.

## Usalo

- **Claude Agent SDK** per prodotti Claude-first che vogliono la forma dell'harness di Claude Code.
- **Claude Managed Agents** per lavoro asincrono di lunga durata ospitato.
- **OpenAI Agents SDK** (Lezione 16) per le controparti OpenAI-first.
- **LangGraph + strumenti personalizzati** se preferisci la macchina a stati a forma di grafo.

## Mettilo in produzione

`outputs/skill-claude-agent-scaffold.md` prepara lo scheletro di un'app Claude Agent SDK con subagent, hook, session store, collegamento di server MCP e propagazione delle trace W3C.

## Esercizi

1. Aggiungi uno spawner di subagent che raggruppa 20 task in gruppi di 5 subagent paralleli. Misura la dimensione del contesto dell'orchestratore rispetto a uno-per-task.
2. Implementa un hook `PreToolUse` che limita la frequenza delle chiamate a `write_file` (5 al minuto per sessione). Traccia il comportamento.
3. Collega `list_subkeys` per disegnare un albero di subagent. Come appare un annidamento profondo?
4. Porta il toy sul vero pacchetto Python `claude-agent-sdk`. Cosa cambia nella registrazione degli strumenti?
5. Leggi la documentazione di Claude Managed Agents. Quando passeresti dal self-hosted al gestito?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Agent SDK | "Claude Code come libreria" | Forma da harness: strumenti, MCP, hook, subagent, session store |
| Subagent | "Agent figlio" | Contesto separato, budget proprio; i risultati risalgono |
| Session store | "DB delle conversazioni" | Salva, carica, elenca, elimina i turni con cascata ai subagent |
| Hook | "Callback del ciclo di vita" | Pre/post strumento, sessione, invio del prompt, compattazione, stop |
| W3C trace context | "Trace cross-processo" | Lo span padre si propaga nel sottoprocesso CLI |
| Managed Agents | "Harness ospitato" | Lavoro asincrono di lunga durata ospitato da Anthropic |
| `--session-mirror` | "Specchio della trascrizione" | Scrive i turni di sessione su un file esterno mentre vengono trasmessi |
| MCP server | "Superficie di strumenti" | Fonte esterna di strumenti/risorse collegata all'agent |

## Letture consigliate

- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview) — la forma in libreria di Claude Code
- [Anthropic, Building agents with the Claude Agent SDK](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk) — pattern di produzione
- [Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview) — alternativa ospitata
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) — controparte
