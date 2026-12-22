# Script di inizializzazione per gli agent

> Ogni sessione che parte a freddo paga una tassa. L'agent legge gli stessi file, ripete gli stessi probe e riscopre gli stessi percorsi. Uno script di init paga la tassa una volta sola e scrive le risposte nello stato.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 32 (Minimal Workbench), Phase 14 · 34 (Repo Memory)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Individuare il lavoro che un agent non dovrebbe mai dover rifare a ogni sessione.
- Costruire uno script di init deterministico che esegue probe su runtime, dipendenze e salute del repo.
- Persistere il risultato dei probe, così l'agent lo legge invece di rieseguire i controlli.
- Fallire in modo rumoroso, veloce e con un solo posto dove guardare quando l'inizializzazione fallisce.

## Il problema

Apri una sessione. L'agent tira a indovinare la versione di Python. Tira a indovinare il comando di test. Elenca la radice del repo cinque volte per trovare il punto di ingresso. Prova a importare un pacchetto che non è installato. Chiede all'utente dove si trovi il file di configurazione. Quando fa una vera modifica, diecimila token sono già andati in lavoro di preparazione che avrebbe dovuto essere un unico script.

La soluzione è un unico script di inizializzazione che gira prima che l'agent faccia qualsiasi altra cosa e scrive un `init_report.json` che l'agent legge all'avvio.

## Il concetto

```mermaid
flowchart TD
  Start[Session Start] --> Init[init_agent.py]
  Init --> Probes[probe runtime / deps / paths / env / tests]
  Probes --> Report[init_report.json]
  Report --> Decision{healthy?}
  Decision -- yes --> Agent[Agent Loop]
  Decision -- no --> Halt[fail loud, halt, surface to human]
```

### Cosa verifica lo script di init

| Probe | Perché conta |
|-------|----------------|
| Versioni del runtime | Una versione sbagliata di Python o Node significa bug silenziosi da versione errata |
| Disponibilità delle dipendenze | Un pacchetto mancante scoperto dopo costa dieci volte quanto scoprirlo ora |
| Comando di test | L'agent deve sapere come verificare; se il comando manca, il workbench è rotto |
| Percorsi del repo | I percorsi scritti a mano derivano; risolvili una volta e fissali |
| Variabili d'ambiente | Una `OPENAI_API_KEY` mancante è una superficie di fallimento, non un mistero di runtime |
| Freschezza di stato + board | Lo stato vecchio di una sessione andata in crash è una trappola |
| Ultimo commit noto come buono | Àncora per il diff di handoff a fine sessione |

### Fallire in modo rumoroso, veloce e in un solo posto

Il fallimento di un probe significa fermarsi e segnalarlo all'umano. Niente "l'agent si arrangerà". Il senso dell'init è rifiutarsi di partire quando il workbench è rotto.

### Idempotente

Eseguilo due volte di fila. La seconda esecuzione deve essere un no-op, a parte un timestamp aggiornato. L'idempotenza è ciò che permette di collegare lo script a CI, hook o a uno slash command pre-task.

### Init contro regole di avvio

Le regole (Phase 14 · 33) descrivono cosa deve essere vero per agire. L'init è lo script che stabilisce che quelle regole possono essere verificate. Regole senza init diventano "fai attenzione". Init senza regole diventa un fallimento ben rifinito.

```figure
wb-init-probes
```

## Costruiscilo

`code/main.py` implementa `init_agent.py`:

- Cinque probe: versione di Python, dipendenze elencate tramite `importlib.util.find_spec`, risolvibilità del comando di test, variabili d'ambiente richieste, freschezza del file di stato.
- Ogni probe restituisce `(name, status, detail)`.
- Lo script scrive `init_report.json` con l'intero insieme di probe e termina con codice diverso da zero se un probe di severità block fallisce.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Lo script stampa la tabella dei probe, scrive `init_report.json` e termina con zero nel caso positivo, oppure con un codice diverso da zero e l'elenco dei probe falliti.

## Pattern di produzione sul campo

Tre pattern distinguono uno script di init utile da una cerimonia.

**Ancoraggio all'ultimo commit noto come buono.** Confronta il commit corrente con un file `LKG` scritto all'ultimo merge riuscito. Se il diff supera un budget (di default 50 file), rifiuta di partire e richiedi a un umano di ratificare la nuova baseline. È ciò che usa AI Code Review di Cloudflare per circoscrivere i reviewer agent: ogni sessione di review si ancora allo stesso ultimo commit noto come buono e non accumula mai deriva tra una sessione e l'altra.

**File di lock con TTL.** Scrivi un `prereqs.lock` dopo il primo passaggio riuscito dei probe. Le esecuzioni successive si fidano del lock per N ore (24h di default) e saltano i probe costosi. Lo script di init legge prima il lock; se è fresco e l'hash del manifest delle dipendenze corrisponde, va in corto circuito. È lo stesso pattern che Docker usa per le cache dei layer: probe idempotente + hash del contenuto = salta.

**Niente rete, niente LLM, niente sorprese nel percorso critico.** I probe di init sono idraulica deterministica. Un probe che chiama un LLM per classificare un fallimento o che interroga un servizio esterno per controllare una licenza non è un probe: è un workflow. Se un probe impiega più di tre secondi in una prova a secco, consideralo un cattivo odore del workbench e spostalo fuori dall'init oppure metti in cache il suo risultato.

## Usalo

In produzione:

- **Hook di Claude Code.** L'hook `pre-task` chiama lo script di init e rifiuta di avviare l'agent se fallisce.
- **GitHub Actions.** Un job `setup-agent` esegue lo script di init; il job dell'agent ne dipende.
- **Entrypoint Docker.** Il container dell'agent esegue lo script di init prima di fare exec del runtime dell'agent; i log emergono in caso di fallimento.

Lo script di init è portabile perché non fa chiamate a un framework specifico. Lo possono avvolgere Bash, Make o un file di task.

## Mettilo in produzione

`outputs/skill-init-script.md` intervista il progetto, classifica il suo lavoro di setup in probe ed emette un `init_agent.py` specifico per il progetto più un workflow di CI che lo esegue prima di qualsiasi passo dell'agent.

## Esercizi

1. Aggiungi un probe che confronta il commit corrente con l'ultimo commit noto come buono e rifiuta di partire se sono cambiati più di 50 file.
2. Collega lo script in modo che scriva un file `prereqs.lock` e rifiuti di partire se il lock ha più di sette giorni.
3. Aggiungi un flag `--fix` che installa automaticamente le dipendenze di sviluppo mancanti ma non modifica mai le dipendenze di runtime senza approvazione.
4. Sposta i probe da funzioni scritte a mano a un registro YAML. Difendi il compromesso.
5. Aggiungi un budget di tempo per ogni probe. Un probe che gira più di tre secondi è un cattivo odore del workbench.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Probe | "Un controllo" | Una funzione deterministica che restituisce `(name, status, detail)` |
| Init report | "Output del setup" | JSON scritto accanto allo stato con i risultati dei probe |
| Idempotente | "Sicuro da rieseguire" | Due esecuzioni di fila producono report identici a parte il timestamp |
| Fail loud | "Non ingoiare l'errore" | Fermati e segnala all'umano; nessun fallback silenzioso |
| Tassa di setup | "Costo di bootstrap" | I token che l'agent spende a ogni sessione per riscoprire l'ovvio |

## Letture consigliate

- [Anthropic, Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [GitHub Actions, composite actions for setup](https://docs.github.com/en/actions/sharing-automations/creating-actions/creating-a-composite-action)
- [microservices.io, GenAI dev platform: guardrails](https://microservices.io/post/architecture/2026/03/09/genai-development-platform-part-1-development-guardrails.html) — pre-commit + controlli CI come init
- [Augment Code, How to Build Your AGENTS.md (2026)](https://www.augmentcode.com/guides/how-to-build-agents-md) — aspettative sull'init
- [Codex Blog, Codex CLI Context Compaction](https://codex.danielvaughan.com/2026/03/31/codex-cli-context-compaction-architecture/) — l'avvio di sessione come init consapevole della compattazione
- Phase 14 · 33 — l'insieme di regole che questo script abilita
- Phase 14 · 34 — il file di stato che questo script inizializza
- Phase 14 · 38 — il gate di verifica che lo script di init alimenta
- Phase 14 · 40 — l'handoff che consuma l'ultimo commit noto come buono del report di init
