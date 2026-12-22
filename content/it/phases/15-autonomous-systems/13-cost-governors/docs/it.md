# Budget di azioni, limiti di iterazione e cost governor

> Il costo mensile in LLM di un agent e-commerce di medie dimensioni è passato da 1.200 a 4.800 dollari dopo che il team ha abilitato la skill «order-tracking». Non è un bug di prezzo. È un agent che ha trovato un nuovo ciclo e ha continuato a spendere al suo interno. L'Agent Governance Toolkit di Microsoft (2 aprile 2026) codifica la difesa contro questa classe di problemi: `max_tokens` per richiesta, budget di token e di dollari per task, tetti giornalieri/mensili, limiti di iterazione, routing a livelli tra modelli, prompt caching, windowing del contesto, checkpoint HITL sulle azioni costose, kill switch al superamento del budget. L'Agent SDK di Claude Code di Anthropic offre le stesse primitive con nomi diversi. I limiti di velocità finanziaria — per esempio tagliare l'accesso oltre 50 $ in 10 minuti — intercettano i cicli più in fretta dei tetti mensili.

**Type:** Learn
**Languages:** Python (stdlib, layered cost-governor simulator), TypeScript
**Prerequisites:** Phase 15 · 10 (Permission modes), Phase 15 · 12 (Durable execution)
**Time:** ~60 minutes

## Il problema

Gli agent autonomi spendono denaro vero a ogni turno. L'output sbagliato di un chatbot è una risposta sbagliata; il ciclo sbagliato di un agent è una fattura. Il termine documentato nel settore per questa modalità di fallimento è «Denial of Wallet»: l'agent continua a ragionare, a chiamare strumenti, a fatturare, e nulla lo ferma perché nulla è stato progettato per farlo.

La soluzione non è un solo numero. È una pila di limiti a diverse scale temporali e granularità: per richiesta, per task, per ora, per giorno, per mese. Una pila ben progettata intercetta un ciclo fuori controllo in pochi minuti, una perdita lenta in poche ore e una release difettosa in un giorno. La stessa pila permette di avere un budget quando l'agent è autonomo e a lungo orizzonte.

È una lezione di ingegneria: la matematica è banale, è la disciplina che manca ai team. Tutti i limiti elencati qui sotto sono nominati nell'Agent Governance Toolkit di Microsoft o nella documentazione dell'Agent SDK di Claude Code di Anthropic.

## Il concetto

### La pila del cost governor

1. **`max_tokens` per richiesta.** Semplice. Impedisce a una singola chiamata di emettere un completamento illimitato.
2. **Budget di token per task.** Su tutta l'esecuzione, non superare N token. Arresto netto al tetto.
3. **Budget in dollari per task.** Come per i token, ma in valuta. `max_budget_usd` in Claude Code.
4. **Tetto per chiamate a strumento.** Non più di N chiamate `WebFetch`, N chiamate `shell_exec`, ecc.
5. **Limite di iterazione (`max_turns`).** Iterazioni totali del ciclo dell'agent; impedisce i cicli di ragionamento infiniti.
6. **Tetto per minuto / ora / giorno / mese.** Finestre mobili. Intercetta le perdite a scale temporali diverse.
7. **Limite di velocità finanziaria.** Per esempio: «se la spesa supera 50 $ in 10 minuti, taglia l'accesso». Intercetta il consumo da ciclo prima che scattino i tetti mensili.
8. **Routing a livelli tra modelli.** Si parte da un modello più piccolo; si passa a uno più grande solo quando un classificatore giudica che il task lo giustifichi.
9. **Prompt caching.** Il prompt di sistema e il contesto stabile sono salvati nella cache del provider; il costo in token del rinvio è quasi nullo.
10. **Windowing del contesto.** Compattazione / riassunto per mantenere il contesto attivo sotto una soglia; riduzione diretta del costo in token.
11. **Checkpoint HITL sulle azioni costose.** Prima di un'azione nota come costosa (lunga chiamata a strumento, grande download, un costoso passaggio a un modello superiore), serve un tocco umano.
12. **Kill switch al superamento del budget.** La sessione si interrompe quando scatta un tetto qualsiasi. Il tetto viene registrato; serve un percorso separato per riabilitare.

### Perché una pila e non un solo tetto

Un solo tetto mensile intercetta un agent fuori controllo solo dopo che il portafoglio è finito. Un solo tetto per richiesta non intercetta nulla a livello di sessione. Modalità di fallimento diverse richiedono scale temporali diverse:

- **Ciclo fuori controllo** (agent bloccato in un retry di 5 secondi): intercettato dal limite di velocità.
- **Perdita lenta** (agent che fa circa 2 volte il lavoro previsto per task): intercettata dal tetto giornaliero.
- **Release difettosa** (la nuova versione usa 5 volte i token): intercettata dal tetto settimanale / mensile.
- **Picco legittimo** (domanda reale, non un bug): intercettato dal tetto orario / giornaliero con un log chiaro.

### Una superficie di budget dell'harness

L'Agent SDK di Claude Code espone (documentazione pubblica):

- `max_turns` — limite di iterazione.
- `max_budget_usd` — tetto in dollari; la sessione si interrompe al superamento.
- `allowed_tools` / `disallowed_tools` — allowlist e denylist degli strumenti.
- Punti di hook prima dell'uso di uno strumento per contabilizzare i costi in modo personalizzato.

Si combina con la scala delle modalità di permesso (lezione 10). Una sessione `autoMode` senza `max_budget_usd` è autonomia non governata. Anthropic inquadra esplicitamente Auto Mode come bisognosa di controlli di budget; il classificatore è ortogonale al costo.

### EU AI Act, OWASP Agentic Top 10

L'Agent Governance Toolkit di Microsoft copre l'OWASP Agentic Top 10 e i requisiti dell'articolo 14 dell'EU AI Act (supervisione umana). Per la produzione nell'UE, il logging e l'applicazione dei tetti non sono opzionali.

### Il caso osservato da 1.200 $ a 4.800 $

Il caso reale nella documentazione di Microsoft: un agent e-commerce il cui costo mensile è quadruplicato dopo l'aggiunta di un nuovo strumento. Lo strumento permetteva all'agent di interrogare lo stato degli ordini a ogni sessione. Nessun rilevamento di cicli. Nessun tetto per strumento. Nessun avviso sulla crescita settimana su settimana. La soluzione è stata un tetto per strumento più un avviso sulla crescita giornaliera. È un modello da riprodurre: ogni nuova superficie di strumenti è un nuovo potenziale ciclo; ogni nuovo strumento ha bisogno del proprio tetto e del proprio avviso.

```figure
cost-governor-stack
```

## Usalo

`code/main.py` simula un'esecuzione di un agent con e senza una pila a strati di cost governor. L'agent simulato scivola in un ciclo di polling dopo alcuni turni; la pila a strati lo intercetta entro la finestra di velocità, mentre un solo tetto mensile scatterebbe solo giorni dopo.

## Mettilo in produzione

`outputs/skill-agent-budget-audit.md` verifica la pila di cost governor di un deployment di agent proposto e segnala gli strati mancanti.

## Esercizi

1. Esegui `code/main.py`. Conferma che il limite di velocità scatta prima del limite di iterazione su una traiettoria con ciclo di polling. Ora disattiva il limite di velocità e misura quanto «spende» l'agent prima che il limite di iterazione lo intercetti.

2. Progetta un insieme di tetti per strumento per un browser agent (lezione 11). Quale strumento richiede il tetto più stretto? Quale può girare senza limiti e senza rischio?

3. Leggi la documentazione dell'Agent Governance Toolkit di Microsoft. Elenca ogni tipo di tetto che il toolkit nomina. Associa ciascuno a una modalità di fallimento (ciclo fuori controllo, perdita lenta, release difettosa, picco).

4. Calcola il costo di un'esecuzione notturna non presidiata per un task realistico (per esempio «smistare 50 issue in un repo»). Imposta `max_budget_usd` al doppio della tua stima puntuale. Giustifica il doppio.

5. Il `max_budget_usd` di Claude Code scatta sul costo aggregato della sessione. Progetta un limite di velocità complementare da applicare dall'esterno. Che cosa fa scattare il taglio e come appare la riabilitazione?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Denial of Wallet | «Fattura fuori controllo» | Ciclo dell'agent che genera spesa senza un tetto che lo fermi |
| max_tokens | «Tetto per richiesta» | Limite massimo alla dimensione di un singolo completamento |
| max_turns | «Limite di iterazione» | Limite massimo alle iterazioni del ciclo dell'agent in una sessione |
| max_budget_usd | «Kill switch in dollari» | Tetto di costo della sessione; interrompe al superamento |
| Limite di velocità | «Tetto di frequenza» | Limite alla spesa in una finestra breve (per esempio 50 $ / 10 min) |
| Routing a livelli | «Prima il modello piccolo» | Modello economico di default; si passa a uno più grande solo se il classificatore lo giustifica |
| Prompt caching | «Prompt di sistema in cache» | La cache lato provider riduce il costo in token del rinvio a quasi zero |
| Checkpoint HITL | «Cancello di approvazione umana» | Serve un tocco umano prima di un'azione costosa |

## Letture consigliate

- [Anthropic Claude Code Agent SDK — agent loop and budgets](https://code.claude.com/docs/en/agent-sdk/agent-loop) — `max_turns`, `max_budget_usd`, allowlist degli strumenti.
- [Microsoft Agent Framework — human-in-the-loop and governance](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) — checkpoint del cost governor.
- [Anthropic — Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview) — controlli di costo lato provider.
- [Anthropic — Prompt caching (Claude API docs)](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) — meccanica della cache.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — profilo di costo degli agent a lungo orizzonte.
