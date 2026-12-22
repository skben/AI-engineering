# Human-in-the-Loop: Propose-Then-Commit

> Il consenso del 2026 sull'HITL è preciso. Non è "l'agent chiede, l'utente clicca Approva". È propose-then-commit: l'azione proposta viene salvata in uno store durevole con una chiave di idempotenza; viene mostrata a un revisore con intento, data lineage, permessi coinvolti, blast radius e un piano di rollback; viene eseguita (commit) solo dopo un riscontro positivo; viene verificata dopo l'esecuzione per confermare che l'effetto collaterale sia avvenuto davvero. `interrupt()` di LangGraph insieme al checkpointing su PostgreSQL, `RequestInfoEvent` di Microsoft Agent Framework e `waitForApproval()` di Cloudflare implementano tutti la stessa forma. La modalità di fallimento canonica è l'approvazione col timbro: si clicca "Approve?" senza aver esaminato nulla. La mitigazione documentata è challenge-and-response con una checklist esplicita.

**Type:** Learn
**Languages:** Python (stdlib, propose-then-commit state machine with idempotency), TypeScript
**Prerequisites:** Phase 15 · 12 (Durable execution), Phase 15 · 14 (Tripwires)
**Time:** ~60 minutes

## Il problema

Un agent compie un'azione. L'utente deve decidere: approvare o no. Se la decisione è istantanea, probabilmente non è una revisione. Se la decisione è strutturata, è lenta ma affidabile. La domanda ingegneristica è come fare di una revisione strutturata la strada di minor resistenza.

Il pattern HITL dell'era 2023 era un prompt sincrono: "L'agent vuole inviare un'email a X con corpo Y: approvi?" L'utente clicca Approva. Tutti si sentono al sicuro. In pratica questa superficie viene approvata col timbro in massa: gli utenti approvano in fretta, le approvazioni predicono poco e, quando l'agent sbaglia, l'audit trail mostra una lunga storia di approvazioni che l'utente non ricorda.

Il pattern del 2026, propose-then-commit, sposta l'HITL su un substrato durevole, allega metadati strutturati e richiede un commit positivo. Ogni SDK per agent gestiti ne offre una versione: `interrupt()` di LangGraph, `RequestInfoEvent` di Microsoft Agent Framework, `waitForApproval()` di Cloudflare. I nomi delle API cambiano; la forma no.

## Il concetto

### La state machine propose-then-commit

1. **Propose.** L'agent produce un'azione proposta. Viene salvata in uno store durevole (PostgreSQL, Redis, Durable Object). Include:
   - intento (perché l'agent sta facendo questo)
   - data lineage (quale fonte ha portato a questa proposta)
   - permessi coinvolti (quali scope / file / endpoint)
   - blast radius (qual è il caso peggiore)
   - piano di rollback (se viene eseguita, come la annulliamo)
   - chiave di idempotenza (unica per proposta; un reinvio restituisce lo stesso record)
2. **Surface.** Il revisore vede la proposta con tutti i metadati. Il revisore è una persona (non l'agent che rivede se stesso).
3. **Commit.** Riscontro positivo. L'azione viene eseguita.
4. **Verify.** Dopo l'esecuzione, l'effetto collaterale viene riletto e confermato. Se il passo di verifica fallisce, il sistema è in uno stato noto come errato e scatta l'allerta.

### La chiave di idempotenza

Senza una chiave di idempotenza, un retry dopo un errore transitorio può eseguire due volte un'azione approvata. Esempio concreto: l'utente approva "trasferisci 100$ da A a B". La rete ha un singhiozzo. Il workflow riprova. L'utente ha approvato una volta sola, ma il trasferimento viene eseguito due volte. La chiave di idempotenza lega l'approvazione a un unico effetto collaterale; la seconda esecuzione non fa nulla.

È lo stesso pattern di idempotenza usato dalle API di Stripe e AWS. Riusarlo per le approvazioni degli agent è esplicito nella documentazione di Microsoft Agent Framework.

### Durabilità: perché le approvazioni sopravvivono ai processi

La sala d'attesa dell'approvazione è uno stato che l'agent non possiede. Il workflow è in pausa (Lezione 12). Quando arriva l'approvazione, il workflow riparte esattamente da quel punto. Per questo LangGraph abbina `interrupt()` al checkpointing su PostgreSQL e non solo allo stato in memoria: un'approvazione che arriva due giorni dopo trova comunque il workflow intatto.

### Approvazioni col timbro e la mitigazione challenge-and-response

L'interfaccia predefinita per l'HITL (pulsanti "Approve" / "Reject") produce approvazioni rapide senza una vera revisione. La mitigazione documentata: una checklist challenge-and-response che richiede risposte positive a domande specifiche prima che il pulsante Approve venga abilitato. La forma concreta:

- "Capisci su quale risorsa interviene? [ ]"
- "Hai verificato che il blast radius sia accettabile? [ ]"
- "Hai un piano di rollback in caso di fallimento? [ ]"

Non è burocrazia fine a se stessa, è una funzione di costrizione. Il revisore che non riesce a spuntare le caselle chiede chiarimenti (escalation) oppure rifiuta (default sicuro). La ricerca di Anthropic sulla sicurezza degli agent cita esplicitamente l'HITL guidato da checklist come mitigazione dei pattern di approvazione col timbro.

### Che cosa conta come conseguente

Non ogni azione richiede propose-then-commit. L'indicazione del 2026:

- **Azioni conseguenti** (sempre HITL): scritture irreversibili, transazioni finanziarie, comunicazioni in uscita, modifiche al database di produzione, operazioni distruttive sul file system.
- **Azioni reversibili** (a volte HITL): modifiche a file locali, modifiche nell'ambiente di staging, scritture reversibili con rollback chiaro.
- **Letture e ispezioni** (mai HITL): leggere un file, elencare risorse, chiamare un'API di sola lettura.

### Verifica post-azione

"Il commit è stato eseguito" non equivale a "l'effetto collaterale è avvenuto". Partizioni di rete e race condition possono produrre un workflow che crede di aver avuto successo mentre il backend non ha persistito nulla. Il passo di verifica rilegge la risorsa di destinazione dopo il commit per confermare. È lo stesso pattern delle transazioni di database con clausole `RETURNING` o di `GetObject` di AWS dopo `PutObject`.

### EU AI Act, Articolo 14

L'Articolo 14 impone una supervisione umana efficace per i sistemi di IA ad alto rischio nell'UE. "Efficace" non è decorativo. Il linguaggio normativo esclude in modo specifico i pattern col timbro. Propose-then-commit con challenge-and-response è la forma che regge allo scrutinio dell'Articolo 14 nei documenti di conformità del Microsoft Agent Governance Toolkit.

```figure
mx-propose-then-commit
```

## Usalo

`code/main.py` implementa una state machine propose-then-commit in Python stdlib. Lo store durevole è un file JSON. La chiave di idempotenza è un hash di (thread_id, action_signature). Il driver simula tre casi: un flusso di approvazione pulito, un retry dopo un errore transitorio (che non deve eseguire due volte) e un'approvazione col timbro di default a confronto con un flusso challenge-and-response.

## Mettilo in produzione

`outputs/skill-hitl-design.md` rivede un workflow HITL proposto verificandone la forma propose-then-commit e segnala metadati, idempotenza, verifica o livelli challenge-and-response mancanti.

## Esercizi

1. Esegui `code/main.py`. Conferma che un retry di una proposta approvata usa il record durevole e non esegue di nuovo. Ora cambia la chiave di idempotenza in modo che includa un timestamp e mostra che il retry esegue due volte.

2. Estendi il record della proposta con un campo `rollback`. Simula un'esecuzione il cui passo di verifica fallisce. Mostra il rollback che scatta automaticamente.

3. Leggi la documentazione di `RequestInfoEvent` di Microsoft Agent Framework. Individua un campo di metadati che l'API include e che manca al motore giocattolo. Aggiungilo e spiega da che cosa protegge.

4. Progetta una checklist challenge-and-response per un'azione specifica (ad es. "pubblicare su un account Twitter pubblico"). A quali tre domande deve rispondere il revisore? Perché proprio quelle tre?

5. Scegli un caso in cui un prompt sincrono "Approve?" sarebbe sufficiente (nessuno store durevole necessario). Spiega perché e indica la classe di rischio che stai accettando.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Propose-then-commit | "Approvazione a due fasi" | Proposta persistita + commit positivo + verifica |
| Idempotency key | "Token sicuro per i retry" | Unica per proposta; la seconda esecuzione non fa nulla |
| Data lineage | "Da dove viene" | Lo specifico contenuto sorgente che ha portato alla proposta |
| Blast radius | "Caso peggiore" | Portata dell'effetto se l'azione va male |
| Rubber-stamp | "Approvazione veloce" | "Approve" cliccato senza una vera revisione |
| Challenge-and-response | "Checklist di costrizione" | Il revisore deve riconoscere positivamente domande specifiche |
| RequestInfoEvent | "Primitiva di MS Agent Framework" | Richiesta HITL durevole con metadati strutturati |
| `interrupt()` / `waitForApproval()` | "Primitive dei framework" | Equivalenti di LangGraph / Cloudflare della stessa forma |

## Letture consigliate

- [Microsoft Agent Framework — Human in the loop](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) — `RequestInfoEvent`, approvazioni durevoli.
- [Cloudflare Agents — Human in the loop](https://developers.cloudflare.com/agents/concepts/human-in-the-loop/) — `waitForApproval()` e Durable Objects.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — l'HITL come mitigazione del rischio a lungo orizzonte.
- [EU AI Act — Article 14: Human oversight](https://artificialintelligenceact.eu/article/14/) — base normativa per i sistemi ad alto rischio.
- [Anthropic — Claude's Constitution (January 2026)](https://www.anthropic.com/news/claudes-constitution) — inquadramento costituzionale della supervisione.
