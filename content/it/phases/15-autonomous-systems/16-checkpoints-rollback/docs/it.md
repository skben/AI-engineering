# Checkpoint e rollback

> Ogni transizione di stato del grafo viene persistita. Quando un worker va in crash, il suo lease scade e un altro worker riparte dall'ultimo checkpoint. I Durable Objects di Cloudflare mantengono lo stato per ore o settimane. Propose-then-commit (Lezione 15) definisce un piano di rollback per ogni azione. La verifica post-azione chiude il cerchio. L'Articolo 14 dell'EU AI Act rende obbligatoria una supervisione umana efficace per i sistemi ad alto rischio: in pratica significa che i checkpoint devono essere interrogabili, i rollback provati e l'audit trail deve sopravvivere a un deploy. La modalità di fallimento più insidiosa: senza chiavi di idempotenza e controlli delle precondizioni, un retry dopo un errore transitorio può eseguire due volte un'azione già approvata. La verifica post-azione è ciò che lo intercetta.

**Type:** Learn
**Languages:** Python (stdlib, checkpoint and rollback state machine), TypeScript
**Prerequisites:** Phase 15 · 12 (Durable execution), Phase 15 · 15 (Propose-then-commit)
**Time:** ~60 minutes

## Il problema

L'esecuzione durevole (Lezione 12) rende ripristinabile un agent andato in crash. Propose-then-commit (Lezione 15) rende verificabile un'azione approvata. Questa lezione li unisce: che cosa succede quando un'azione approvata viene eseguita solo in parte, va in crash e riparte? Quando gira il rollback, e rispetto a quale stato?

I sistemi reali lo collegano in modi diversi:

- **LangGraph** salva su PostgreSQL un checkpoint a ogni transizione di stato del grafo. Se un worker va in crash, il lease viene rilasciato e un altro worker riparte dall'ultimo checkpoint. I workflow si fermano su `interrupt()`, che a sua volta viene persistito.
- **Cloudflare Durable Objects** mantengono lo stato per chiave per ore o settimane. Portano il calcolo accanto ai dati per l'azione approvata.
- **Microsoft Agent Framework** espone primitive `Checkpoint` nell'API dei workflow; replay più idempotenza coprono i retry.

In ogni caso, la combinazione che funziona davvero è: chiave di idempotenza (evita la doppia esecuzione) + controllo delle precondizioni (lo stato è ancora quello rispetto a cui abbiamo approvato) + verifica post-azione (l'effetto collaterale è avvenuto davvero) + rollback se la verifica fallisce.

## Il concetto

### Ogni transizione viene persistita

Una transizione di stato del grafo è qualsiasi passo che sposta il workflow da uno stato con nome a un altro. Le implementazioni ingenue persistono solo in specifici punti di commit; quelle di produzione persistono ogni transizione. Il costo (qualche scrittura in più) è piccolo rispetto al guadagno di affidabilità (il replay può ripartire ovunque, il recupero del lease è preciso).

### Recupero del lease

Quando un worker va in crash, il workflow non è perduto; il lease (una rivendicazione di breve durata: "questo worker sta eseguendo questa run") semplicemente scade. Un altro worker prende l'ultimo checkpoint e riparte. Il meccanismo del lease è ciò che permette ai sistemi di produzione di sopravvivere ai rolling deploy senza perdere il lavoro in corso.

### Idempotenza più precondizioni

L'idempotenza da sola non basta. Considera: un workflow è approvato per "trasferire 100$ da A a B quando il saldo > 1000$". Il workflow va in commit, va in crash a metà esecuzione e riparte. Se si controlla solo la chiave di idempotenza e l'esecuzione riprende, il trasferimento viene eseguito una volta (corretto). Ma supponi che, tra il crash e la ripartenza, il saldo di A scenda a 500$ a causa di un altro workflow. Il controllo di idempotenza passa ancora; la precondizione no. Senza un controllo della precondizione, consegniamo uno scoperto.

Ogni azione conseguente richiede entrambi:

- **Chiave di idempotenza**: evita la doppia esecuzione.
- **Controllo della precondizione**: conferma che lo stato sia ancora coerente con ciò che è stato approvato.

### Verifica post-azione

"Il tool ha restituito 200" non è una verifica. La vera verifica rilegge lo stato di destinazione e conferma che l'effetto collaterale sia avvenuto davvero. Pattern:

- Aggiornamento di database: `UPDATE ... RETURNING *`, poi si asserisce che la riga restituita corrisponda allo stato voluto.
- Invio di email: dopo l'invio, controlla la cartella della posta inviata per l'ID del messaggio.
- Scrittura di file: rileggi il file e calcolane l'hash.
- Chiamata API: una `GET` successiva sulla risorsa di destinazione.

Se la verifica fallisce, il workflow è in uno stato noto come errato. Scatta il rollback.

### Piani di rollback

Ogni azione conseguente in propose-then-commit (Lezione 15) porta con sé un piano di rollback. Tipi:

- **Rollback in-band**: inverti direttamente l'effetto collaterale (`DELETE` dopo `INSERT`, `Send-correction-email` dopo l'invio).
- **Transazione compensativa**: una nuova azione che neutralizza l'originale (il classico pattern SAGA).
- **Rollback out-of-band**: avvisa una persona, metti in pausa il workflow, lascia lo stato errato per l'indagine.

Un rollback no-op ("non possiamo annullarlo") deve essere dichiarato nella proposta. Le azioni senza rollback richiedono un HITL più forte al momento del commit (challenge-and-response della Lezione 15).

### Lettura operativa dell'Articolo 14 dell'EU AI Act

L'Articolo 14 richiede una "supervisione umana efficace" per i sistemi ad alto rischio. In termini operativi, chi implementa lo legge così:

- I checkpoint sono interrogabili da un auditor.
- I rollback sono provati (testati end-to-end almeno una volta).
- L'audit trail sopravvive a un deploy (il backend dei checkpoint non è effimero).
- Le verifiche fallite generano un allarme, non vengono registrate in silenzio nei log.

Un workflow che va in crash a metà commit, riparte e completa l'effetto collaterale senza un percorso di verifica + rollback non supera il test dell'Articolo 14.

### La modalità di fallimento più insidiosa: la doppia esecuzione

L'incidente di produzione più comune in questo ambito:

1. Azione approvata, chiave di idempotenza k.
2. Il commit parte, esegue, restituisce 200.
3. Il workflow va in crash prima di persistere lo stato "committed".
4. Il workflow riparte; vede "approvata ma non committata"; esegue di nuovo.
5. L'effetto collaterale scatta due volte.

Mitigazione: persisti un intento "in-flight" prima dell'esecuzione, esegui con una chiave di idempotenza, poi segna "committed" solo dopo che la verifica post-azione ha avuto successo. Se l'azione scatta e la scrittura dello stato fallisce, sai che devi verificare e (se serve) rilanciare. Se la scrittura dello stato riesce e l'azione fallisce, verifichi e lanci esattamente una volta tramite il percorso di recupero.

```figure
checkpoint-replay
```

## Usalo

`code/main.py` implementa un workflow con checkpoint, idempotenza, precondizioni, verifica e rollback. Il driver simula quattro scenari: esecuzione pulita, retry dopo un crash (lo intercetta l'idempotenza), precondizione fallita (il workflow si interrompe senza eseguire), verifica fallita (scatta il rollback).

## Mettilo in produzione

`outputs/skill-rollback-rehearsal.md` progetta un test di prova del rollback per un workflow proposto e verifica che il backend dei checkpoint garantisca la persistenza dell'audit trail.

## Esercizi

1. Esegui `code/main.py`. Verifica i quattro scenari. Nel caso del crash durante il commit, conferma che l'azione scatti esattamente una volta tra i vari retry.

2. Modifica il pattern "segna come fatto prima, poi eseguilo" in modo che la scrittura dello stato avvenga dopo l'azione. Riesegui lo scenario del crash. Misura quante azioni duplicate scattano.

3. Progetta un piano di rollback per una specifica azione di produzione (ad es. "pubblicare su un canale Slack"). Classificalo come in-band, compensativo o out-of-band. Giustifica la scelta.

4. Prendi un workflow che conosci. Individua ogni transizione di stato. Segna ciascuna con un requisito di durabilità (persistere / non persistere). Conta quelle che al momento non persisti.

5. Test di rollback provato: progetta un test end-to-end che esegua un workflow reale, lo mandi in crash e confermi che il percorso di rollback scatti. Che cosa asserisce il test?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Checkpoint | "Punto di salvataggio" | Ogni transizione di stato del grafo viene persistita in uno store durevole |
| Lease | "Rivendicazione del worker" | Rivendicazione di breve durata che un worker sta eseguendo una run; scade in caso di crash |
| Precondition | "Cancello di stato" | Asserzione che lo stato sia ancora coerente con l'azione approvata |
| Post-action verify | "Controllo di rilettura" | Conferma che l'effetto collaterale sia avvenuto davvero nel sistema di destinazione |
| In-band rollback | "Annullamento diretto" | Inverti l'effetto collaterale con l'operazione inversa |
| Compensating transaction | "Annullamento SAGA" | Una nuova azione che neutralizza l'originale |
| Mark-as-done-first | "Ordine di scrittura dello stato" | Persisti lo stato committed prima di uscire dal commit |
| Article 14 | "Supervisione umana dell'EU AI Act" | Operativamente: checkpoint interrogabili, rollback provati, trail verificabile |

## Letture consigliate

- [Microsoft Agent Framework — Checkpointing and HITL](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) — primitive di checkpoint e recupero del lease.
- [Cloudflare Agents — Human in the loop](https://developers.cloudflare.com/agents/concepts/human-in-the-loop/) — i Durable Objects come substrato di stato.
- [EU AI Act — Article 14: Human oversight](https://artificialintelligenceact.eu/article/14/) — base normativa.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — inquadramento dell'affidabilità per i workflow a lungo orizzonte.
- [Anthropic — Claude Code Agent SDK: agent loop](https://code.claude.com/docs/en/agent-sdk/agent-loop) — forma del workflow per le Routines di Claude Code.
