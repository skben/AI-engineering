# Memoria ibrida: vettoriale + grafo + KV

> La memoria ibrida esegue tre archivi in parallelo — vettoriale per la similarità semantica, KV per la ricerca rapida di fatti, grafo per il ragionamento su entità e relazioni — con un livello di scoring che li fonde in fase di retrieval. È un pattern di produzione molto diffuso per la memoria esterna; Mem0 (Chhikara et al., 2025) ne è un'implementazione di riferimento.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 07 (MemGPT), Phase 14 · 08 (Letta Blocks)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Spiega perché un singolo archivio (solo vettoriale, solo grafo, solo KV) è insufficiente per la memoria di un agent.
- Indica i tre archivi paralleli di Mem0 e per che cosa ottimizza ciascuno.
- Descrivi lo scoring di fusione di Mem0 — rilevanza, importanza, recenza — e perché è una somma pesata e non una gerarchia.
- Implementa in stdlib una memoria giocattolo a tre archivi, con un `add()` che scrive in tutti e tre e un `search()` che fonde i risultati.

## Il problema

Ogni archivio è adatto a una sola di tre classi di query:

- **Similarità semantica** — "di che cosa abbiamo parlato sulla deriva dell'agent la settimana scorsa?" Vince il vettoriale; KV e grafo falliscono.
- **Ricerca di fatti** — "qual è il numero di telefono dell'utente?" Vince KV; il vettoriale è uno spreco, il grafo è eccessivo.
- **Ragionamento sulle relazioni** — "quali clienti condividono la stessa entità di fatturazione?" Vince il grafo; vettoriale e KV non sanno rispondere.

Gli agent di produzione pongono tutte e tre le domande in una sola sessione. Una memoria con un solo archivio sbaglia sempre su due di esse. Il contributo di Mem0 è collegare tutti e tre dietro un'unica superficie `add`/`search`, con una funzione di scoring che li fonde.

## Il concetto

### Tre archivi in parallelo

Mem0 (arXiv:2504.19413, aprile 2025) su `add(text, user_id, metadata)`:

1. Estrae fatti candidati dal testo (un passaggio guidato da un LLM).
2. Scrive ogni fatto nell'archivio vettoriale (embedding) per la ricerca semantica.
3. Scrive ogni fatto nell'archivio KV con chiave (user_id, fact_type, entity) per una ricerca in $O(1)$.
4. Scrive ogni fatto nell'archivio a grafo (Mem0g) come archi tipizzati per le query sulle relazioni.

Su `search(query, user_id)`:

1. L'archivio vettoriale restituisce i top-k per coseno degli embedding.
2. L'archivio KV restituisce i riscontri diretti con chiave (user_id, type, entity) derivata dalla query.
3. L'archivio a grafo restituisce il sottografo raggiungibile dalle entità della query.
4. Un livello di scoring fonde i tre risultati.

### Scoring di fusione

```
score = w_relevance * relevance(q, record)
      + w_importance * importance(record)
      + w_recency * recency(record)
```

- **Rilevanza** — coseno vettoriale, corrispondenza esatta KV, peso del percorso nel grafo.
- **Importanza** — assegnata in scrittura o appresa (alcuni fatti contano di più: nomi, ID, policy).
- **Recenza** — decadimento esponenziale nel tempo dall'ultima scrittura o lettura.

I pesi si regolano per prodotto. `w_recency` più alto per gli agent di chat; `w_importance` più alto per gli agent di conformità; `w_relevance` più alto per gli agent di retrieval.

### Mem0g e ragionamento temporale

Mem0g aggiunge un rilevatore di conflitti. Quando un nuovo fatto contraddice un arco esistente, l'arco esistente viene marcato come non valido ma non cancellato. Le query temporali ("qual era la città dell'utente a marzo?") attraversano il sottografo valido in quell'istante.

È il comportamento di livello conformità che il pattern di invalidazione di Letta generalizza.

### Numeri di benchmark

Il paper di Mem0 riporta (2025):

- **LoCoMo** (memoria di conversazioni lunghe): 91.6
- **LongMemEval** (memoria episodica a lungo orizzonte): 93.4
- **BEAM 1M** (benchmark di memoria a 1M di token): 64.1

Le baseline di confronto (LLM full-context da 128k, archivio vettoriale piatto, KV piatto) perdono tutte di oltre 10 punti. I benchmark da soli non giustificano la scelta — la giustifica la forma operativa — ma i numeri mostrano che il design di fusione non è un arrotondamento.

### Tassonomia degli ambiti

Mem0 divide la memoria per ambito:

- **Memoria utente** — persiste tra le sessioni, con chiave `user_id`.
- **Memoria di sessione** — persiste all'interno di un thread.
- **Memoria dell'agent** — stato per istanza di agent.

Ogni scrittura sceglie un ambito. Il retrieval può interrogare più ambiti con pesi per ambito. Mescolare gli ambiti senza pensarci è il modo per ottenere incidenti del tipo "l'assistente ha parlato ad Alice del progetto di Bob".

### Dove questo pattern va storto

- **Deriva degli embedding.** I risultati vettoriali che sembrano giusti sulle prime cento query peggiorano al crescere del corpus. Aggiungi un re-embedding periodico dei record più usati (top-N).
- **Proliferazione dello schema KV.** `(user_id, type, entity)` sembra semplice finché ogni team non aggiunge il proprio `type`. Verifica l'insieme dei type ogni trimestre.
- **Esplosione del grafo.** Un estrattore rumoroso aggiunge 50 archi per messaggio. Limita le scritture sul grafo per chiamata `add`; scarta gli archi a bassa confidenza.

```figure
ae-memory-fusion
```

## Costruiscilo

`code/main.py` implementa il pattern a tre archivi in stdlib:

- `VectorStore` — similarità ingenua per sovrapposizione di token al posto di un embedding.
- `KVStore` — dizionario con chiave `(user_id, fact_type, entity)`.
- `GraphStore` — archi tipizzati (subject, relation, object, valid).
- `Mem0` — facciata di alto livello con `add()`, `search()`, scoring di fusione e retrieval consapevole dell'ambito.
- Una trace di esempio su una conversazione multi-utente e multi-sessione.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

L'output mostra tre percorsi di richiamo separati più i top-k fusi. Cambia i pesi dello scoring all'inizio di `main()` e osserva come cambia il ranking.

## Usalo

- **Mem0 (Apache 2.0)** — pronto per la produzione. Self-hosted con Postgres + Qdrant + Neo4j, oppure cloud gestito.
- **Letta** — core/recall/archival a tre livelli; porta i tuoi backend vettoriale e a grafo.
- **Zep** — alternativa commerciale con knowledge graph temporale ed estrazione di fatti.
- **Implementazioni custom** — quando ti serve controllo esatto sull'estrattore (conformità) o sui pesi di fusione (agent vocali in cui domina la recenza).

## Mettilo in produzione

`outputs/skill-hybrid-memory.md` genera uno scaffold di memoria a tre archivi con scorer di fusione, tassonomia degli ambiti e invalidazione temporale già collegati.

## Esercizi

1. Sostituisci la similarità vettoriale giocattolo con un vero modello di embedding (sentence-transformers, Ollama, embedding OpenAI). Misura recall@10 su una conversazione lunga sintetica. Il ranking deriva nel corso di 1000 scritture?
2. Aggiungi una query temporale: `search(query, as_of=timestamp)`. Restituisci solo i record validi a quell'istante o prima. Quale archivio richiede più lavoro?
3. Implementa un rilevatore di conflitti: se un fatto in ingresso contraddice un arco del grafo, invalida il vecchio arco e registra entrambi. Provalo su "l'utente vive a Berlino" -> "l'utente vive a Lisbona".
4. Estendi lo scorer di fusione con una dimensione `user_feedback` (pollice in su sui record recuperati). Come eviti di essere ingannato (l'agent restituisce solo record che già gli erano piaciuti)?
5. Leggi la documentazione di Mem0 (`docs.mem0.ai`). Porta il giocattolo sulle chiamate del client `mem0`. Confronta la qualità del retrieval sulle stesse 20 query di test.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Memoria ibrida | "Vettoriale più grafo più KV" | Tre archivi scritti in parallelo, fusi in fase di retrieval |
| Estrazione di fatti | "Ingestione della memoria" | Passaggio LLM che scompone il testo in tuple (entità, relazione, fatto) |
| Scoring di fusione | "Ranking di rilevanza" | Somma pesata di rilevanza, importanza, recenza |
| Ambito (scope) | "Namespace della memoria" | user / session / agent — determina chi vede cosa |
| Mem0g | "Grafo della memoria" | Archi tipizzati con validità temporale per le query sulle relazioni |
| Invalidazione temporale | "Cancellazione soft" | Marca come non validi gli archi contraddetti; non cancellare mai |
| Deriva degli embedding | "Degrado del retrieval" | La qualità vettoriale peggiora al crescere del corpus; fai re-embedding periodico |

## Letture consigliate

- [Chhikara et al., Mem0 (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413) — il paper originale
- [Mem0 docs](https://docs.mem0.ai/platform/overview) — API di produzione, SDK, cloud gestito
- [Packer et al., MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560) — il predecessore del contesto virtuale
- [Letta, Memory Blocks blog](https://www.letta.com/blog/memory-blocks) — il design gemello a tre livelli
