# Memory block e sleep-time compute

> Memory block funzionali e distinti che il modello può modificare direttamente, e un agent sleep-time che consolida la memoria in modo asincrono mentre l'agent principale è inattivo. Queste due idee permettono di far scalare la memoria oltre una singola conversazione.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 07 (MemGPT)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Indica i tre livelli di memoria che Letta usa (core, recall, archival) e il ruolo di ciascuno.
- Spiega il pattern dei memory block: il blocco Human, il blocco Persona e i blocchi definiti dall'utente come oggetti tipizzati di prima classe.
- Descrivi che cos'è il sleep-time compute, perché sta fuori dal percorso critico e perché può eseguire un modello più potente dell'agent principale.
- Implementa un ciclo scriptato a due agent in cui un agent principale serve le risposte e un agent sleep-time consolida i blocchi tra un turno e l'altro.

## Il problema

MemGPT (Lezione 07) ha risolto il flusso di controllo della memoria virtuale. Sono emersi tre problemi di produzione:

1. **Latenza.** Ogni operazione sulla memoria sta sul percorso critico. Se l'agent deve potare, riassumere o riconciliare mentre l'utente aspetta, la latenza di coda esplode.
2. **Degrado della memoria.** Le scritture si accumulano. I fatti contraddetti restano. Il retrieval annega in contenuti obsoleti.
3. **Perdita di struttura.** Un archivio archival piatto non può esprimere "il blocco Human è sempre nel prompt; il blocco Persona è sempre nel prompt; il blocco Task cambia a ogni sessione."

Letta (letta.com) è il nome della piattaforma che il progetto MemGPT originale ha adottato nel 2024 — il pattern del paper mantiene il nome MemGPT — e la riscrittura Letta V1 del 2026 è un passo successivo e separato. I memory block rendono esplicita la struttura; il sleep-time compute sposta il consolidamento fuori dal percorso critico.

## Il concetto

### Tre livelli

| Livello | Ambito | Dove vive | Scritto da |
|------|-------|----------------|------------|
| Core | Sempre visibile | Dentro il prompt principale | Chiamata a strumento dell'agent + riscritture sleep-time |
| Recall | Cronologia della conversazione | Recuperabile | Registrazione automatica dei turni |
| Archival | Fatti arbitrari | Vettoriale + KV + grafo | Chiamata a strumento dell'agent + ingestione sleep-time |

Core è il core di MemGPT. Recall è il buffer della conversazione con la sua coda espulsa. Archival è l'archivio esterno. La suddivisione ripulisce il sovraccarico dei due livelli di MemGPT.

### Memory block

Un blocco è una sezione tipizzata, persistente e modificabile del livello core. Il paper originale di MemGPT ne definiva due:

- **Blocco Human** — fatti sull'utente (nome, ruolo, preferenze, obiettivi).
- **Blocco Persona** — l'immagine che l'agent ha di sé (identità, tono, vincoli).

Letta generalizza a blocchi arbitrari definiti dall'utente: un blocco `Task` per l'obiettivo corrente, un blocco `Project` per i fatti sul codebase, un blocco `Safety` per i vincoli rigidi. Ogni blocco ha un `id`, `label`, `value`, `limit` (tetto di caratteri), `description` (così il modello sa quando modificarlo).

I blocchi sono modificabili tramite la superficie degli strumenti:

- `block_append(label, text)`
- `block_replace(label, old, new)`
- `block_read(label)`
- `block_summarize(label)` — condensa un blocco vicino al suo limite.

### Sleep-time compute

L'aggiunta di Letta del 2025: eseguire un secondo agent in background, fuori dal percorso critico. Gli agent sleep-time elaborano le trascrizioni delle conversazioni e il contesto del codebase, scrivono `learned_context` nei blocchi condivisi e consolidano o invalidano i record archival.

Proprietà che ne derivano:

- **Nessun costo di latenza.** Le risposte principali non aspettano le operazioni sulla memoria.
- **Modello più potente consentito.** L'agent sleep-time può essere un modello più costoso e più lento, perché non ha vincoli di latenza.
- **Finestra naturale di consolidamento.** Deduplicare, riassumere, invalidare i fatti contraddetti quando l'utente non è in attesa.

La forma ricalca il modo in cui lavorano gli esseri umani: svolgi il compito, ci dormi sopra, la memoria a lungo termine si assesta durante la notte.

### Ragionamento nativo

Letta V1 (`letta_v1_agent`, 2026) depreca `send_message`/heartbeat e i token `Thought:` inline in favore del ragionamento nativo. La Responses API (OpenAI) e la Messages API con extended thinking (Anthropic) emettono il ragionamento su un canale separato, passato attraverso i turni (cifrato tra provider in produzione). Il ciclo di controllo è ancora ReAct. La traccia del pensiero è strutturale, non modellata dal prompt.

### Dove questo pattern va storto

- **Gonfiore dei blocchi.** Un `block_append` infinito raggiunge subito il limite. Collega un riassuntore di blocchi prima della scrittura che supera il tetto.
- **Deriva silenziosa.** L'agent sleep-time riscrive un blocco e l'agent principale non se ne accorge mai. Versiona i blocchi e mostra i diff nella trace.
- **Consolidamento avvelenato.** L'agent sleep-time elabora in core contenuti raggiungibili da un attaccante. La Lezione 27 vale anche per la superficie sleep-time.

```figure
memory-blocks
```

## Costruiscilo

`code/main.py` implementa:

- `Block` — id, label, value, limit, description.
- `BlockStore` — CRUD + l'helper `near_limit(label)`.
- Due agent scriptati — `PrimaryAgent` serve un turno, `SleepTimeAgent` consolida tra un turno e l'altro.
- Una trace che mostra una conversazione di tre turni con scritture sui blocchi, più un passaggio sleep-time che riassume un blocco e invalida un fatto obsoleto.

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

La trascrizione mostra la separazione: i turni principali sono veloci e producono scritture grezze; il passaggio sleep compatta e ripulisce.

## Usalo

- **Letta** (letta.com) per l'implementazione di riferimento. Self-hosted o cloud gestito.
- **Le skill del Claude Agent SDK** come conoscenza a forma di blocco — una skill è un blocco di istruzioni con nome, versionato e recuperabile, che l'agent carica su richiesta.
- **Implementazioni custom** per i team che vogliono il controllo del backend di storage. Usa il contratto dell'API Letta, così potrai migrare più avanti.

## Mettilo in produzione

`outputs/skill-memory-blocks.md` genera un sistema di blocchi a forma di Letta con hook sleep-time per qualsiasi runtime, comprese regole di sicurezza e collegamento delle citazioni.

## Esercizi

1. Aggiungi uno strumento `block_summarize` che sostituisce il valore del blocco con un riassunto generato dal modello quando `near_limit` restituisce true. Quale soglia di attivazione minimizza sia le chiamate di riassunto sia l'overflow dei blocchi?
2. Implementa la deduplicazione sleep-time sull'archival: due record il cui testo ha una sovrapposizione di token >90% collassano in uno. Fallo solo nel passaggio sleep, mai sul percorso critico.
3. Versiona i blocchi. A ogni scrittura registra il vecchio valore e un diff. Esponi `block_history(label)` così gli operatori possono fare il debug di "perché l'agent ha dimenticato X".
4. Tratta gli agent sleep-time come scrittori non fidati. Quando toccano il blocco Persona o Safety, richiedi la revisione di un secondo agent prima del commit.
5. Porta l'esempio sull'API Letta (`letta_v1_agent`). Che cosa cambia nello schema dei blocchi, e come altera il ragionamento nativo la forma della trace?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Memory block | "Sezione del prompt modificabile" | Segmento tipizzato, persistente e modificabile dall'LLM della memoria core |
| Blocco Human | "Memoria dell'utente" | Fatti sull'utente, fissati in core |
| Blocco Persona | "Identità dell'agent" | Immagine di sé, tono, vincoli, fissati in core |
| Sleep-time compute | "Lavoro asincrono sulla memoria" | Un secondo agent che consolida fuori dal percorso critico |
| Core / Recall / Archival | "Livelli" | Suddivisione della memoria in tre strati: sempre visibile / conversazione / esterna |
| Limite del blocco | "Tetto" | Limite di caratteri per blocco; forza il riassunto |
| Ragionamento nativo | "Canale del pensiero" | Output di ragionamento a livello di provider, non `Thought:` a livello di prompt |
| Learned context | "Output del sonno" | Fatti che l'agent sleep-time scrive nei blocchi condivisi |

## Letture consigliate

- [Letta, Memory Blocks blog](https://www.letta.com/blog/memory-blocks) — il pattern dei blocchi
- [Letta, Sleep-time Compute blog](https://www.letta.com/blog/sleep-time-compute) — consolidamento asincrono
- [Letta, Rearchitecting the Agent Loop](https://www.letta.com/blog/letta-v1-agent) — la riscrittura con ragionamento nativo
- [Packer et al., MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560) — l'origine
