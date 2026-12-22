# Linee guida di traduzione (Translation Brief)

Traduzione dall'inglese all'**italiano** del corso *AI Engineering from Scratch*.
Pubblico: sviluppatori italiani che studiano AI engineering. Registro: tecnico,
chiaro, diretto (si dà del **tu** al lettore, come nell'originale inglese).

Sorgente inglese (sola lettura): `upstream/` (clone di
`rohitg00/ai-engineering-from-scratch`, commit fissato in `config.js`).

| Cosa | Sorgente | Destinazione |
|---|---|---|
| Lezione | `upstream/phases/<fase>/<lezione>/docs/en.md` | `content/it/phases/<fase>/<lezione>/docs/it.md` |
| Quiz | `upstream/phases/<fase>/<lezione>/quiz.json` | `content/it-quiz/phases/<fase>/<lezione>/quiz.json` |
| Testi nelle figure SVG | chiavi di `content/it-figures/.../<stem>.json` | stesso file, valori tradotti |
| Didascalie figure interattive | `scripts/fig-caps/en/<provider>.txt` (righe `chiave<TAB>"testo JSON"`) | `scripts/fig-caps/it/<provider>.json` (`{ "chiave": "traduzione" }`) |
| Learning path | `upstream/learning-paths/<id>.json` | `src/data/paths-it/<id>.json` |

Dopo ogni file: `node scripts/check-it.mjs <tipo> <percorso>` deve stampare `OK`.

## Da NON toccare (identico byte per byte)

1. **Blocchi di codice** (tutto ciò che sta dentro le recinzioni ```` ``` ````, compresa la riga con il linguaggio). I commenti nel codice restano in inglese.
2. Blocchi **`mermaid`** e **`figure`**: copiati così come sono.
3. **Formule matematiche** (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`).
4. Le quattro righe di metadati **`**Type:**` / `**Languages:**` / `**Prerequisites:**` / `**Time:**`**: identiche all'inglese (le legge il build).
5. **URL dei link e percorsi delle immagini**. Il testo tra `[...]` si traduce.
6. **Codice inline** `` `così` ``.
7. **Tag HTML e struttura markdown**: stessi livelli di titolo, stesse liste, tabelle (stesso numero di colonne) e citazioni, nello stesso ordine.
8. **Ancore** `(#slug-inglese)`: lasciale invariate.

## Da tradurre

- Titolo H1 (prima riga `# ...`), citazione iniziale (`> ...`), tutta la prosa, le voci di elenco, le celle di tabella, l'alt delle immagini, i titoli H2/H3.
- Titoli di sezione ricorrenti, con traduzione fissa:

| Inglese | Italiano |
|---|---|
| Learning Objectives | Obiettivi di apprendimento |
| The Problem / Problem | Il problema / Problema |
| The Concept / Concept | Il concetto / Concetto |
| Build It | Costruiscilo |
| Use It | Usalo |
| Ship It | Mettilo in produzione |
| Verify It | Verificalo |
| Exercises | Esercizi |
| Key Terms | Termini chiave |
| Further Reading | Letture consigliate |
| Hints | Suggerimenti |
| Summary | Riepilogo |
| Practice Lab | Laboratorio pratico |
| Interactive Lab | Laboratorio interattivo |
| Capstone Connection | Collegamento al progetto finale |
| Prerequisites | Prerequisiti |
| Pitfalls | Insidie |

Intestazione della tabella dei termini: `| Term | What people say | What it actually means |` diventa `| Termine | Cosa si dice | Cosa significa davvero |`. `node scripts/normalize-it.mjs` uniforma titoli e intestazioni ricorrenti.

## Glossario

**Restano in inglese** (è l'uso corrente tra gli sviluppatori italiani): token, embedding, prompt, softmax, logit, dropout, batch, epoch, checkpoint, pipeline, fine-tuning, RAG, LoRA, KV cache, tool calling, function calling, agent (plurale: *agent*), multi-agent, transformer, encoder/decoder, benchmark, dataset, framework, deploy, runtime, cache, layer, tensor (oppure *tensore*), feature (in senso ML puoi usare anche *caratteristica*), score, loss, router, retriever, guardrail, red teaming, jailbreak, prompt injection, chunk/chunking, MCP, A2A, GPU, TPU, CUDA, API, SDK, CLI, YAML, JSON, Docker, Kubernetes, PyTorch, NumPy, Hugging Face, OpenAI, Anthropic, Claude, e tutti i nomi di prodotti, librerie e paper.

**Traduzioni fisse**:

| Inglese | Italiano |
|---|---|
| attention | attenzione (es. *meccanismo di attenzione*, *self-attention* resta) |
| neural network | rete neurale |
| convolution / pooling | convoluzione / pooling |
| overfitting / underfitting | overfitting / underfitting |
| gradient descent | discesa del gradiente |
| backpropagation | backpropagation (o *retropropagazione*) |
| loss function | funzione di loss (o *funzione di perdita*) |
| learning rate | learning rate (tasso di apprendimento) |
| supervised / unsupervised learning | apprendimento supervisionato / non supervisionato |
| reinforcement learning | apprendimento per rinforzo (RL) |
| reward | ricompensa (reward) |
| tool use | uso degli strumenti |
| context window | finestra di contesto |
| inference | inferenza |
| quantization | quantizzazione |
| distillation | distillazione |
| retrieval-augmented | potenziato dal recupero (retrieval-augmented) |
| vector database | database vettoriale |
| hallucination | allucinazione |
| label | etichetta |
| weights | pesi |
| training / train | addestramento / addestrare |
| evaluation / eval | valutazione / eval |
| segmentation | segmentazione |
| object detection | rilevamento di oggetti |
| bounding box | bounding box |
| sampling | campionamento |
| streaming | streaming |
| throughput / latency | throughput / latenza |
| scaling | scalabilità / scaling |
| sharding | sharding |
| rate limit | limite di frequenza (rate limit) |
| speech recognition | riconoscimento vocale |
| alignment | allineamento |

## Stile

- Italiano naturale, non un calco dall'inglese: frasi brevi, una cosa per frase.
- Seconda persona singolare ("costruisci", "noterai").
- Virgolette: usa quelle dell'originale, oppure « » solo se servono nel testo; mai dentro il codice.
- Numeri: mantieni il formato dell'originale (punto decimale), perché spesso compaiono accanto a codice e output.
- Alla prima occorrenza di un termine tecnico tradotto puoi indicare l'inglese tra parentesi.
- Nel dubbio, lascia il termine tecnico in inglese invece di forzare una traduzione.

## Quiz

Traduci `question`, ogni voce di `options` ed `explanation`. Non cambiare `stage`, `correct`, eventuali `id`, né l'ordine o il numero di domande e opzioni. Il codice inline e i nomi di API restano uguali.

## Testi delle figure SVG

Sono etichette brevi dentro diagrammi: traduzioni **compatte**, di lunghezza simile all'inglese (lo spazio è fisso). Lascia identici numeri, sigle, nomi propri, formule, nomi di variabili e codice (in quel caso valore = chiave).
