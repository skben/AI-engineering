# Consenso e tolleranza ai guasti bizantini per gli agent

> La BFT classica dei sistemi distribuiti incontra gli LLM stocastici. Nel 2025-2026 sono emerse tre direzioni di ricerca: **CP-WBFT** (arXiv:2511.10400) pesa ogni voto con una sonda di confidenza; **DecentLLMs** (arXiv:2507.14928) è privo di leader, con proposte parallele dei worker e aggregazione tramite mediana geometrica; **WBFT** (arXiv:2505.05103) combina il voto pesato con l'Hierarchical Structure Clustering per separare nodi Core e Edge. Il risultato empirico onesto di "Can AI Agents Agree?" (arXiv:2603.01213) è che oggi anche l'accordo su uno scalare è fragile: un singolo agent ingannevole può compromettere un Mixture-of-Agents. La BFT è necessaria ma non sufficiente. Questa lezione costruisce un protocollo BFT minimale, inietta tre attacchi specifici per gli agent (menzogna bizantina, conformismo servile, monocultura con errori correlati) e misura come reagisce ciascuna variante di consenso.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 07 (Society of Mind and Debate), Phase 16 · 13 (Shared Memory)
**Time:** ~75 minutes

## Problema

Hai N agent LLM e ciascuno produce una risposta. Non sono d'accordo. Il voto a maggioranza sceglie quella sbagliata perché due agent sono correlati (stesso modello di base, stessi dati di addestramento, stessi modi di fallire). Un terzo agent sbaglia per caso in modo nuovo, quindi la maggioranza è una falsa maggioranza.

Ora aggiungi un agent ingannevole: mente di proposito. Oppure un agent servile: concorda con chi ha parlato per ultimo. Nella BFT classica si assume che i nodi bizantini siano una frazione `f < n/3` e si comportino in modo arbitrario. La realtà del 2026 è che i nodi LLM sono stocastici anche quando sono onesti, sono correlati tra modelli e sono influenzati dagli output degli altri. Non puoi trattarli come votanti Bernoulli indipendenti.

La BFT classica (PBFT, 1999) non è sbagliata: è incompleta. Gestisce il bit-flipping arbitrario. Non gestisce il caso "tre agent onesti condividono un'allucinazione perché condividono i dati di addestramento". Questa lezione parte dalle fondamenta di PBFT e vi aggiunge tre adattamenti del 2025-2026.

## Concetto

### Cosa ti dà la BFT classica

La Practical Byzantine Fault Tolerance (Castro & Liskov, OSDI 1999) tollera `f < n/3` nodi bizantini. Il protocollo ha tre fasi (pre-prepare, prepare, commit) e due primitive (messaggi firmati, quorum certificate). L'accordo su un singolo valore avviene tra `n >= 3f + 1` nodi onesti o malevoli.

Le garanzie sono forti ma presuppongono che:

1. **I guasti siano indipendenti.** I bizantini non si coordinano.
2. **I nodi onesti siano davvero onesti.** La correttezza degli output onesti non è un problema; il protocollo allinea solo il disaccordo.
3. **La domanda abbia una risposta vera (ground truth).** Il consenso su un fatto sbagliato resta consenso.

Gli agent LLM violano tutte e tre le ipotesi. Due agent che usano lo stesso modello di base condividono i guasti. Un LLM "onesto" allucina comunque. E sulle domande ambigue la "verità" è ciò che gli agent decidono: non esiste un oracolo esterno.

### I tre attacchi specifici per gli LLM

**Menzogna bizantina.** Un agent produce di proposito una risposta sbagliata. La BFT classica la gestisce se `f < n/3`.

**Conformismo servile (sycophantic conformity).** Un agent legge le risposte degli altri prima di votare e si allinea a chi ha parlato per ultimo. Non è malevolo, ma si correla con la voce più forte. La BFT classica non lo impedisce perché l'agent supera ogni controllo di firma.

**Monocultura con errori correlati.** Tre agent condividono un modello di base. Allucinano la stessa risposta sbagliata. La maggioranza ha torto. La BFT classica non aiuta perché tutti e tre concordano "onestamente".

### Le risposte del 2025-2026

**CP-WBFT** (arXiv:2511.10400): Confidence-Probed Weighted BFT. Ogni votante allega alla risposta una sonda di confidenza (una probabilità autodichiarata, oppure la predizione di un modello di calibrazione separato). I pesi dei voti crescono con la confidenza. Dichiara un miglioramento BFT del +85.71% sui grafi completi. Mitiga: il conformismo servile (gli agent conformisti tendono ad avere bassa confidenza sulla posizione che adottano per adeguarsi).

**DecentLLMs** (arXiv:2507.14928): privo di leader. Gli agent worker propongono in parallelo, gli agent valutatori assegnano un punteggio alle proposte e la risposta finale è la mediana geometrica delle posizioni con punteggio. È robusto quando `f < n/2`. Mitiga: la menzogna bizantina e gli errori correlati (la mediana geometrica è robusta agli outlier e si sposta verso il cluster denso, non verso la media distorta dal modello).

**WBFT** (arXiv:2505.05103): BFT pesata con Hierarchical Structure Clustering. I pesi dei voti sono assegnati in base alla qualità della risposta più un punteggio di fiducia appreso dallo storico. Gli agent sono divisi in Core ed Edge; gli agent Core devono raggiungere il consenso per primi, gli agent Edge seguono. Mitiga: la scalabilità (il consenso Core è piccolo e veloce) e in parte la monocultura (il Core può essere scelto per diversità).

### Evidenza empirica: "Can AI Agents Agree?" (arXiv:2603.01213)

Il paper misura l'accordo scalare (agent LLM che concordano su un singolo valore numerico) su diversi modelli di frontiera. Il risultato è scomodo:

- Anche senza avversari, gli agent LLM sono in disaccordo su domande scalari con tassi superiori al 30% su molti benchmark.
- Un singolo agent che adotta una persona ingannevole può spostare il consenso del Mixture-of-Agents di oltre 40 punti percentuali rispetto alla baseline onesta.
- I tassi di disaccordo correlano con la diversità dei modelli: gli ensemble eterogenei sono più in disaccordo di quelli omogenei (bene: errori non correlati) ma anche derivano più lentamente (male: tempo di accordo più lungo).

La conclusione: la BFT ti dà il meccanismo per allineare gli output, ma non ti dice se l'output allineato sia giusto. Combinala con la verifica (Phase 16 · 08, specializzazione dei ruoli), la diversità (Phase 16 · 15, varianti di debate) e gli agent valutatori (Phase 16 · 24, benchmark).

### Il protocollo di base, ridotto all'osso

Un round BFT minimale per agent LLM:

```
1. task arrives; each agent i produces answer a_i
2. each agent attaches confidence probe c_i in [0, 1]
3. aggregator collects (a_i, c_i) from all n agents
4. aggregator groups by semantic cluster (equivalent answers)
5. aggregator computes weight for each cluster C:
     w(C) = sum_{i in C} c_i
6. winner = cluster with max weight, if max > threshold * sum(c_i)
   else: retry or escalate
7. minority clusters logged with provenance for post-hoc audit
```

Il passaggio di clustering semantico è la particolarità specifica degli LLM. Due risposte come "the study reports 4.2%" e "4.2% improvement" appartengono allo stesso cluster. Un controllo ingenuo di uguaglianza tra stringhe non lo vedrebbe. In produzione usa un modello di embedding economico oppure una canonicalizzazione esplicita.

### Taratura della soglia

Il parametro `threshold` decide quando accettare e quando ritentare. Troppo basso: accetti maggioranze deboli. Troppo alto: non accetti mai nulla. Intervallo empirico: 0.5-0.67 per `n=5-7` agent, più alto per `n` più piccoli. Sotto la soglia, passa a un umano o a un diverso ensemble di agent.

### Dove il consenso non aiuta

- **Domande ambigue.** Se la domanda non ha una ground truth, il consenso è un'opinione. Chiamalo così.
- **Domande composte.** "Scrivi il codice e spiegalo": due risposte. Vota su ciascuna in modo indipendente.
- **Multi-round avversariale.** Se gli agent possono osservare i round precedenti e imitarsi (debate di Du 2023), iniziano a concordare tra loro a prescindere dalla verità. Limita i round (di solito 2-3).

```figure
swarm-consensus-wave
```

## Costruiscilo

`code/main.py` implementa:

- `AgentVoter`: una policy scriptata con (answer, confidence).
- `MajorityVote`: pluralità classica.
- `CPWBFT`: voto pesato per confidenza con clustering semantico.
- `DecentLLMs`: aggregazione con mediana geometrica su proposte con punteggio.
- `Scenario`: esegue ogni aggregatore con tre pattern di attacco.

Pattern di attacco implementati:

1. `byzantine`: un agent mente con alta confidenza.
2. `sycophancy`: un agent copia la prima risposta che vede, con confidenza corrispondente.
3. `monoculture`: tre agent condividono una risposta sbagliata (errore correlato) con confidenza moderata.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: una tabella (attacco, aggregatore) -> risposta finale, con la risposta corretta evidenziata. La pluralità fallisce nel caso monoculture. Il pesaggio per confidenza di CPWBFT mitiga la sycophancy. La mediana geometrica di DecentLLMs si sposta verso il cluster onesto quando la monocultura è meno della metà della popolazione.

## Usalo

`outputs/skill-consensus-designer.md` progetta un protocollo di consenso per un ensemble multi-agent: metodo di clustering, pesatura, soglia e policy di escalation per i round sotto soglia.

## Mettilo in produzione

Prima di mettere in produzione qualsiasi meccanismo di consenso:

- **Testalo sotto attacco con almeno i tre pattern** sopra. Il tuo protocollo deve fallire in modo prevedibile, non in silenzio.
- **Registra ogni cluster di minoranza** con la provenienza. I cluster di minoranza sono il tuo sistema di allerta precoce per gli errori correlati.
- **Imponi round limitati.** Niente "continua a discutere finché non c'è accordo": premia la sycophancy.
- **Separa accordo e correttezza.** L'output del consenso va a un verificatore; il verificatore è indipendente dall'ensemble.
- **Monitora il tasso di accordo.** Un forte aumento indica bias di conformismo; un forte calo indica deriva del modello.

## Esercizi

1. Esegui `code/main.py`. Conferma che la pluralità fallisce l'attacco monoculture ma CPWBFT lo mitiga in parte quando la confidenza della monocultura è sotto 0.7.
2. Aggiungi un quarto pattern di attacco: **astensione silenziosa**: un agent rifiuta di rispondere ("I don't know"). Come dovrebbe trattare le astensioni ciascun aggregatore? Implementa la tua scelta.
3. Sostituisci il clustering semantico da canonicalizzazione di stringhe a similarità tra embedding (usa un qualsiasi modello di embedding open source). Cosa succede all'attacco di sycophancy?
4. Leggi CP-WBFT (arXiv:2511.10400). Implementa il passaggio di calibrazione della sonda di confidenza (un modello di calibrazione separato controlla la confidenza autodichiarata di ogni agent). Misura il guadagno di accuratezza nello scenario monoculture.
5. Leggi "Can AI Agents Agree?" (arXiv:2603.01213). Riproduci un esperimento semplificato di accordo scalare: tre agent, una domanda scalare, il prompt con persona ingannevole. CPWBFT o DecentLLMs lo individuano?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| BFT | "Byzantine fault tolerance" | Protocollo di Castro-Liskov (1999) per il consenso con `f < n/3` guasti arbitrari. |
| Byzantine | "Qualsiasi comportamento scorretto" | Un nodo che può mentire, perdere messaggi, fallire in silenzio: tutto tranne un crash sicuro. |
| Confidence probe | "Quanto sei sicuro?" | Probabilità autodichiarata o predetta da un calibratore, allegata a un voto. |
| Semantic clustering | "Stessa risposta, parole diverse" | Raggruppare le risposte equivalenti prima di contare i voti. |
| Geometric median | "Centro robusto" | Il punto che minimizza la somma delle distanze dai punti campione. Robusto agli outlier, a differenza della media. |
| Monoculture | "Stesso modello, stessi guasti" | Errori correlati quando gli agent condividono dati di addestramento o modello di base. |
| Sycophantic conformity | "Dare ragione alla voce più forte" | Il voto di un agent si sbilancia verso chi ha parlato per primo o più forte. |
| Core/Edge | "BFT gerarchica" | Divisione di WBFT: prima un piccolo consenso Core, poi seguono i nodi Edge. Limita la latenza. |

## Letture consigliate

- [Castro & Liskov — Practical Byzantine Fault Tolerance (OSDI 1999)](https://www.usenix.org/conference/osdi-99/practical-byzantine-fault-tolerance) — le fondamenta
- [CP-WBFT — Confidence-Probe Weighted BFT](https://arxiv.org/abs/2511.10400) — pesatura dei voti per confidenza
- [DecentLLMs — leaderless multi-agent consensus](https://arxiv.org/abs/2507.14928) — aggregazione con mediana geometrica
- [WBFT — Weighted BFT with Hierarchical Structure Clustering](https://arxiv.org/abs/2505.05103) — divisione Core/Edge per una latenza limitata
- [Can AI Agents Agree?](https://arxiv.org/abs/2603.01213) — fragilità dell'accordo scalare e attacco con persona ingannevole
