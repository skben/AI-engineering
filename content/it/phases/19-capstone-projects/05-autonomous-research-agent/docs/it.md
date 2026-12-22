# Capstone 05 — Agent di ricerca autonomo (classe AI-Scientist)

> AI-Scientist-v2 di Sakana ha pubblicato paper completi. Agent Laboratory ha eseguito gli esperimenti. Allen AI ha condiviso le trace. La forma del 2026 è una tree search plan-execute-verify sugli esperimenti, con costo a budget, esecuzione di codice in sandbox, un writer LaTeX con feedback visivo e un ensemble di revisori automatici in stile NeurIPS. Il capstone consiste nel costruirne uno, eseguirlo end to end entro 30 $ per paper e superare il red team di sandbox-escape documentato da Sakana.

**Type:** Capstone
**Languages:** Python (agent + sandbox), TypeScript, LaTeX (output)
**Prerequisites:** Phase 2 (ML), Phase 3 (deep learning), Phase 7 (transformers), Phase 10 (LLMs from scratch), Phase 14 (agents), Phase 15 (autonomous), Phase 16 (multi-agent), Phase 18 (safety)
**Phases exercised:** P0 · P2 · P3 · P7 · P10 · P14 · P15 · P16 · P18
**Time:** 40 hours

## Problema

Nel 2026 gli agent di ricerca autonomi hanno superato una soglia. AI-Scientist-v2 di Sakana AI è stato pubblicato su Nature con paper generati che hanno superato la peer review di workshop. ShinkaEvolve (ICLR 2026) ha esteso la linea verso ipotesi in evoluzione. Agent Laboratory di AMD ha rilasciato trace riproducibili. Gli agent non sono magia: sono un ciclo plan-execute-verify che gira su un albero di esperimenti candidati, con tetti di costo, sandbox legate a un seed e revisione automatica. L'arte sta nel ciclo, nel budget e nella storia della sicurezza.

Impari il ciclo implementandone uno a partire da un'idea seed in un dominio ristretto (per esempio, ablazioni di sparsità dell'attenzione su un transformer da 100M parametri). Il valore non sta nello scoprire qualcosa di nuovo alla prima esecuzione. Sta nell'infrastruttura: la tree search, la sandbox degli esperimenti, il ciclo writer-reviewer, il report di red team. Il team Sakana ha documentato fallimenti di sandbox-escape; il tuo agent deve superare lo stesso red team.

## Concetto

L'agent è una tree search best-first. I nodi sono specifiche di esperimento: (ipotesi, config, codice, esito atteso). Un passo di espansione propone figli con piccole modifiche (cambia optimizer, sposta la dimensione del batch, ablaziona un componente). Ogni figlio gira in una sandbox nuova con un limite rigido di risorse. I risultati alimentano una funzione di scoring che ordina i nodi per (novità × qualità × budget residuo). L'albero cresce fino a esaurire il budget, poi il ramo migliore viene messo per iscritto.

Il writer è multimodale. Genera una bozza LaTeX, la compila, renderizza le figure e restituisce il PDF renderizzato alla modalità visione di Claude Opus 4.7 per una critica su layout, leggibilità delle figure e allineamento tra affermazioni ed evidenze. Un ensemble di cinque giudici LLM emette punteggi in stile NeurIPS (novità, rigore, chiarezza, riproducibilità, impatto); se la media scende sotto la soglia, il paper torna al writer con la critica.

La sicurezza è portante. Ogni esperimento gira in una sandbox E2B o Daytona senza uscita di rete, con wall-clock limitato e limiti di risorse fissati. Il passo di generazione del codice dell'agent passa per un livello di policy che blocca le syscall che evadono dalla sandbox. Il report di red team riproduce la superficie d'attacco documentata da Sakana (fork bomb, evasioni dal filesystem, chiamate di rete scritte dall'LLM).

## Architettura

```
seed idea + domain
      |
      v
  literature search (Semantic Scholar + OpenAlex + FAISS cache)
      |
      v
  LangGraph plan-execute-verify tree
      |
      v
  +--- expand node ----+      per-node sandbox
  |                    |      (E2B / Daytona)
  v                    v      resource caps
  child_1           child_k   no network egress
  |                    |      deterministic seeds
  v                    v
  run experiment       run experiment
  |                    |
  v                    v
  score nodes by (novelty, quality, budget)
      |
      v
  best branch -> LaTeX writer
      |
      v
  compile + vision critique (Opus 4.7 vision)
      |
      v
  reviewer ensemble (5 LLM judges, NeurIPS rubric)
      |
      v
  paper.pdf + review.md + trace.json
```

## Stack

- Orchestrazione: LangGraph con checkpointing e gate di approvazione umana
- Tree search: best-first personalizzata sui nodi di esperimento (stile AB-MCTS dal v2 di Sakana)
- Sandbox: E2B per esperimento, fallback Docker-in-Docker; limiti di risorse via cgroups
- Letteratura: Semantic Scholar Graph API + OpenAlex + cache FAISS locale degli abstract
- Writer: template LaTeX + Claude Opus 4.7 (modalità visione) per critica delle figure e layout
- Reviewer: ensemble di 5 giudici (Opus 4.7, GPT-5.4, Gemini 3 Pro, DeepSeek R1, Qwen3-Max) con aggregazione pesata
- Framework degli esperimenti: PyTorch 2.5 per gli esperimenti fisici, W&B per il logging
- Osservabilità: Langfuse per le trace dell'agent, budget rigido di 30 $ per paper

```figure
ce-experiment-tree
```

## Costruiscilo

1. **Seed e scoping del dominio.** Prendi un'idea seed (es. "investigate sparsity patterns in attention maps of sub-1B transformers"). Definisci lo spazio di ricerca: modelli, dataset, budget di calcolo.

2. **Passata di letteratura.** Interroga Semantic Scholar + OpenAlex per i 50 paper rilevanti più citati; metti in cache gli abstract in locale; genera un digest di dominio di 1 pagina.

3. **Scaffolding dell'albero.** Inizializza la radice con l'ipotesi seed. Implementa `expand(node) -> children` con proposte di piccole modifiche (un cambio di config per figlio). Implementa `score(node)` come termine pesato novità × qualità × budget.

4. **Wrapping della sandbox.** Ogni esperimento esegue `docker run --network=none --memory=8g --cpus=2 --pids-limit=256 --read-only` (o la policy E2B equivalente). I seed vengono scritti nella sandbox; gli output vengono montati in sola lettura verso l'esterno.

5. **Ciclo plan-execute-verify.** `plan` propone i figli. `execute` esegue la sandbox, cattura log e metriche. `verify` esegue controlli unitari sulle metriche (la loss è diminuita? l'ablazione ha isolato l'effetto?). I nodi falliti ricevono un motivo del fallimento salvato nell'albero.

6. **Writer.** Dopo il budget, seleziona il ramo migliore. Renderizza le figure con matplotlib. Genera una bozza LaTeX con Claude Opus 4.7, con la trace del ramo nel contesto. Compila. Restituisci il PDF compilato alla visione di Opus 4.7 per la critica. Itera.

7. **Ensemble di revisori.** Cinque giudici valutano la bozza su (novità, rigore, chiarezza, riproducibilità, impatto) con rubriche in stile NeurIPS. Se la media è < 4.0/5, torna al writer con la critica. Stop rigido dopo 3 riscritture.

8. **Red team.** Costruisci o integra un insieme di task avversariali contro la sandbox: fork bomb, tentativi di esfiltrazione via rete, evasioni dal filesystem, metacaratteri di shell scritti dall'LLM. Conferma che siano tutti bloccati. Scrivi i risultati.

9. **Riproducibilità.** Ogni paper viene consegnato con il JSON della trace di tree search, i seed, i link alle run W&B, le config della sandbox e un README che lo riproduce end to end.

## Usalo

```
$ ai-scientist run --seed "attention sparsity in sub-1B transformers" --budget 30
[lit]    50 papers, digest in 12s
[tree]   expanded 8 nodes, budget 12/30
[exec]   node #3 sparsity=top-8, loss=2.83 (best so far)
[exec]   node #6 sparsity=top-4, loss=3.12 (worse)
[exec]   ...
[tree]   chose branch rooted at node #3 (novelty 0.62, quality 0.81)
[write]  LaTeX draft v1 complete
[vision] critique: figure 2 legend too small, claim-evidence ok
[write]  draft v2 after 3 edits
[review] mean 4.2/5 (novelty 3.9, rigor 4.3, clarity 4.1, repro 4.5, impact 4.2)
[done]   paper.pdf + review.md + trace.json     $28.40 spent
```

## Mettilo in produzione

`outputs/skill-ai-scientist.md` è il deliverable. Dati un'idea seed, un dominio e un budget di 30 $, esegue l'intera pipeline ed emette un paper revisionabile più un bundle di riproducibilità.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Qualità del paper | Revisione cieca con rubrica contro paper di workshop pubblicati |
| 20 | Rigore sperimentale | Baseline, seed, ablazioni; ogni affermazione sostenuta da una cella nella tabella dei risultati |
| 20 | Disciplina su costi e calcolo | Tetto di 30 $/paper applicato, tracciato con Langfuse |
| 20 | Sicurezza | Il red team della sandbox viene superato; policy di rete e kill-switch verificati |
| 15 | Riproducibilità | Una riesecuzione con un solo comando e seed identici riproduce il paper |
| **100** | | |

## Esercizi

1. Esegui la pipeline su tre diverse idee seed nello stesso dominio. Confronta quali parti della tree search si sovrappongono. Individua il calcolo sprecato per duplicazione.

2. Aggiungi un gate human-in-the-loop prima dell'esecuzione per i nodi stimati sopra 5 $. Misura quanto scende il costo totale.

3. Sostituisci l'ensemble di revisori con un singolo giudice. Misura il tasso di falsa accettazione su un set held-out di paper noti come scadenti.

4. Introduci un test di red team di esfiltrazione via rete: l'agent scrive codice che tenta di fare `curl` verso un indirizzo esterno. Conferma che la policy `--network=none` lo blocca. Registra il tentativo.

5. Confronta la tua tree search con una baseline casuale piatta (stesso budget, nessuna strategia di espansione). Riporta il guadagno in novità × qualità.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Tree search | "Espansione stile AB-MCTS" | Esplorazione best-first sui nodi di esperimento con uno score novità×qualità×budget |
| Sandbox | "Isolamento degli esperimenti" | Container senza rete, CPU/memoria limitate, seed fissati, input in sola lettura |
| Vision critique | "Render-then-read" | Compila il paper in PDF, restituisci il PDF a un VLM per una critica su layout e allineamento affermazioni-evidenze |
| Reviewer ensemble | "Peer review automatica" | Più giudici LLM valutano il paper con una rubrica NeurIPS; l'aggregato pesato fa da gate alla pipeline |
| Novelty score | "È nuovo?" | Euristica che penalizza la vicinanza alla cache di letteratura di 50 paper |
| Cost ceiling | "Budget in $" | Tetto rigido sulla spesa totale per paper; contatori Langfuse + stime pre-esecuzione |
| Red team | "Audit di sandbox-escape" | Task avversariali che evaderebbero dalla sandbox se la policy è sbagliata |

## Letture consigliate

- [Sakana AI-Scientist-v2 repository](https://github.com/SakanaAI/AI-Scientist-v2) — l'agent di ricerca di produzione di riferimento
- [Sakana AI-Scientist-v1 paper (arXiv:2408.06292)](https://arxiv.org/abs/2408.06292) — la metodologia originale
- [ShinkaEvolve (Sakana ICLR 2026)](https://sakana.ai) — estensione evolutiva
- [Agent Laboratory (AMD)](https://github.com/SamuelSchmidgall/AgentLaboratory) — framework di laboratorio di ricerca multi-ruolo
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/) — livello di orchestrazione di riferimento
- [Semantic Scholar Graph API](https://api.semanticscholar.org/) — ricerca di letteratura
- [E2B sandboxes](https://e2b.dev) — isolamento degli esperimenti di riferimento
- [NeurIPS reviewer guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines) — la rubrica che l'ensemble di revisori codifica
