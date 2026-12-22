# Society of Mind e dibattito multi-agent

> La premessa di Minsky del 1986 — l'intelligenza è una società di specialisti — viene riscoperta ogni decennio. Nel 2023 Du et al. l'hanno trasformata in un algoritmo concreto: più istanze di LLM propongono risposte, leggono le risposte degli altri, criticano e aggiornano. Nel corso di N round convergono su un consenso che batte il CoT zero-shot e la reflection su sei task di ragionamento e fattualità. Contano due risultati: sia **più agent** sia **più round** contribuiscono in modo indipendente. La società batte il monologo di un singolo agent; lo scambio su più round batte il voto one-shot.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 04 (Primitive Model)
**Time:** ~60 minutes

## Problema

La self-consistency — campionare più volte un modello e prendere la risposta di maggioranza — è il miglioramento del ragionamento più economico che puoi aggiungere. Funziona, ma satura in fretta. Puoi raddoppiare i campioni senza vedere un altro salto significativo.

Il dibattito rompe la saturazione. Invece di N campioni indipendenti da un solo modello, N agent leggono il ragionamento l'uno dell'altro e rivedono. La correlazione tra i campioni scende (non sono più i.i.d.) e il punto di convergenza è spesso corretto dove il voto i.i.d. era sicuro e sbagliato.

## Concetto

### L'algoritmo di Du et al. 2023

Da arXiv:2305.14325 (ICML 2024):

1. Ognuno degli N agent produce una risposta iniziale alla domanda.
2. Per il round r = 2..R: a ogni agent vengono mostrate le risposte degli altri agent del round r-1 e gli viene chiesto "considerando queste, dai la tua risposta aggiornata."
3. Dopo R round, voto di maggioranza sulle risposte finali.

Il paper testa su MMLU, GSM8K, biografie, MATH e benchmark di fattualità. Il dibattito batte in modo costante CoT e Self-Reflection.

### Due manopole indipendenti

Ablation dello stesso paper:

- **Solo il numero di agent** (1 round, voto di maggioranza di N) batte il singolo agent nella maggior parte dei task, ma raggiunge un plateau.
- **Solo il numero di round** (1 agent che vede il proprio ragionamento precedente) aiuta appena — la nota debolezza della reflection.
- **Entrambi insieme** producono i grandi salti. Lo scambio su più round tra più agent guida il guadagno.

### Perché funziona

Due meccanismi:

1. **Esposizione al disaccordo.** Quando un agent vede la catena di ragionamento di un altro agent con una conclusione diversa, deve o giustificare o aggiornare. In ogni caso, il contesto del round r+1 è più ricco di quello del round r.
2. **Riduzione degli errori correlati.** Nella self-consistency tutti i campioni vengono dallo stesso modello, quindi gli errori sono correlati — fai la media fino a una risposta sbagliata con sicurezza. Modelli diversi o seed diversi decorrelano. *Punti di vista dibattuti* diversi decorrelano ancora di più.

### Dibattito eterogeneo

A-HMAD e i lavori successivi collegati usano *modelli di base diversi* per agent diversi. Llama + Claude + GPT che dibattono riducono il collasso da monocultura (Lesson 26), perché gli errori correlati di una famiglia di modelli non sono condivisi dalle altre.

Svantaggio: un modello debole che partecipa a un dibattito può trascinare il consenso verso la sua risposta sbagliata (vedi "Should we be going MAD?", arXiv:2311.17371).

### NLSOM — l'estensione a 129 agent

Zhuge et al. ("Mindstorms in Natural Language-Based Societies of Mind," arXiv:2305.17066) hanno scalato questa idea a società di 129 membri. Il risultato: specializzazione e auto-organizzazione emergono con la scala, e il sistema supera il singolo agent su compiti come il visual question answering.

### Modalità di fallimento

- **Cascata di sycophancy.** Tutti gli agent si rimettono a quello che suona più sicuro. Il dibattito collassa sulla voce più forte. Aiuta il prompting per ruoli avversariali ("un agent deve sostenere la posizione opposta").
- **Deriva del tema.** I dibattiti su molti round si allontanano dalla domanda originale. Mitigazione: reinserisci la domanda a ogni round.
- **Esplosione del calcolo.** N agent × R round = N·R chiamate LLM, ciascuna con un contesto che cresce. Un dibattito con 5 agent e 5 round sono 25 chiamate a contesto crescente. Il costo per domanda può superare 10× quello di una singola chiamata CoT.

```figure
multi-agent-debate
```

## Costruiscilo

`code/main.py` esegue un dibattito 3 agent × 3 round su una domanda di matematica in cui ogni agent parte da una risposta diversa (forse sbagliata). Gli agent sono scriptati — ognuno si "aggiorna" mediando le risposte dei vicini pesate da una confidenza scriptata. La convergenza è visibile nel log round per round.

La demo mostra due effetti chiave:

- Un singolo round di scambio avvicina gli agent alla risposta corretta.
- I round extra dopo il round 2 mostrano rendimenti decrescenti (coerente con il plateau di Du et al.).

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

## Usalo

`outputs/skill-debate-configurator.md` configura un dibattito per un nuovo compito: numero di agent, numero di round, eterogeneità (stesso modello o misto), assegnazione dei ruoli (simmetrico o con uno avversariale). Stima anche il costo in token prima di eseguire.

## Mettilo in produzione

Se metti in produzione il dibattito:

- **Limita i round a 3.** Du et al. mostrano che 3 round catturano la maggior parte del guadagno. Di più è costo, non qualità.
- **Limita gli agent a 5.** Oltre 5, dominano il gonfiore del contesto e il costo.
- **Eterogeneo per default.** Almeno due modelli di base diversi nel pool.
- **Slot avversariale.** Un agent a cui viene chiesto di dissentire comunque. Rompe la sycophancy.
- **Registra ogni round.** I sistemi di dibattito che nascondono i round intermedi non si possono né debuggare né sottoporre ad audit.

## Esercizi

1. Esegui `code/main.py`, poi imposta il numero di round a 5 e osserva i rendimenti decrescenti. A quale round la convergenza aggiuntiva si ferma?
2. Aggiungi un quarto agent con un ruolo avversariale: dissente sempre dalla maggioranza corrente. Questo rompe o migliora la convergenza?
3. Traccia (stampa) il punteggio di accordo per round (frazione di agent sulla risposta di maggioranza). Quando raggiunge 1.0, ed è equivalente a "corretto"?
4. Leggi le ablation della Sezione 4 di Du et al. Replica il risultato "solo agent" contro "solo round" contro "entrambi" usando questo codice.
5. Leggi "Should we be going MAD?" (arXiv:2311.17371) ed elenca due varianti di dibattito oltre il round-robin — per esempio guidato da un giudice, chain-of-debate, avversariale.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Society of Mind | "L'idea di Minsky" | L'intelligenza come specialisti che interagiscono; l'impostazione del 1986 oggi resa operativa tramite il dibattito tra LLM. |
| Dibattito multi-agent | "Gli agent discutono" | N agent propongono, si criticano a vicenda, rivedono su R round, voto di maggioranza. |
| Consenso | "Sono d'accordo" | Non è verità epistemica — è solo la frazione sulla risposta di maggioranza. Può essere sbagliato con sicurezza. |
| Round | "Passi di scambio" | Un round = ogni agent legge gli altri e si aggiorna una volta. |
| Dibattito eterogeneo | "Mescola famiglie di modelli" | Usare modelli di base diversi per decorrelare gli errori. |
| Cascata di sycophancy | "Tutti concordano con quello rumoroso" | Fallimento del dibattito in cui gli agent si rimettono all'agent più sicuro a prescindere dalla correttezza. |
| NLSOM | "Società da 129 agent" | Natural-language society of mind; la versione scalata di Zhuge et al. |
| Errore correlato | "Stesso modello, stesso bug" | Perché la self-consistency satura; il dibattito tra punti di vista diversi decorrela. |

## Letture consigliate

- [Du et al. — Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325) — il paper di riferimento, ICML 2024
- [Zhuge et al. — Mindstorms in Natural Language-Based Societies of Mind](https://arxiv.org/abs/2305.17066) — NLSOM da 129 agent
- [Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs](https://arxiv.org/abs/2311.17371) — benchmark delle varianti di dibattito
- [Debate project page](https://composable-models.github.io/llm_debate/) — codice, demo e dettagli delle ablation di Du et al.
