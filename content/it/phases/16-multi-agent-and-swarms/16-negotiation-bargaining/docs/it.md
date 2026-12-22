# Negoziazione e contrattazione

> Gli agent negoziano risorse, prezzi, allocazioni di task e condizioni. Il quadro dei benchmark 2026 è chiaro: NegotiationArena (arXiv:2402.05863) mostra che gli LLM possono migliorare i payoff di circa il 20% tramite la manipolazione di persona ("disperazione"); "Measuring Bargaining Abilities" (arXiv:2402.15813) mostra che il compratore è più difficile del venditore e che la scala non aiuta: il loro **OG-Narrator** (generatore di offerte deterministico + narratore LLM) ha portato il tasso di accordi dal 26.67% all'88.88%; la Large-Scale Autonomous Negotiation Competition (arXiv:2503.06416) ha eseguito ~180k negoziazioni e ha trovato che gli agent che **nascondono la chain-of-thought** vincono perché nascondono il ragionamento alle controparti; Bhattacharya et al. 2025, sulle metriche dell'Harvard Negotiation Project, hanno classificato Llama-3 come il più efficace, Claude-3 aggressivo e GPT-4 il più equo. Questa lezione implementa il Contract Net Protocol (l'antenato FIPA, Lezione 02), collega un compratore/venditore in stile LLM, esegue una scomposizione in stile OG-Narrator e misura come cambia il tasso di accordi con ogni scelta strutturale.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 02 (FIPA-ACL Heritage), Phase 16 · 09 (Parallel Swarm Networks)
**Time:** ~75 minutes

## Problema

Due agent devono accordarsi su un prezzo. Lasciati a se stessi, con soli prompt in linguaggio naturale, gli LLM del 2024-2026 chiudono accordi con tassi sorprendentemente bassi (~27% su contrattazioni strettamente parametrizzate in arXiv:2402.15813). La scala non risolve: GPT-4 non è strutturalmente migliore di GPT-3.5 nella contrattazione; è migliore nel *linguaggio* della contrattazione.

Il problema di fondo è che gli LLM confondono due compiti: decidere l'offerta e narrare l'offerta. OG-Narrator li ha separati: un generatore di offerte deterministico calcola le mosse numeriche; l'LLM si limita a narrare. Il tasso di accordi salta a ~89%.

Questo rispecchia un risultato classico del multi-agent: vince chi separa il meccanismo dal livello di comunicazione. Il Contract Net Protocol (FIPA, 1996; Smith, 1980) è il meccanismo di riferimento per i mercati di task. Inserisci un LLM nello slot della narrazione e ottieni un moderno mercato di task basato su LLM.

## Concetto

### Contract Net, in un paragrafo

Il Contract Net Protocol di Smith (1980): un **manager** trasmette in broadcast una **call for proposals (cfp)**; i **bidder** rispondono con messaggi **propose** che contengono le loro offerte; il manager sceglie un vincitore e invia **accept-proposal** al vincitore e **reject-proposal** agli altri. Il vincitore esegue il lavoro. Messaggio opzionale: **refuse** (il bidder rifiuta di fare una proposta). FIPA lo ha codificato come protocollo di interazione `fipa-contract-net`.

### Perché OG-Narrator vince

"Measuring Bargaining Abilities of Language Models" (arXiv:2402.15813) ha osservato che:

- Gli LLM spesso infrangono le regole della contrattazione (offrono prezzi privi di senso, ignorano la ZOPA della controparte).
- Ancorano male (accettano prime offerte sfavorevoli; fanno controfferte a cifre simboliche anziché strategiche).
- La sola scala non risolve questi problemi. I modelli più grandi producono un linguaggio più plausibile con un errore strategico simile.

La scomposizione OG-Narrator:

```
           ┌──────────────────┐        ┌──────────────────┐
  state  → │ offer generator  │ price → │  LLM narrator    │ → message
           │  (deterministic) │        │  (writes the     │
           │                  │        │   human-style    │
           └──────────────────┘        │   accompaniment) │
                                       └──────────────────┘
```

Il generatore di offerte è una strategia di negoziazione classica: un modello di contrattazione di Rubinstein, una strategia di Zeuthen o un semplice tit-for-tat sul prezzo. L'LLM narra. Il messaggio contiene il prezzo deterministico e la cornice in linguaggio naturale.

Il tasso di accordi salta perché:
- I prezzi restano nella zona di contrattazione.
- Gli ancoraggi sono strategici, non emotivi.
- L'LLM fa ciò che sa fare bene: scrivere.

### Risultati di NegotiationArena

arXiv:2402.05863 fornisce il benchmark canonico. Risultati principali:

- Gli LLM possono migliorare i payoff di ~20% adottando persone ("I am desperate to sell this by Friday"): la manipolazione di persona è una tattica reale.
- Gli agent equi/cooperativi sono sfruttati da quelli avversari; la difesa richiede un contro-posizionamento esplicito.
- Gli accoppiamenti simmetrici convergono verso esiti iniqui in circa il 40% degli scenari del benchmark.

Non significa "gli LLM sono cattivi negoziatori". Significa "gli LLM negoziano troppo come gli esseri umani, comprese le parti sfruttabili".

### Occultamento della chain-of-thought

La Large-Scale Autonomous Negotiation Competition (arXiv:2503.06416) ha eseguito ~180k negoziazioni su molte strategie LLM. I vincitori nascondevano il ragionamento alle controparti:

- Se un agent scrive "I will only go to $75; my reservation price is $70" in uno scratchpad pubblicamente visibile, l'avversario lo legge.
- I vincitori calcolano la strategia in privato; il canale di output contiene solo l'offerta e la narrazione minima richiesta.

È un'eco nel 2026 della teoria dei giochi classica (Aumann 1976 su razionalità e informazione): rivelare la tua valutazione privata costa payoff. Gli LLM non lo intuiscono e scrivono volentieri le loro soglie di riserva in tracce di ragionamento che diventano visibili alla controparte.

Lezione di ingegneria: separa il contesto dello scratchpad privato dal contesto dei messaggi pubblici. Non è opzionale.

### Bhattacharya et al. 2025: classifica dei modelli

Sulle metriche dell'Harvard Negotiation Project (negoziazione di principio, rispetto della BATNA, reciprocità degli interessi):

- **Llama-3** è stato il più efficace nel chiudere accordi (tasso di accordi + payoff).
- **Claude-3** è stato il negoziatore più aggressivo (ancoraggi alti, concessioni tardive).
- **GPT-4** è stato il più equo (varianza minore del payoff tra gli accoppiamenti).

È un'istantanea del 2025. Il punto non è quale modello vinca ad aprile 2026, ma che modelli di base diversi hanno stili di negoziazione persistenti. Gli ensemble eterogenei (Lezione 15) lo includono come fonte di diversità.

### Allocazione dei task via Contract Net + LLM

Il riuso moderno del Contract Net per il multi-agent LLM:

1. L'agent manager scompone un task in unità.
2. Trasmette in broadcast una `cfp` con la descrizione del task agli agent worker.
3. Ogni worker restituisce un'offerta: `(price, eta, confidence)` dove il prezzo può essere token, unità di calcolo o dollari.
4. Il manager sceglie i vincitori (uno o più, a seconda del task) e assegna.
5. I worker respinti sono liberi di fare offerte per altri task.

Scala bene ben oltre i 100 worker perché la coordinazione è broadcast-e-risposta, non una chat sincrona. Usato in produzione: i pattern di orchestrazione di Microsoft Agent Framework, alcune implementazioni LangGraph.

### LLM-Stakeholders Interactive Negotiation

NeurIPS 2024 (https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf) introduce giochi multi-parte con punteggio, con **punteggi segreti** e **soglie minime di accettazione**. Ogni stakeholder ha utilità private; l'LLM deve dedurle dai messaggi. È la generalizzazione della contrattazione a due parti alla formazione di coalizioni a N parti. Rilevante per i mercati di task in produzione con worker dalle capacità eterogenee.

### La regola narrazione-contro-meccanismo

In tutti i benchmark di negoziazione del 2024-2026 la regola ingegneristica costante è:

> Lascia che l'LLM narri. Non lasciare che l'LLM calcoli l'offerta.

Se l'offerta deve essere un numero (prezzo, ETA, quantità), generalo in modo deterministico dallo stato della negoziazione e fai produrre all'LLM la cornice. Se l'offerta deve essere una struttura di proposta (scomposizione del task, assegnazione dei ruoli), lascia che l'LLM la rediga, ma validala rispetto a uno schema e controlla i vincoli prima di inviarla.

```figure
a5-og-narrator
```

## Costruiscilo

`code/main.py` implementa:

- `ContractNetManager`, `ContractNetTask`, `Bid`: manager + bidder, cfp in broadcast, raccolta delle proposte, assegnazione.
- `og_narrator_bargain(state, rng)`: compratore OG-Narrator, con concessione deterministica in stile Zeuthen verso il punto medio.
- `seller_response(state, rng)`: policy deterministica di controfferta del venditore (la ground truth strutturale per entrambi gli stili).
- `naive_llm_bargain(state, rng)`: simula un contrattatore interamente LLM: sceglie prezzi con alta varianza, spesso fuori dalla ZOPA.
- Misura: tasso di accordi su 1000 prove, con prezzi di riserva nuovi campionati a ogni prova.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: tasso di accordi dell'LLM ingenuo ~65-75%; tasso di accordi di OG-Narrator ~85-95%; il divario di 15-25 punti è il vantaggio strutturale di separare la generazione delle offerte dalla narrazione. In più, un esempio di allocazione in un mercato di task Contract Net con tre bidder e un task.

## Usalo

`outputs/skill-bargainer-designer.md` progetta un protocollo di contrattazione: chi genera le offerte (deterministico o LLM), chi narra, come gli scratchpad privati si separano dai messaggi pubblici e come si monitora il tasso di accordi.

## Mettilo in produzione

Checklist di contrattazione in produzione:

- **Scratchpad separato.** Lo stato privato non raggiunge mai il contesto della controparte. Non è negoziabile.
- **Generazione deterministica delle offerte.** Prezzi, quantità, ETA: calcolali, non farli generare da un prompt.
- **Valida tutte le offerte in ingresso** rispetto a uno schema. Respingi le offerte fuori dalla ZOPA al confine del protocollo.
- **Limita i round.** Massimo 3-5 round; in caso di stallo, passa a un mediatore.
- **Misura continuamente tasso di accordi e varianza del payoff.** Un tasso di accordi in calo è un sintomo, spesso di deriva del prompt o di un attacco lato controparte.
- **Registra tutte le proposte respinte** con la motivazione deterministica. Per i manager Contract Net, i bidder perdenti devono capire perché.

## Esercizi

1. Esegui `code/main.py`. Conferma che OG-Narrator batte l'LLM ingenuo sul tasso di accordi. Di quanto?
2. Implementa il **miglioramento del payoff basato su persona** (arXiv:2402.05863): il compratore adotta una persona "disperato di comprare questa settimana" solo nella narrazione, con il generatore di offerte invariato. Cambiano il tasso di accordi o il payoff?
3. Implementa l'**occultamento** della chain-of-thought: mantieni una stringa di scratchpad privato che non viene passata alla controparte. Cosa succede se la fai trapelare per errore (simula scambiando i canali)?
4. Estendi il Contract Net a un'asta con N bidder e prezzo di riserva. Quando tutte le offerte superano la riserva, come decide il manager tra prezzo più basso e qualità più alta? Quale regola di assegnazione scegli e perché?
5. Leggi Bhattacharya et al. 2025 sulle metriche dell'Harvard Negotiation Project. Implementa due contrattatori con stili diversi (aggressivo contro equo). Misura la varianza del payoff con accoppiamenti simmetrici e asimmetrici.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Contract Net | "Mercato di task" | Smith 1980, FIPA 1996. cfp + propose + accept/reject. Il mercato di task canonico. |
| ZOPA | "Zone of possible agreement" | Sovrapposizione tra il massimo del compratore e il minimo del venditore. Le offerte fuori da essa non possono chiudersi. |
| BATNA | "Best alternative to a negotiated agreement" | Il tuo ripiego se questo accordo fallisce. Fissa il tuo prezzo di riserva. |
| OG-Narrator | "Offer generator + narrator" | Scomposizione: offerta deterministica, narrazione LLM. |
| Zeuthen strategy | "Concessione che minimizza il rischio" | Generatore di offerte classico che concede in base ai limiti di rischio. |
| Rubinstein bargaining | "Equilibrio a offerte alternate" | Modello di teoria dei giochi per la contrattazione a orizzonte infinito con sconto. |
| CoT concealment | "Nascondi il tuo ragionamento" | I vincitori in arXiv:2503.06416 hanno tenuto scratchpad privati; il canale pubblico mostra solo l'offerta. |
| Persona manipulation | "Posturing emotivo" | arXiv:2402.05863: ~20% di guadagno di payoff con persone di disperazione/urgenza. |

## Letture consigliate

- [NegotiationArena](https://arxiv.org/abs/2402.05863) — il benchmark; risultati su manipolazione di persona e sfruttamento
- [Measuring Bargaining Abilities of Language Models](https://arxiv.org/abs/2402.15813) — OG-Narrator e il risultato compratore-più-difficile-del-venditore
- [Large-Scale Autonomous Negotiation Competition](https://arxiv.org/abs/2503.06416) — ~180k negoziazioni; vince l'occultamento della chain-of-thought
- [LLM-Stakeholders Interactive Negotiation (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf) — giochi multi-parte con punteggio e utilità segrete
- [Smith 1980 — The Contract Net Protocol](https://ieeexplore.ieee.org/document/1675516) — il meccanismo classico, IEEE Transactions on Computers
