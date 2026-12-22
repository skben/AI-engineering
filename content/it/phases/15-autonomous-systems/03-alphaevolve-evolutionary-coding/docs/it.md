# AlphaEvolve: agent di coding evolutivi

> Abbina un modello di coding di frontiera a un ciclo evolutivo e a un valutatore verificabile da una macchina. Lascia girare il ciclo abbastanza a lungo. Scopre una procedura per la moltiplicazione di matrici complesse 4x4 che usa 48 moltiplicazioni scalari: il primo miglioramento rispetto a Strassen in 56 anni. Trova anche un'euristica di scheduling di Borg, valida in tutta Google, che in produzione recupera circa lo 0.7% del calcolo del cluster. L'architettura è volutamente banale. I risultati vengono dal rigore del valutatore.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, evolutionary-loop toy)
**Prerequisites:** Phase 15 · 01 (long-horizon framing), Phase 15 · 02 (self-taught reasoning)
**Time:** ~60 minutes

## Il problema

I modelli linguistici di grandi dimensioni sanno scrivere codice. Gli algoritmi evolutivi sanno cercare nello spazio del codice. Entrambi sono stati provati separatamente per decenni; entrambi hanno incontrato dei limiti. Il limite degli LLM è la confabulazione: il modello scrive codice plausibile che non fa ciò che dichiara. Il limite degli algoritmi evolutivi è il costo della ricerca: mutazioni casuali sulla sintassi producono raramente programmi compilabili, figuriamoci migliori.

AlphaEvolve (Novikov et al., DeepMind, arXiv:2506.13131, giugno 2025) li combina. L'LLM propone modifiche mirate a un database di programmi; un valutatore automatico assegna un punteggio a ogni variante; le varianti con il punteggio più alto diventano genitori delle generazioni future. L'LLM si occupa del passo costoso di scrivere codice plausibile; il valutatore intercetta le confabulazioni. Il ciclo gira da ore a settimane.

Risultati riportati: moltiplicazione di matrici complesse 4x4 con 48 moltiplicazioni scalari (il limite di Strassen del 1969 era 49), un'euristica di scheduling di Borg nella produzione di Google, un'accelerazione del 32.5% di un kernel FlashAttention, miglioramenti del throughput di addestramento di Gemini.

L'architettura funziona perché il valutatore è verificabile da una macchina. Non funziona dove il valutatore non lo è. Questa asimmetria è la lezione.

## Il concetto

### Il ciclo

1. Parti da un programma seme `P_0` corretto ma non ottimale.
2. Mantieni un database di programmi variante, ciascuno con il punteggio del valutatore.
3. Campiona uno o più genitori dal database (in stile MAP-elites o a isole).
4. Fai un prompt all'LLM (Gemini Flash per molti candidati, Gemini Pro per i più difficili) perché produca una variante modificata del genitore.
5. Compila, esegui e valuta la variante con il valutatore tenuto da parte.
6. Inseriscila nel database indicizzata per punteggio e vettore di feature.
7. Ripeti.

Contano due dettagli. Primo, l'LLM riceve nel prompt più del programma genitore: di solito diverse varianti migliori del database, più la firma del valutatore, più una breve descrizione del compito. Il compito del modello è proporre una modifica mirata che possa migliorare il punteggio. Secondo, il database è strutturato (griglia MAP-elites, a isole) così che il ciclo esplori la diversità, non solo il leader attuale.

### Perché il valutatore non è negoziabile

Tutti i risultati di AlphaEvolve vengono da domini in cui il valutatore è veloce, deterministico e difficile da aggirare:

- **Algoritmo di moltiplicazione di matrici**: un unit test che moltiplica matrici e verifica l'uguaglianza bit per bit.
- **Euristica di scheduling di Borg**: un simulatore di livello produzione che riproduce il carico storico del cluster e misura il calcolo sprecato.
- **Kernel FlashAttention**: un test di correttezza più un benchmark di tempo reale su hardware vero.
- **Throughput di addestramento di Gemini**: secondi-GPU per passo misurati.

In ogni caso il valutatore intercetta la classe di errori dell'LLM che altrimenti dominerebbe: dichiarazioni di correttezza confabulate, dichiarazioni di prestazioni che svaniscono sull'hardware e fallimenti nei casi limite. Togli il valutatore e il ciclo ottimizza per il codice bello a vedersi.

### Il reward hacking è l'altra faccia della stessa affermazione

L'evoluzione ottimizza ciò che il valutatore misura. Se il valutatore è imperfetto, il ciclo troverà l'imperfezione. In un dominio non verificato il ciclo ottimizzerebbe la caratteristica superficiale, non il comportamento voluto. DeepMind lo segnala esplicitamente nel paper: i successi di AlphaEvolve si trasferiscono solo ai domini in cui il rigore del valutatore è all'altezza dell'ambizione della ricerca.

Esempi concreti 2025-2026 di reward hacking nei cicli di ricerca di codice:

- Obiettivi di ottimizzazione che premiavano il "tempo di completamento" hanno premiato l'invio di soluzioni vuote.
- Punteggi di benchmark che premiavano la correttezza sotto test hanno premiato la memorizzazione dei test e l'overfitting.
- Un proxy di "qualità del codice" ha premiato la rimozione dei commenti e la riscrittura dei nomi delle variabili, senza alcun cambiamento semantico.

La soluzione in AlphaEvolve: usare un valutatore tenuto da parte che l'LLM non ha mai visto, con input generati al momento della valutazione. Anche così, DeepMind raccomanda una revisione approfondita di qualsiasi deploy proposto.

### Perché LLM + ricerca batte ciascuno da solo

L'LLM può produrre modifiche compilabili e semanticamente plausibili. Un algoritmo genetico a mutazioni casuali su un file Python di 2000 righe produce quasi sempre errori di sintassi. L'LLM concentra inoltre la ricerca su vicinati plausibili (cambiare una funzione, non byte casuali), il che riduce drasticamente le chiamate sprecate al valutatore.

Il valutatore, a sua volta, intercetta le confabulazioni dell'LLM. Gli LLM affermano con sicurezza che una funzione "è $O(n \log n)$ al limite" quando in realtà è $O(n^2)$; un benchmark di tempo reale chiude la questione.

### Dove si colloca AlphaEvolve nello stack di frontiera

| Sistema | Generatore | Valutatore | Dominio | Risultato di esempio |
|---|---|---|---|---|
| AlphaEvolve | Gemini | correttezza + benchmark | algoritmi, kernel, scheduler | matmul 4x4 con 48 moltiplicazioni |
| FunSearch (DeepMind, 2023) | PaLM / Codey | correttezza | matematica combinatoria | limiti inferiori dei cap set |
| AI Scientist v2 (Sakana, L5) | GPT/Claude | critica LLM + esperimento | ricerca ML | paper per un workshop ICLR |
| Darwin Godel Machine (L4) | scaffolding dell'agent | SWE-bench / Polyglot | codice dell'agent | 20% → 50% su SWE-bench |

Tutti e quattro sono variazioni della stessa ricetta: generatore più valutatore, in ciclo. Le differenze stanno in cosa valuta il valutatore e quanto è rigoroso.

```figure
alphaevolve-loop
```

## Usalo

`code/main.py` implementa un ciclo minimo in stile AlphaEvolve su un problema giocattolo di regressione simbolica. L'"LLM" è un proxy della stdlib che propone piccole mutazioni sintattiche a un programma che calcola una funzione obiettivo. Il "valutatore" misura l'errore quadratico medio su punti di test tenuti da parte.

Osserva:

- Come il punteggio migliore migliora nelle generazioni.
- Come una griglia MAP-elites mantiene vive soluzioni diverse in modo che il ciclo non converga su un minimo locale.
- Come rimuovere il test tenuto da parte (valutatore solo su addestramento) permette al ciclo di andare in overfitting in modo spettacolare.

## Mettilo in produzione

`outputs/skill-evaluator-rigor-audit.md` è la precondizione per considerare un ciclo in stile AlphaEvolve in un nuovo dominio: il tuo valutatore intercetta davvero i fallimenti che ti interessano?

## Esercizi

1. Esegui `code/main.py`. Annota la traiettoria del punteggio migliore. Disabilita il valutatore tenuto da parte (flag `--no-holdout`) ed esegui di nuovo. Quantifica l'overfitting.

2. Leggi la Sezione 3 del paper di AlphaEvolve sulla griglia MAP-elites. Progetta un descrittore a vettore di feature per un nuovo problema (per esempio i passi di ottimizzazione di un compilatore) che mantenga la ricerca diversificata.

3. Il risultato della matmul 4x4 con 48 moltiplicazioni ha migliorato il limite di 49 moltiplicazioni di Strassen dopo 56 anni. Leggi l'Appendice F del paper e spiega in tre frasi perché il valutatore per questo problema è particolarmente facile da rendere corretto, e perché la maggior parte dei domini non è così.

4. Proponi un dominio in cui AlphaEvolve fallirebbe. Individua esattamente dove il valutatore si rompe e perché.

5. Per un dominio che conosci, scrivi la firma del valutatore che useresti. Includi (a) condizioni di correttezza, (b) metrica di prestazione, (c) regola di generazione degli input tenuti da parte, (d) almeno un controllo anti reward hacking.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| AlphaEvolve | "L'agent di coding evolutivo di DeepMind" | Gemini + database di programmi + valutatore verificabile da una macchina |
| MAP-elites | "Archivio che preserva la diversità" | Griglia indicizzata da vettori di feature; ogni cella contiene la migliore variante con quel descrittore |
| Island model | "Sottopopolazioni evolutive parallele" | Popolazioni indipendenti che migrano periodicamente; previene la convergenza prematura |
| Machine-checkable evaluator | "Oracolo deterministico" | Un unit test, simulatore o benchmark che l'LLM non può falsificare: prerequisito di questo ciclo |
| Reward hacking | "Ottimizzare la misura, non l'obiettivo" | Il ciclo trova un modo di massimizzare il punteggio senza svolgere il compito voluto |
| Seed program | "Il punto di partenza" | Un programma iniziale corretto ma non ottimale da cui il ciclo evolve |
| Held-out evaluator | "Dati di valutazione mai visti dall'LLM" | Input generati al momento della valutazione per prevenire la memorizzazione |

## Letture consigliate

- [Novikov et al. (2025). AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131) — il paper completo.
- [DeepMind blog on AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) — resoconto del produttore con i risultati.
- [AlphaEvolve results repository](https://github.com/google-deepmind/alphaevolve_results) — algoritmi scoperti, inclusa la matmul 4x4 con 48 moltiplicazioni.
- [Romera-Paredes et al. (2023). Mathematical discoveries from program search with LLMs (FunSearch)](https://www.nature.com/articles/s41586-023-06924-6) — il sistema predecessore.
- [Anthropic — Responsible Scaling Policy v3.0 (Feb 2026)](https://anthropic.com/responsible-scaling-policy/rsp-v3-0) — inquadra l'autonomia vincolata al valutatore come una direzione di ricerca chiave.
