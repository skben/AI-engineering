# Inferenza asincrona e Hogwild!

> La speculative decoding (Fase 10 · 15) parallelizza i token all'interno di una sola sequenza. I framework multi-agent parallelizzano tra sequenze intere, ma impongono un coordinamento esplicito (votazioni, suddivisione in sotto-task). Hogwild! Inference (Rodionov et al., arXiv:2504.06261) fa qualcosa di diverso: esegue N istanze dello stesso LLM in parallelo su una KV cache CONDIVISA. Ogni worker vede subito i token generati da tutti gli altri. I moderni modelli di ragionamento, come QwQ e DeepSeek-R1, riescono a coordinarsi da soli attraverso quella cache condivisa, senza alcun fine-tuning. L'approccio è sperimentale, ma apre un asse del tutto nuovo di parallelismo nell'inferenza, ortogonale alla spec decode. In questa lezione implementi un simulatore Hogwild! a due worker in Python stdlib e capisci perché la collaborazione sulla cache condivisa emerge dalle capacità di ragionamento del modello esistente.

**Type:** Build
**Languages:** Python (stdlib), Rust
**Prerequisites:** Phase 10 · 12 (inference optimization), Phase 10 · 15 (speculative decoding)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere le tre topologie comuni di LLM paralleli (votazione, sotto-task, Hogwild!) e indicare quali problemi affronta ciascuna.
- Enunciare l'impostazione di base di Hogwild!: più worker, una sola KV cache condivisa, coordinamento emergente tramite self-prompting.
- Calcolare lo speedup in tempo reale di Hogwild! in funzione del numero di worker `N`, del parallelismo a livello di task `p` e dell'overhead di coordinamento `c`.
- Implementare un simulatore Hogwild! a due worker su un problema giocattolo e osservare la divisione emergente del lavoro.

## Il problema

I moderni LLM risolvono i problemi difficili producendo lunghe catene di ragionamento: 5000 token di logica passo per passo sono normali, e sui problemi di matematica profondi si arriva a decine di migliaia di token. Con 35 token/sec di decodifica su un modello da 70B, 50k token richiedono 24 minuti. Il modello non è certo interattivo.

La speculative decoding (Fase 10 · 15) ti dà uno speedup di 3-5x parallelizzando all'interno di una sola sequenza. Oltre quel punto, la dipendenza sequenziale della decodifica autoregressiva è il limite invalicabile. Ogni nuovo token dipende da tutti i token precedenti.

La domanda ovvia: possiamo parallelizzare tra sequenze diverse? Eseguire più copie dello stesso modello sullo stesso problema, farle cooperare, farle dividere il lavoro?

I lavori precedenti: ensemble a votazione (esegui N modelli, scegli la risposta di maggioranza), tree-of-thought (ramifica i percorsi di ragionamento e li ricombina) e framework multi-agent (assegna un sotto-task a ogni agent, usa un coordinatore). Tutti aiutano in specifici domini di task. Tutti introducono però un meccanismo di coordinamento esplicito: regole di voto, logica di branch-and-prune, protocolli di messaggistica tra agent.

Hogwild! Inference segue un'altra strada. N worker condividono una singola KV cache. Ogni worker vede subito i token generati da tutti gli altri, come se fossero parte del proprio contesto. I worker, senza alcun addestramento o fine-tuning, capiscono da soli come dividersi il lavoro. I moderni modelli di ragionamento (QwQ, DeepSeek-R1, la modalità di ragionamento della famiglia Claude) sanno leggere la cache condivisa e dire cose come "Vedo che il worker 2 ha già gestito il caso base, quindi mi occupo del passo induttivo."

Lo speedup dipende dal carico di lavoro ed è sperimentale ad aprile 2026. Ma l'idea vale la pena di essere conosciuta, perché apre un nuovo asse di parallelismo nell'inferenza.

## Il concetto

### L'impostazione

Inizializza N processi worker, tutti con lo stesso LLM. Invece di una KV cache per worker, mantieni UNA cache condivisa. Quando il worker `i` genera il token `t_j`, il token viene scritto nella cache condivisa alla posizione successiva. Quando il worker `k` esegue il passo seguente, legge lo stato corrente della cache (che include tutto ciò che gli N worker hanno generato finora).

Ad ogni passo i worker si contendono la scrittura dei token. Non esiste un indice di posizione per worker: la cache è un'unica sequenza in crescita. L'ordine è determinato dal momento di arrivo della scrittura.

### Perché il coordinamento emerge

I worker condividono un prompt. In genere qualcosa come "Sei una delle N istanze che lavorano insieme su questo problema. Ogni istanza legge la memoria condivisa e può vedere ciò che hanno scritto le altre. Evita il lavoro ridondante." Il prompt più la cache condivisa bastano. I modelli di ragionamento leggono la cache, notano quali parti del problema sono già state tentate e (spesso ma non sempre) passano alle parti inesplorate.

Il paper su Hogwild! (Rodionov et al., 2025) riporta osservazioni come queste:

- I worker formulano piani e li comunicano agli altri worker tramite la cache.
- I worker notano errori nel ragionamento degli altri worker e li segnalano.
- I worker si adattano quando un piano fallisce e propongono alternative.
- Se li si invita a controllare la ridondanza, i worker la rilevano e cambiano strada.

Niente di tutto questo richiede fine-tuning. Il comportamento emergente nasce dalle capacità di ragionamento che il modello ha già.

### Il nome

Il nome del paper richiama Hogwild! SGD (Recht et al., 2011), un ottimizzatore ad aggiornamenti asincroni. L'analogia: i worker asincroni di SGD scrivono tutti su un vettore di parametri condiviso; i worker di Hogwild! Inference scrivono tutti su una KV cache condivisa. Entrambi si affidano alla convergenza empirica anziché a garanzie di sincronizzazione.

### RoPE rende il tutto praticabile

I Rotary Position Embedding (RoPE, Su et al. 2021) codificano l'informazione di posizione tramite una rotazione nei vettori Q e K. Poiché il punteggio di attenzione tra una query ruotata e una chiave ruotata dipende solo dalla loro distanza relativa, un intero blocco di voci in cache può spostarsi a un nuovo offset senza ricalcolo: si ruota la query invece di ruotare di nuovo ogni chiave in cache. Hogwild! Inference lo fa una volta per blocco di cache: per una query in posizione `i_q` e un blocco che inizia in `i_k` nella vista di quel worker, la query viene ruotata della distanza relativa `i_q - i_k`. È così che ogni worker vede i blocchi della cache condivisa nel proprio ordine. Il trucco funziona per uno spostamento uniforme di un blocco contiguo. Spostare singoli token in posizioni diverse cambierebbe le loro rotazioni e richiederebbe comunque un ricalcolo.

In un modello con posizioni apprese o assolute, Hogwild! richiederebbe l'invalidazione della cache a ogni scrittura concorrente. RoPE permette alla cache di restare stabile.

### Matematica del tempo reale

Sia `T_serial` il tempo che un singolo worker impiega per risolvere il problema da solo. Sia `p` la frazione parallelizzabile a livello di task. Sia `c` l'overhead di coordinamento per passo (leggere la cache estesa, decidere cosa scrivere).

Tempo con un solo worker: `T_serial`.
Tempo di Hogwild! con N worker, se il coordinamento è gratuito: `T_serial * ((1 - p) + p / N)`. È la classica legge di Amdahl.
Con l'overhead di coordinamento: `T_serial * ((1 - p) + p / N) + c * steps_per_worker`.

Perché un worker sia produttivo, `c` deve essere piccolo rispetto al tempo di decodifica per passo. Sui modelli di ragionamento che producono più di 5k token, i worker possono permettersi centinaia di token di overhead di coordinamento e restare comunque in vantaggio. Nei task di chat brevi il coordinamento domina e Hogwild! è peggiore della versione seriale.

### Esempio concreto

Problema di ragionamento: 10k token di chain-of-thought. Supponi che il problema abbia `p = 0.7` di contenuto parallelizzabile (strategie di dimostrazione diverse, analisi dei casi diverse) e `c = 200` token di overhead di coordinamento per worker. Con `N = 4` worker:

- Tempo seriale: 10000 passi di decodifica.
- Tempo Hogwild!: 10000 * (0.3 + 0.7 / 4) + 200 * 4 = 10000 * 0.475 + 800 = 5550 passi di decodifica.
- Speedup: 10000 / 5550 = 1.8x.

È modesto. Ma sui problemi di ragionamento più lunghi (50k token) l'overhead di coordinamento si ammortizza e lo speedup arriva a 2.5-3x. Hogwild! è l'equivalente, per l'inferenza, del parallelismo a livello di thread in un linguaggio che ti lascia scrivere codice multi-thread in modo naturale.

### Quando usare Hogwild!

- Problemi di ragionamento lunghi (migliaia di token) in cui il task si può parallelizzare su sotto-obiettivi indipendenti.
- Modelli di ragionamento addestrati a pensare passo per passo. I modelli senza ragionamento non si autocoordinano bene.
- Deploy su un singolo nodo con abbastanza VRAM per contenere la cache condivisa più N processi worker. La cache è condivisa, ma ogni worker ha la propria memoria per le attivazioni.

### Quando non usarlo

- Chat interattiva breve. L'overhead di coordinamento domina.
- Task che non si parallelizzano (una singola dimostrazione lineare, una singola compilazione). N=1 è il massimo.
- Modelli senza ragionamento. Non emerge alcun coordinamento.
- Deploy multi-nodo. La cache condivisa richiede una sincronizzazione tra worker molto veloce. All'interno di un nodo va bene; tra nodi diversi è un disastro di latenza.

### Lo stato sperimentale

Ad aprile 2026 Hogwild! è un metodo di ricerca con un'implementazione PyTorch open source. Non c'è stata adozione in produzione. Tre ostacoli:

1. La gestione di una KV cache condivisa tra processi concorrenti è un lavoro di ingegneria tutt'altro che banale.
2. Il coordinamento emergente dipende dal task; i benchmark sono ancora in costruzione.
3. Gli speedup sono modesti rispetto a quanto offre già la speculative decoding; le due tecniche si possono combinare, ma l'ingegneria combinata è un ulteriore strato.

Vale la pena conoscerlo. Vale la pena sperimentarlo. Non vale ancora la pena puntarci un prodotto.

```figure
continuous-batching
```

## Costruiscilo

`code/main.py` implementa un simulatore Hogwild! giocattolo:

- Due processi worker, ciascuno un "LLM" deterministico che produce una tra diverse categorie di token (work-token, observe-token, coordinate-token) con probabilità note.
- Una cache condivisa (semplicemente una lista di token) che entrambi i worker leggono e scrivono.
- Una semplice logica di coordinamento: quando un worker vede che l'altro ha già prodotto abbastanza work-token in una categoria, ne sceglie un'altra.

Il simulatore gira per un budget fisso di passi e riporta:

- Il totale dei work-token prodotti.
- Il tempo reale totale (numero di passi dei worker).
- Lo speedup effettivo rispetto a un singolo worker.
- Una traccia di quale worker ha scritto quale token.

### Passo 1: la cache condivisa

Una lista a cui entrambi i worker aggiungono elementi. In un'implementazione reale ci sarebbe un semplice locking (`threading.Lock` di Python); noi lo simuliamo con un contatore.

### Passo 2: il ciclo del worker

A ogni passo, ciascun worker:

- Legge la cache condivisa corrente.
- Decide quale categoria di token scrivere in base a ciò che c'è già.
- Scrive un token.

### Passo 3: l'euristica di coordinamento

Se la categoria X ha già K token nella cache e la categoria che il worker intendeva scrivere è X, il worker passa alla categoria Y. È un surrogato giocattolo del comportamento dei modelli di ragionamento: "noto che questo è già coperto, faccio altro."

### Passo 4: speedup misurato

Esegui il simulatore con N=1 worker e con N=2 worker, con lo stesso budget totale di passi. Conta i work-token prodotti. N=2 dovrebbe produrre circa 1.5-1.8x work-token in più grazie alla divisione del lavoro guidata dal coordinamento.

### Passo 5: metti sotto stress il coordinamento

Riduci la sensibilità dell'euristica di coordinamento. Esegui di nuovo. Osserva che, senza un buon coordinamento, N=2 produce in modo ridondante gli stessi token e lo speedup scende sotto 1. Corrisponde a quanto osservato nel paper: il trucco funziona solo se i worker hanno la capacità di ragionamento per autocoordinarsi.

## Usalo

L'integrazione di Hogwild! in produzione, ad aprile 2026, è di livello ricerca. L'implementazione di riferimento di Yandex/HSE/IST è basata su PyTorch e punta a configurazioni multi-processo su singolo nodo con i modelli DeepSeek-R1 e QwQ.

Percorso pragmatico di adozione:

1. Fai il profiling del tuo carico di task di ragionamento. Misura la frazione di token esplorativi (più strategie, analisi dei casi, ricerca) rispetto a quelli lineari.
2. Se prevale l'esplorazione, esegui un esperimento Hogwild! con due worker. Misura il miglioramento del tempo reale.
3. Se il miglioramento è sotto 1.3x, sei nel regime dominato dal coordinamento. Torna a un singolo worker.
4. Se il miglioramento è sopra 1.5x, passa a N=4 e misura di nuovo. I rendimenti decrescenti arrivano di solito intorno a N=4-8.

Combinalo con la speculative decoding: ogni worker Hogwild! può usare la spec decode in modo indipendente. I due speedup si moltiplicano (all'incirca), portando una spec decode 3x e un Hogwild! 1.8x a un 5.4x effettivo rispetto alla decodifica naive con un solo worker.

## Mettilo in produzione

Questa lezione produce `outputs/skill-parallel-inference-router.md`. Dato il profilo di un carico di ragionamento (budget di token, profilo di parallelismo del task, famiglia di modelli, target di deploy), instrada tra le strategie di votazione, tree-of-thought, multi-agent, Hogwild! e speculative decoding.

## Esercizi

1. Esegui `code/main.py` con le impostazioni predefinite. Conferma che la configurazione Hogwild! con N=2 produce più work-token della baseline con N=1 nello stesso tempo reale.

2. Riduci la forza dell'euristica di coordinamento (imposta `coordination_weight=0.1`). Esegui di nuovo. Mostra che lo speedup crolla. Spiega perché: i worker duplicano lo sforzo quando non riescono a coordinarsi.

3. Calcola lo speedup atteso di Hogwild! per un task di ragionamento da 50k token con `p=0.8, c=500` e N=4 worker. Fai lo stesso per un task di chat da 1k token con `p=0.3, c=200` e N=4. Perché uno è un vantaggio e l'altro una perdita?

4. Leggi la Sezione 4 del paper su Hogwild! (valutazione preliminare). Individua le due modalità di fallimento riportate dagli autori. Descrivi come un prompt di coordinamento migliore potrebbe attenuare ciascuna.

5. Combina Hogwild! con la speculative decoding nel giocattolo: ogni worker usa internamente una spec-decode a 2 token. Riporta lo speedup moltiplicativo. Quale problema di contabilità sorge quando due worker vogliono estendere lo stesso prefisso della cache condivisa?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Hogwild! | "Worker paralleli, cache condivisa" | N istanze dello stesso LLM eseguite in contemporanea con una sola KV cache condivisa; coordinamento emergente tramite self-prompting |
| KV cache condivisa | "Il mezzo di coordinamento" | Un unico buffer KV in crescita che tutti i worker leggono e scrivono; permette la visibilità immediata dei token tra i worker |
| Coordinamento emergente | "Nessun addestramento necessario" | Gli LLM capaci di ragionare possono leggere la cache condivisa e dividersi il lavoro senza fine-tuning né protocollo esplicito |
| Overhead di coordinamento (c) | "Token spesi per orientarsi" | Il costo per worker di leggere la cache estesa e decidere cosa fare; deve restare piccolo rispetto al tempo totale di decodifica |
| Frazione parallelizzabile (p) | "Ciò che può girare in parallelo" | Parallelismo a livello di task: la frazione del lavoro totale che non è intrinsecamente sequenziale |
| RoPE rende possibile Hogwild! | "Le posizioni rotazionali sono invarianti per traslazione" | Poiché le posizioni sono rotazioni, scrivere in una cache condivisa non richiede di ricalcolare i token precedenti |
| Ensemble a votazione | "Esegui N, scegli la maggioranza" | La topologia di inferenza parallela più semplice; utile per la classificazione, meno per il ragionamento in forma lunga |
| Tree of thought | "Ramifica e pota" | Strategia di ragionamento che esplora più rami e li pota; logica di coordinamento esplicita |
| Framework multi-agent | "Assegna sotto-task" | Ogni agent riceve un ruolo; un coordinatore orchestra; pesante overhead di protocollo |

## Letture consigliate

- [Rodionov et al. — Hogwild! Inference: Parallel LLM Generation via Concurrent Attention (arXiv:2504.06261)](https://arxiv.org/abs/2504.06261) — il paper su Hogwild!, valutazione preliminare su QwQ e DeepSeek-R1
- [Recht, Re, Wright, Niu — Hogwild!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent (arXiv:1106.5730, NeurIPS 2011)](https://arxiv.org/abs/1106.5730) — il Hogwild! originale, l'origine del nome
- [Su et al. — RoFormer: Enhanced Transformer with Rotary Position Embedding (arXiv:2104.09864)](https://arxiv.org/abs/2104.09864) — RoPE, la proprietà che rende praticabile l'inferenza con cache condivisa
- [Yao et al. — Tree of Thoughts: Deliberate Problem Solving with Large Language Models (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601) — la strategia di ragionamento tree-of-thought rispetto a cui Hogwild! è ortogonale
- [Leviathan et al. — Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) — la speculative decoding, il parallelismo intra-sequenza con cui Hogwild! si compone
- [Hogwild! reference PyTorch implementation](https://github.com/eqimp/hogwild_llm) — l'unica fonte di verità per gli esperimenti del paper
