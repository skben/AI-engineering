# Jamba — Hybrid SSM-Transformer

> I modelli state space (SSM) e i transformer vogliono cose diverse. I transformer comprano qualità con l'attenzione, a costo quadratico. Gli SSM comprano inferenza a tempo lineare e memoria costante tramite una ricorrenza, ma restano indietro in qualità. Jamba di AI21 (marzo 2024) e Jamba 1.5 (agosto 2024) li mettono nello stesso modello: 1 layer Transformer ogni 7 layer Mamba, MoE su un blocco ogni due, e una finestra di contesto di 256k che sta su una singola GPU da 80GB. Mamba-3 (ICLR 2026) rafforza il lato SSM con spazi di stato a valori complessi e proiezioni MIMO. Questa lezione legge entrambe le architetture da capo a fondo e spiega perché la ricetta ibrida è sopravvissuta a tre anni di scaling, mentre i tentativi di contesto lungo con solo SSM o solo Transformer no.

**Type:** Learn
**Languages:** Python (stdlib, layer-mix calculator), Rust
**Prerequisites:** Phase 10 · 14 (open-model architectures), Phase 10 · 17 (native sparse attention)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare le tre primitive di un blocco Jamba (layer Transformer, layer Mamba, MoE) e la ricetta di interleaving 1:7:even.
- Descrivere a grandi linee come appare la ricorrenza di un SSM e perché permette inferenza a memoria costante.
- Calcolare l'ingombro della KV cache di un modello Jamba a 256k di contesto e confrontarlo con quanto servirebbe a un modello puramente Transformer.
- Nominare le tre innovazioni di Mamba-3 (discretizzazione esponenziale-trapezoidale, aggiornamento di stato a valori complessi, MIMO) e il problema che ciascuna prende di mira.

## Il problema

L'attenzione è quadratica nella lunghezza della sequenza. I modelli state space sono lineari. Questa differenza si accumula: a 256k token, una mappa di attenzione di un Transformer ha 65B voci per head; lo stato ricorrente di un SSM ha dimensione fissa, qualunque sia la lunghezza della sequenza.

I modelli puramente SSM (Mamba, Mamba-2) eguagliano la perplexity dei Transformer a scale piccole, ma restano indietro nei compiti di state-tracking e falliscono in alcune categorie di recupero in contesto. L'intuizione: gli SSM comprimono la storia in uno stato fisso, e quando la storia è lunga l'informazione si perde. L'attenzione ricorda tutto esattamente ma paga un costo quadratico.

La soluzione ovvia: usarli entrambi. Metti layer Transformer dove conta il richiamo esatto. Usa layer SSM altrove. Regola il rapporto. Jamba è il primo modello di livello produttivo a rilasciare questa ricetta ibrida su larga scala (52B totali, 12B attivi, 256k di contesto, singola GPU da 80GB). Jamba 1.5 estende la famiglia a 398B totali / 94B attivi. Mamba-3 (ICLR 2026) è la migliore baseline puramente SSM attuale, attorno a cui si possono ricostruire gli ibridi.

Questa lezione legge tutti e tre i paper e produce il modello mentale per "scegliere il rapporto giusto".

## Il concetto

### Un SSM in una pagina

Un modello state space elabora una sequenza `x_1, ..., x_N` tramite uno stato di dimensione fissa `h`:

```math
\begin{aligned}
h_t &= A h_{t-1} + B x_t \\
y_t &= C h_t
\end{aligned}
```

A ogni passo lo stato evolve con una dinamica lineare `A`, riceve l'input `B x_t` ed emette l'output `C h_t`. `A, B, C` possono essere appresi. Nota la proprietà critica: calcolare `y_t` richiede solo `h_{t-1}` e `x_t`, non alcun `x` precedente. La memoria è costante. L'inferenza è $O(1)$ per token.

Il trucco per la qualità del modello sta nella struttura di `A`. S4 (Gu 2021) usava una matrice altamente strutturata, valutabile in modo efficiente come una lunga convoluzione durante l'addestramento. Mamba (Gu, Dao 2023) ha sostituito `A, B, C` fissi con versioni dipendenti dai dati (la parte "selective"). Mamba-2 (2024) ha semplificato ulteriormente la struttura. Mamba-3 (2026) reintroduce complessità in punti specifici.

La proprietà chiave: per un LLM decoder, un layer SSM sostituisce direttamente un layer di attenzione, con uno stato di dimensione fissa per layer al posto di una KV cache crescente.

### Il blocco Jamba

Un blocco Jamba alterna i layer secondo due numeri:

- `l`: il rapporto attenzione-Mamba. Jamba usa `l = 8`, cioè 1 layer Transformer ogni 7 layer Mamba (7 Mamba + 1 Attention = 8 layer per gruppo).
- `e`: la frequenza MoE. Jamba usa `e = 2`, cioè un layer ogni due applica MoE.

La sequenza di layer all'interno di un blocco:

```
M  M  M  M  M  M  M  A    (7 Mamba + 1 Attention)
|  M  |  M  |  M  |  M    (where | marks MoE applied)
```

Ogni blocco Jamba ha 8 layer. Con 4 blocchi di profondità (32 layer in totale) si ottengono 28 layer Mamba e 4 di Attention. 16 di questi usano MoE.

### Perché il rapporto 1:7

AI21 ha eseguito delle ablation: quale rapporto attenzione-Mamba dà la migliore perplexity per parametro E il miglior richiamo in contesto nelle loro eval a contesto lungo?

- Troppa attenzione (1:1): la qualità sale ma memoria e velocità peggiorano.
- Troppo poca attenzione (1:15): la memoria è ottima ma il recupero in contesto fallisce.
- Punto ottimale: 1:7 o 1:8.

L'intuizione: i layer Transformer gestiscono il richiamo esatto e lo state tracking. I layer Mamba gestiscono la parte economica e voluminosa dell'elaborazione.

### Codifica posizionale

I layer Mamba sono già consapevoli della posizione (tramite la ricorrenza). I layer di attenzione negli ibridi basati su Mamba originali non usavano RoPE: l'informazione di posizione la forniva l'SSM. Jamba 1.5 aggiunge RoPE ai layer di attenzione per generalizzare meglio a contesti più lunghi, un raffinamento a posteriori basato sulla valutazione empirica a contesto lungo.

### Il budget di memoria

Per una forma Jamba-1 (32 layer: 28 Mamba + 4 Attention, hidden 4096, 32 head di attenzione):

- KV cache (solo layer di attenzione): `2 * 4 * 32 * 128 * 256k * 2 = 16 GB` a 256k in BF16. Contribuiscono solo i 4 layer di attenzione. Il Jamba rilasciato usa GQA con 8 head KV in quei layer, il che porta il valore a 4 GB, la cifra del paper di Jamba.
- Stato SSM: `28 * hidden * state_size` per prefisso di token, ma ha dimensione fissa per layer, non scala con la lunghezza della sequenza. Lo stato tipico di Mamba è 16 per feature, hidden 4096: `28 * 4096 * 16 * 2 = 3.7 MB` in totale.

Confronta con un Transformer puro a 32 layer, stesso hidden, MHA completa con 32 head: `2 * 32 * 32 * 128 * 256k * 2 = 128 GB` a 256k in BF16. Una riduzione di 8x della KV cache. Anche rispetto alla baseline GQA(8) che usa la maggior parte dei modelli del 2024 (`2 * 32 * 8 * 128 * 256k * 2 = 32 GB`), un ibrido 1:7 con 32 head KV a 16 GB è comunque 2x più piccolo. Il Jamba rilasciato, a 4 GB, è 8x più piccolo.

È ciò che AI21 intende con "256k di contesto su una singola GPU da 80GB". La KV cache di un Transformer puro con MHA completa non ci starebbe; anche una baseline GQA non lascia spazio a pesi e attivazioni; quella di Jamba sì.

### Mamba-3: la baseline puramente SSM nel 2026

Mamba-3 (ICLR 2026, arXiv:2603.15569) introduce tre innovazioni sul lato puramente SSM:

1. **Discretizzazione esponenziale-trapezoidale.** Sostituisce la discretizzazione con metodo di Eulero di Mamba-2 con una ricorrenza più espressiva. Un'operazione simil-convoluzione applicata su stato-input dentro la ricorrenza centrale, anziché come convoluzione esterna su `x_t`.

2. **Aggiornamento di stato a valori complessi.** I Mamba precedenti avevano ridotto la matrice di stato da complessa (S4) a diagonale reale (Mamba) a identità scalata (Mamba-2). Mamba-3 reintroduce i valori complessi, equivalenti a un rotary embedding dipendente dai dati sullo stato. Questo ripristina le capacità di state-tracking che le precedenti semplificazioni a valori reali avevano fatto perdere.

3. **Proiezioni multi-input multi-output (MIMO).** Invece di proiezioni scalari per feature, usa proiezioni a valori matriciali. Migliora la potenza di modellazione e l'utilizzo dell'hardware in inferenza senza aumentare la latenza di decodifica.

A 1.5B parametri, Mamba-3 migliora l'accuratezza media a valle di 0.6 punti rispetto a Gated DeltaNet; la variante MIMO ne aggiunge altri 1.2 per un guadagno totale di 1.8 punti. A pari dimensione di stato, Mamba-3 eguaglia Mamba-2 con metà dello stato.

Mamba-3 non è ancora in produzione in un ibrido su larga scala, ma è il candidato ovvio per il lato SSM del prossimo modello di classe Jamba.

### Quando scegliere un ibrido

Gli ibridi vincono quando:

- Il contesto è abbastanza lungo da rendere dolorosa la KV cache di un Transformer puro (64k+).
- I compiti mescolano struttura a corto raggio (buona per l'SSM) con richiamo a lungo raggio (serve il Transformer).
- Vuoi fare deploy con budget di memoria di una singola GPU, dove la sola KV cache del Transformer non ci starebbe.

Gli ibridi perdono quando:

- Il contesto è corto (sotto 16k). L'overhead dell'SSM è sprecato; un Transformer puro va bene.
- I compiti richiedono attenzione da ogni posizione a ogni posizione (ragionamento profondo, riferimenti incrociati tra più documenti). La rarità dei layer di attenzione nell'ibrido penalizza.
- Stai scalando a modelli di frontiera da trilioni di parametri. Transformer puro + MLA + MoE (stile DeepSeek-V3) sta attualmente vincendo la corsa alle capacità.

### Il panorama competitivo

| Modello | Famiglia | Scala | Vanto distintivo |
|-------|--------|------|-------------|
| Mamba-2 | SSM puro | 3B | tempo lineare, memoria costante |
| Jamba | ibrido | 52B/12B | 256k su 80GB |
| Jamba 1.5 Large | ibrido | 398B/94B | contesto lungo di livello enterprise |
| Mamba-3 | SSM puro | 1.5B (paper) | state-tracking ripristinato |
| DeepSeek-V3 | Transformer puro + MoE | 671B/37B | capacità di frontiera |

Il panorama del 2026: l'MoE puro Transformer domina la frontiera, ma gli ibridi possiedono la nicchia del contesto da 256k in su. Le vittorie di Mamba-3 nello state-tracking potrebbero spingere i rapporti degli ibridi più in basso (più SSM, meno attenzione) nella prossima generazione.

```figure
swiglu-ffn
```

## Usalo

`code/main.py` è un calcolatore di memoria per architetture ibride. Dati un rapporto SSM-Transformer e una config di dimensione nascosta / numero di layer, calcola:

- KV cache al contesto target.
- Memoria dello stato SSM.
- Memoria totale al contesto N per una serie di forme di modello.

Il calcolatore supporta:

- Baseline Transformer puro (la KV cache cresce con N).
- Ibrido 1:7 in stile Jamba.
- SSM puro (nessuna KV cache).

I numeri vengono direttamente dai paper di Jamba-1 e Jamba-1.5 per le forme pubblicate, ed estrapolati per le varianti ipotetiche.

Considerazioni di integrazione per un deploy reale:

- La maggior parte dei server di inferenza in produzione (vLLM, SGLang) supporta Jamba e Mamba. Controlla la versione specifica.
- A 256k di contesto, il vantaggio di memoria di Jamba si vede nel throughput con richieste concorrenti. Con la stessa VRAM ci stanno più sequenze Jamba che sequenze Transformer.
- Mamba-3 come modello standalone non è ancora in produzione: anteprima di ricerca a 1.5B.

## Mettilo in produzione

Questa lezione produce `outputs/skill-hybrid-picker.md`. Data la specifica di un carico di lavoro (profilo della lunghezza del contesto, mix di compiti, budget di memoria), consiglia tra un Transformer puro, un ibrido in stile Jamba e un SSM puro, con ragionamento esplicito sui compromessi di memoria e qualità.

## Esercizi

1. Esegui `code/main.py` per calcolare la KV cache a 256k di contesto per un Transformer puro a 32 layer (hidden 4096, 32 head) e per un ibrido Jamba-1 della stessa forma. Verifica la riduzione di memoria di circa 8x dichiarata dal paper di AI21.

2. Modifica il calcolatore per modellare un ibrido 1:3 (4 Mamba : 1 Attention) e un ibrido 1:15 (14 Mamba : 1 Attention). Traccia la KV cache in funzione del rapporto. A quale rapporto la KV cache eguaglia la memoria dello stato SSM?

3. Leggi la Sezione 3 del paper di Jamba (arXiv:2403.19887). Spiega perché AI21 usa Mamba-1 anziché Mamba-2, nonostante Mamba-2 sia più veloce. Suggerimento: la sezione sulle ablation dell'ibrido lo documenta.

4. Calcola l'overhead di parametri dell'MoE a layer alterni in Jamba 1.5 Large (398B totali, 94B attivi). Confronta il rapporto di attivi con DeepSeek-V3 (37B/671B) e spiega perché l'architettura di Jamba spinge il rapporto di attivi più in alto.

5. Leggi la Sezione 3 del paper di Mamba-3 (arXiv:2603.15569). Spiega in tre frasi perché un aggiornamento di stato a valori complessi è equivalente a un rotary embedding dipendente dai dati. Collega la risposta alla derivazione di RoPE della Phase 7 · Lezione 04.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| State space model (SSM) | "Ricorrenza con stato fisso" | Un layer con una ricorrenza appresa `h_t = A h_{t-1} + B x_t`; memoria costante per token |
| SSM selettivo | "Il trucco di Mamba" | Parametri A, B, C dipendenti dai dati che danno al modello una selettività simile al gating a tempo lineare |
| Rapporto attenzione-Mamba | "Quanti layer di attenzione" | In Jamba, `l = 8` significa 1 layer di attenzione ogni 7 layer Mamba |
| Blocco Jamba | "Il gruppo da 8 layer" | Un'attenzione + sette Mamba + MoE a posizioni alterne |
| Stato SSM | "Il buffer nascosto" | Stato di dimensione fissa per layer che sostituisce la KV cache per i layer Mamba |
| 256k di contesto | "Il numero di punta di Jamba" | La lunghezza di sequenza che Jamba-1 fa stare su una singola GPU da 80GB; un Transformer puro non può a quella dimensione |
| Mamba-3 | "SSM puro del 2026" | La migliore architettura puramente SSM attuale, con stato complesso + MIMO; la baseline attorno a cui si ricostruiscono gli ibridi |
| MIMO | "Multi-input multi-output" | Innovazione di Mamba-3 che usa proiezioni a valori matriciali invece che scalari per feature |
| Discretizzazione esponenziale-trapezoidale | "La ricorrenza di Mamba-3" | Ricorrenza più espressiva che include la discretizzazione con metodo di Eulero di Mamba-2 |
| Architettura ibrida | "Mescola attenzione e SSM" | Qualsiasi modello che alterna layer Transformer e SSM; Jamba è l'archetipo produttivo |

## Letture consigliate

- [Lieber et al. — Jamba: A Hybrid Transformer-Mamba Language Model (arXiv:2403.19887)](https://arxiv.org/abs/2403.19887) — il paper originale di Jamba, ablation sul rapporto, dichiarazione dei 256k di contesto
- [AI21 — Jamba 1.5: Hybrid Transformer-Mamba at Scale (arXiv:2408.12570)](https://arxiv.org/abs/2408.12570) — la famiglia scalata, rilasci pubblici da 398B/94B e 12B/52B
- [Gu, Dao — Mamba: Linear-Time Sequence Modeling with Selective State Spaces (arXiv:2312.00752)](https://arxiv.org/abs/2312.00752) — il paper sull'SSM selettivo su cui si basa Jamba
- [Dao, Gu — Mamba-2 (arXiv:2405.21060)](https://arxiv.org/abs/2405.21060) — il successore semplificato a state space strutturato
- [Lahoti et al. — Mamba-3 (arXiv:2603.15569, ICLR 2026)](https://arxiv.org/abs/2603.15569) — stato a valori complessi, MIMO, la frontiera SSM pura del 2026
- [Gu et al. — Efficiently Modeling Long Sequences with Structured State Spaces (arXiv:2111.00396)](https://arxiv.org/abs/2111.00396) — il paper di S4, il punto di partenza della genealogia degli SSM per gli LLM
