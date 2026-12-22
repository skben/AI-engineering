# RAG multimodale e recupero cross-modale

> Il RAG vision-native su documenti è solo una fetta del problema. Il RAG multimodale in produzione va più in largo: recupera tra testo, immagini, audio e video per flussi di lavoro come la pianificazione di viaggi ("trovami un brunch vegano tranquillo con luce naturale"), il triage medico ("quale lesione corrisponde a questa foto + queste note"), l'e-commerce ("outfit simili a questo selfie, nella mia taglia") e l'assistenza sul campo ("diagnostica questo suono del motore più la foto del componente"). Tre survey del 2025 (Abootorabi et al., Mei et al., Zhao et al.) hanno codificato i sotto-problemi: recupero cross-modale, fusione del recupero, grounding della generazione, valutazione multimodale. Questa lezione legge le survey e progetta una pipeline di produzione.

**Type:** Build
**Languages:** Python (stdlib, cross-modal retriever with fusion + grounded generator), TypeScript
**Prerequisites:** Phase 12 · 23 (ColPali), Phase 11 (RAG basics)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Progettare il recupero cross-modale: testo → immagine, immagine → testo, audio → video, ecc.
- Confrontare tre strategie di fusione: fusione degli score, fusione basata sull'attenzione, fusione MoE.
- Spiegare il grounding della generazione: come appare "cita le tue fonti" quando le fonti sono un misto di modalità.
- Nominare le tre survey canoniche sul RAG multimodale del 2025 e la loro tassonomia dei sotto-problemi.

## Il problema

Il RAG a modalità singola è un pattern risolto: calcola l'embedding della query, calcola gli embedding dei chunk, recupera, infila tutto nell'LLM. Il RAG multimodale richiede:

1. Più head di recupero (ogni modalità ha bisogno di embedding in uno spazio compatibile).
2. Fusione dei risultati del recupero tra le modalità.
3. Grounding della generazione che citi fonti di modalità diverse.
4. Metriche di valutazione che coprano il segnale cross-modale.

Tutte le survey del 2025 arrivano alla stessa tassonomia.

## Il concetto

### Recupero cross-modale

Recuperare documenti della modalità B data una query della modalità A. Tre pattern:

1. Spazio di embedding condiviso. CLIP e CLAP producono embedding testo + immagine / testo + audio in uno spazio condiviso. La similarità coseno tra modalità funziona direttamente. Limitato alle coppie su cui CLIP è stato addestrato.

2. Encoder per modalità + traduzione. Encoder di testo + encoder di immagini + un piccolo modulo traduttore che mappa tra gli spazi. Sen2Sen di Gupta et al. e altri design del 2024. Flessibile ma aggiunge complessità.

3. VLM come encoder. Si usano gli stati nascosti di un VLM come rappresentazione di recupero. Funziona con qualsiasi modalità supportata dal VLM. Qualità più alta, più costoso.

Scelta: CLIP / SigLIP 2 per testo+immagine; CLAP per testo+audio; stati nascosti del VLM per il cross-modale a qualità di frontiera.

### Strategie di fusione

Hai recuperato 10 risultati: 5 immagini, 3 passaggi di testo, 2 clip audio. Come li unisci?

Fusione degli score (la più economica). Ogni modalità ha il proprio retriever e ognuno restituisce degli score. Si normalizzano gli score all'interno della modalità, poi si sommano. Semplice, spesso funziona.

Fusione basata sull'attenzione. Si concatenano tutti gli elementi recuperati e si lascia che una piccola rete di attenzione li pesi. Richiede addestramento.

Fusione MoE. Una gating network instrada verso esperti specifici per modalità. Tipi diversi di query vengono instradati in modo diverso: una domanda visiva dà più peso alle immagini.

Default di produzione: fusione degli score con una leggera inclinazione verso la modalità dominante della query. Passa a MoE se un A/B mostra vantaggi chiari nel tuo dominio.

### Grounding della generazione

L'LLM dovrebbe citare quale elemento recuperato ha guidato ogni affermazione. Per il multimodale:

- Fonte testuale: citazione standard `[1]`.
- Fonte immagine: `[img 3]` con una breve didascalia.
- Audio: `[audio 2 at 0:34]`.

Si addestra il generatore con dati consapevoli del grounding: ogni affermazione nel target di addestramento è etichettata con l'indice della fonte. In inferenza, il modello emette naturalmente le citazioni.

### Le survey del 2025

Abootorabi et al. (arXiv:2502.08826, "Ask in Any Modality"): tassonomia per il RAG multimodale. Copre recupero, fusione, generazione. La copertura più ampia.

Mei et al. (arXiv:2504.08748, "A Survey of Multimodal RAG"): si concentra sui benchmark dei sotto-compiti e sulle modalità di fallimento. Utile per progettare la valutazione.

Zhao et al. (arXiv:2503.18016): survey focalizzata sulla visione. Forte sui lavori della famiglia ColPali.

Leggerle tutte e tre ti dà lo stato dell'arte alla primavera del 2025. La maggior parte dei sotto-problemi è ancora aperta.

### MuRAG: il paper fondativo

MuRAG (Chen et al., 2022) è stato il primo RAG multimodale. Recuperava immagini + testo da una KB multimodale e generava risposte. Ha dimostrato la fattibilità prima dell'ondata dei VLM. I sistemi moderni (REACT, VisRAG, M3DocRAG) si basano su di esso.

### Un esempio di trip planner in produzione

Query: "trovami un brunch vegano tranquillo con luce naturale".

Pipeline:

1. Scomponi la query. "tranquillo" → parola chiave audio/recensioni; "brunch vegano" → voce di menu; "luce naturale" → caratteristica dell'immagine.
2. Recupera per modalità:
   - Recupero di testo sulle recensioni: "vegan brunch, quiet ambiance."
   - Recupero di immagini sulle foto dei ristoranti: "natural light, airy."
   - Recupero audio su clip di suoni ambientali: "low decibel, no music."
3. Fondi gli score. Ogni ristorante ha uno score composito.
4. Top-k ristoranti → generatore VLM con tutte le evidenze → risposta con citazioni.

Siamo ben oltre il text-RAG. Ogni modalità aggiunge segnale che il solo testo non coglie.

### RAG multimodale agentico

Multi-hop: se il primo recupero non restituisce risposte ad alta confidenza, l'LLM riformula e recupera di nuovo. I pattern di RAG agentico della Fase 14 si applicano qui. Esempi:

- Recupera i top-10 iniziali → l'LLM dice "troppo rumoroso, filtra per <40 dB" → nuovo recupero.
- Recupera immagini → l'LLM vede che una contiene un menu → recupera il testo del menu → risponde.

Aggiunge complessità ma gestisce query che il recupero in un solo colpo non può gestire.

### Valutazione

La valutazione cross-modale è ancora immatura. Proxy comuni:

- Recall@k per modalità.
- Accuratezza top-k dopo la fusione.
- Soddisfazione end-to-end giudicata da persone.
- Specifiche del compito (prenotazioni completate, acquisti effettuati).

Nessun benchmark standard copre tutte le modalità. La maggior parte dei paper valuta su compiti specifici di dominio.

```figure
contrastive-matrix
```

## Usalo

`code/main.py`:

- Tre retriever finti (testo, immagine, audio) che operano su un corpus condiviso di ristoranti.
- Una fusione degli score che combina gli score delle modalità con pesi configurabili.
- Un generatore stub che emette una risposta finale con citazioni.
- Un semplice ciclo agentico che riformula la query se la confidenza è bassa.

## Mettilo in produzione

Questa lezione produce `outputs/skill-multimodal-rag-designer.md`. Data una specifica di prodotto con un flusso di query multimodale, progetta retriever, fusione, generatore e valutazione.

## Esercizi

1. Proponi un RAG multimodale per il triage medico: query = foto di una lesione + sintomi in testo. Quali modalità recuperano da quale KB?

2. La fusione degli score è una semplice somma pesata. Quale modalità di fallimento ha che la fusione MoE evita?

3. Leggi la tassonomia di Abootorabi et al. (Sezione 3). Quali sono i tre sotto-problemi canonici e come si mappano sul prodotto che hai scelto?

4. Progetta una specifica di eval per un trip planner con RAG multimodale. Quali metriche coprono il recall delle immagini, il recall dell'audio e la correttezza composita?

5. Il RAG agentico multi-hop paga una tassa di latenza per ogni round-trip. A quale difficoltà della query il guadagno di accuratezza giustifica la latenza?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Recupero cross-modale | "Interroghi una modalità, recuperi un'altra" | Una query di testo recupera immagini; una query immagine recupera testo; richiede uno spazio condiviso o un traduttore |
| Fusione degli score | "Combina gli score" | Somma pesata degli score di recupero per modalità; la fusione più semplice |
| Fusione MoE | "Esperti instradati per modalità" | Una gating network sceglie di quale modalità fidarsi per ogni query |
| Generazione grounded | "Cita le tue fonti" | Ogni affermazione nella risposta è etichettata con l'indice della fonte |
| MuRAG | "Il primo RAG multimodale" | Paper del 2022 che ha stabilito il pattern del RAG multimodale |
| Multi-hop agentico | "Riformula e riprova" | L'LLM interroga di nuovo i retriever quando la confidenza del primo passaggio è bassa |

## Letture consigliate

- [Abootorabi et al. — Ask in Any Modality (arXiv:2502.08826)](https://arxiv.org/abs/2502.08826)
- [Mei et al. — A Survey of Multimodal RAG (arXiv:2504.08748)](https://arxiv.org/abs/2504.08748)
- [Zhao et al. — Vision RAG Survey (arXiv:2503.18016)](https://arxiv.org/abs/2503.18016)
- [Chen et al. — MuRAG (arXiv:2210.02928)](https://arxiv.org/abs/2210.02928)
- [Liu et al. — REACT (arXiv:2301.10382)](https://arxiv.org/abs/2301.10382)
