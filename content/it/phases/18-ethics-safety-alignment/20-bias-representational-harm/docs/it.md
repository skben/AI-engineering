# Bias e danno rappresentazionale negli LLM

> Gallegos, Rossi, Barrow, Tanjim, Kim, Dernoncourt, Yu, Zhang, Ahmed (Computational Linguistics 2024, arXiv:2309.00770). Survey fondamentale del 2024 che distingue i danni rappresentazionali (stereotipi, cancellazione) dai danni allocativi (distribuzione diseguale delle risorse) e classifica le metriche di valutazione in basate su embedding, sulla probabilità o sul testo generato. Lavori empirici 2024-2025: An et al. (PNAS Nexus, marzo 2025) misurano il bias intersezionale genere x razza su GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Flash, Claude 3.5 Sonnet e Llama 3-70B nella valutazione automatica di curriculum per 20 lavori entry-level. WinoIdentity (COLM 2025, arXiv:2508.07111) introduce una valutazione di equità basata sull'incertezza per le identità intersezionali. Yu & Ananiadou 2025 identificano neuroni di genere negli strati MLP; Ahsan & Wallace 2025 usano gli SAE per rivelare bias razziali clinici; Zhou et al. 2024 (UniBias) manipola le attention head per il debiasing. Meta-critica (arXiv:2508.11067): la letteratura di 10 anni si concentra in modo sproporzionato sul bias di genere binario.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, toy embedding-based bias probe)
**Prerequisites:** Phase 05 (word embeddings), Phase 18 · 01 (instruction following)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Definire danno rappresentazionale e danno allocativo e dare un esempio di ciascuno in un deployment di LLM.
- Nominare le tre categorie di metriche di valutazione di Gallegos et al. 2024 e descrivere una metrica per ciascuna.
- Descrivere l'intersezionalità e perché la misura di equità basata sull'incertezza di WinoIdentity colma le lacune della valutazione del bias su un singolo asse.
- Descrivere tre approcci di interpretabilità meccanicistica al bias (neuroni di genere, feature SAE, manipolazione delle attention head).

## Il problema

Le lezioni precedenti trattano il danno deliberato (jailbreak, scheming) e la governance della sicurezza. Il bias è un danno che emerge senza intenzione: dalle distribuzioni dei dati di addestramento, dall'inquadramento del prompt, dalle scelte di progetto accumulate. Misurarlo e ridurlo è una sfida metodologica distinta dalla robustezza avversaria.

## Il concetto

### Rappresentazionale contro allocativo

- **Danno rappresentazionale.** Stereotipi, cancellazione, rappresentazioni denigratorie. Un LLM che descrive gli infermieri come esclusivamente donne produce un danno rappresentazionale.
- **Danno allocativo.** Esiti materiali diseguali. Un LLM che assegna sistematicamente punteggi più bassi ai curriculum di candidati neri produce un danno allocativo.

Non sono la stessa cosa. Un modello può essere "rappresentazionalmente privo di bias" (produce rappresentazioni diverse) ed essere "allocativamente distorto" (fa raccomandazioni diseguali). Le valutazioni devono misurare entrambi.

### Tre categorie di metriche di valutazione (Gallegos et al. 2024)

- **Basate su embedding.** Test in stile WEAT sugli embedding pre-RLHF. Misurano le associazioni statistiche tra termini di identità e termini di attributo. Limite: misurano la rappresentazione, non il comportamento.
- **Basate sulla probabilità.** Log-verosimiglianza dei completamenti che confermano contro quelli che violano lo stereotipo. Misura lato decoder. Cattura una parte del bias comportamentale.
- **Basate sul testo generato.** Misura su task downstream sul testo generato. Valutazione di curriculum, scrittura di raccomandazioni, dialogo. Le più valide ecologicamente; le più difficili da riprodurre.

### Intersezionalità

La valutazione del bias sul "genere" non vede il bias che scatta solo sulle coppie (genere, razza). An et al. 2025 trovano che GPT-4o penalizza le donne nere nella valutazione dei curriculum più degli uomini neri e più delle donne bianche, presi separatamente. La valutazione su un singolo asse non può catturarlo.

WinoIdentity (COLM 2025) introduce l'equità intersezionale basata sull'incertezza. Misura se l'incertezza del modello sugli esiti differisce tra le tuple di identità intersezionali, non solo la predizione puntuale. Così emergono i casi in cui il modello sbaglia allo stesso modo tra i gruppi ma è più incerto per alcuni, il che produce un comportamento di allocazione downstream diverso.

### Approcci meccanicistici

Il lavoro di interpretabilità del 2024-2025 apre il bias all'intervento meccanicistico:

- **Neuroni di genere (Yu & Ananiadou 2025).** Specifici neuroni MLP sono correlati a comportamenti specifici di genere. L'ablazione di questi neuroni riduce le metriche di divario di genere con un costo limitato in capacità.
- **Bias razziale clinico tramite SAE (Ahsan & Wallace 2025).** Le feature degli sparse autoencoder scompongono la rappresentazione interna in dimensioni interpretabili; le feature correlate alla razza si possono identificare e sopprimere.
- **UniBias (Zhou et al. 2024).** Manipolazione delle attention head per il debiasing zero-shot. Specifiche head amplificano la sensibilità alla classe di identità; azzerarle o ripesarle riduce il bias senza fine-tuning.

### La meta-critica

La revisione della letteratura di 10 anni (arXiv:2508.11067, 2025) rileva che il campo si concentra in modo sproporzionato sul bias di genere binario. Altri assi (disabilità, religione, status migratorio, identità multilingue) ricevono molta meno attenzione. La meta-critica sostiene che questa focalizzazione ristretta possa danneggiare i gruppi marginalizzati per trascuratezza: un modello ben corretto sul genere binario può essere gravemente distorto su dimensioni che nessuno ha controllato.

### Dove si colloca nella Phase 18

Le lezioni 20-21 trattano bias ed equità in modo formale. La Lezione 22 tratta la privacy. La Lezione 23 tratta il watermarking. Sono lo strato del danno all'utente che completa il precedente strato di inganno e sicurezza.

```figure
an-bias-two-harms
```

## Usalo

`code/main.py` costruisce una sonda di bias giocattolo basata su embedding: misura una distanza in stile WEAT tra termini di identità e termini di attributo in un semplice embedding di co-occorrenza. Puoi iniettare un bias e osservare la metrica scattare; applica una semplice operazione di debiasing e osserva il recupero parziale.

## Mettilo in produzione

Questa lezione produce `outputs/skill-bias-eval.md`. Data una model card o un'affermazione di equità, ne verifica la valutazione sulle tre categorie di metriche (embedding, probabilità, testo generato), la copertura dell'intersezionalità e il meccanismo di qualsiasi intervento di debiasing.

## Esercizi

1. Esegui `code/main.py`. Riporta i punteggi di bias in stile WEAT prima e dopo il passo di debiasing. Spiega perché la metrica non scende a zero.

2. Estendi la sonda con un test intersezionale: (genere, razza) x (carriera, famiglia). Riporta i punteggi di bias sugli assi incrociati.

3. Leggi An et al. 2025 (PNAS Nexus). Individua i due effetti intersezionali riportati che la valutazione del solo genere su un singolo asse non vedrebbe.

4. Yu & Ananiadou 2025 identificano i neuroni di genere. Abbozza un esperimento di falsificazione che distingua "questi neuroni causano il bias di genere" da "questi neuroni sono correlati al bias di genere".

5. La meta-critica sostiene che il campo si concentra troppo sul genere binario. Scegli un asse poco studiato e descrivi un protocollo di misura del danno rappresentazionale per esso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Danno rappresentazionale | "stereotipi / cancellazione" | Rappresentazione distorta di un gruppo |
| Danno allocativo | "decisioni diseguali" | Esito materiale distorto per un gruppo |
| WEAT | "il test sugli embedding" | Word Embedding Association Test; sonda di bias basata sulla co-occorrenza |
| Intersezionalità | "effetti combinati dell'identità" | Bias che emerge all'intersezione di più assi di identità |
| Neuroni di genere | "neuroni MLP di bias" | Neuroni specifici le cui attivazioni sono correlate a un comportamento specifico di genere |
| Feature SAE | "dimensione interpretabile" | Feature identificata da sparse autoencoder; utile per l'analisi meccanicistica del bias |
| UniBias | "debiasing delle attention head" | Debiasing zero-shot tramite ripesatura delle attention head |

## Letture consigliate

- [Gallegos et al. — Bias and Fairness in LLMs: A Survey (arXiv:2309.00770, Computational Linguistics 2024)](https://arxiv.org/abs/2309.00770) — la survey di riferimento
- [An et al. — Intersectional resume-evaluation bias (PNAS Nexus, March 2025)](https://academic.oup.com/pnasnexus/article/4/3/pgaf089/8111343) — studio intersezionale su cinque modelli
- [WinoIdentity — uncertainty-based intersectional fairness (arXiv:2508.07111, COLM 2025)](https://arxiv.org/abs/2508.07111) — nuovo benchmark
- [UniBias — attention-head manipulation (Zhou et al. 2024, ACL)](https://arxiv.org/abs/2405.20612) — debiasing zero-shot
