# InternVL3: pretraining multimodale nativo

> Ogni VLM open prima di InternVL3 seguiva la stessa ricetta in tre passi: prendere un LLM testuale addestrato su trilioni di token di testo, attaccarci un encoder visivo, poi rifinire le giunture con il fine-tuning. Funziona, ma ha un debito di allineamento: l'LLM testuale ha speso tutto il suo budget di pretraining su puro testo e non comprende nativamente i token visivi. Quando aggiungi la visione a posteriori, l'LLM deve reimparare a collegare l'input visivo al proprio ragionamento testuale senza dimenticare il testo. InternVL3 (Zhu et al., aprile 2025) rifiuta l'approccio a posteriori: un solo run di pretraining, con testo e multimodale intercalati fin dal primo step. Il risultato eguaglia Gemini 2.5 Pro su MMMU-Pro con 78B parametri open. Questa lezione legge le ragioni del pretraining nativo e che cosa cambia quando lo fai.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, training-corpus mixer)
**Prerequisites:** Phase 12 · 05, Phase 12 · 07 (recipes)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Spiegare perché l'addestramento a posteriori dei VLM accumula debito di allineamento, citando i tre sintomi misurabili (dimenticanza catastrofica, deriva delle risposte, incoerenza visione-testo).
- Descrivere il mix del corpus di pretraining nativo di InternVL3 e perché conta il rapporto tra testo : interleaved : didascalie.
- Confrontare V2PE (codifica di posizione visiva variabile) con M-RoPE di Qwen2-VL.
- Nominare le ottimizzazioni di deploy Visual Resolution Router (ViR) e Decoupled Vision-Language (DvD).

## Il problema

L'addestramento a posteriori dei VLM è la norma. LLaVA, BLIP-2, Qwen-VL, Idefics: tutti prendono un LLM già pre-addestrato (Llama, Vicuna, Qwen, Mistral) e ci aggiungono la visione. Gli stage di addestramento tipicamente sono:

1. LLM congelato + encoder visivo congelato + proiettore addestrabile, addestrato su coppie di didascalie per allineare gli embedding.
2. Si scongela l'LLM e si addestra su dati di instruction (LLaVA-Instruct, ShareGPT4V).
3. Fine-tuning opzionale specifico del compito.

Emergono tre sintomi di debito di allineamento:

- Dimenticanza catastrofica. Il VLM a posteriori dimentica le abilità solo testuali. I punteggi su GSM8K calano di 5-10 punti. Calano anche quelli su Hellaswag. Gli agent solo testo regrediscono.
- Deriva delle risposte. Piccole variazioni di formulazione della stessa domanda visiva danno risposte diverse. L'encoder visivo si collega all'LLM con legami più deboli di quelli dei token propri dell'LLM.
- Incoerenza visione-testo. Il VLM può descrivere correttamente un'immagine e poi rispondere a una domanda contraddicendo la propria descrizione. I token visivi non partecipano ai controlli di coerenza interni dell'LLM come fa il testo.

Questi sintomi sono ben documentati. MM1.5 Sezione 4 li quantifica. Le ablation di LLaVA-OneVision li lasciano intuire. Il pretraining nativo è la risposta.

## Il concetto

### Pretraining multimodale nativo

InternVL3 si addestra da zero su un corpus nativamente multimodale fin dal primo step. Il mix è:

- 40% dati solo testo (FineWeb, Proof-Pile-2, ecc.)
- 35% dati immagine-testo interleaved (OBELICS, in stile MMC4)
- 20% dati accoppiati immagine-didascalia
- 5% dati video-testo

Token visivi, token di testo e interazioni cross-modali partecipano tutti alla stessa loss dal primo step di gradiente. Nessun pretraining di allineamento, nessuno stage con proiettore congelato, nessuna dimenticanza catastrofica da recuperare.

L'addestramento è un singolo stage per il modello base. Segue l'instruction tuning, ma il modello base capisce già i token visivi come cittadini di prima classe.

### V2PE (codifica di posizione visiva variabile)

Qwen2-VL usa M-RoPE con allocazione fissa degli assi. InternVL3 introduce V2PE: la codifica di posizione varia per tipo di modalità (testo, immagine, video) con uno scaling apprendibile. In pratica:

- I token di testo ricevono una posizione 1D (indice del testo).
- Le patch di immagine ricevono una posizione 2D (riga, colonna).
- I frame video ricevono una posizione 3D (tempo, riga, colonna).

I tre condividono la stessa base di frequenza RoPE, ma l'allocazione della dimensione nascosta per banda è un parametro appreso anziché una suddivisione fissa. Libertà di bilanciare la risoluzione in frequenza temporale e spaziale durante il pretraining.

L'affermazione dell'ablation di V2PE: 1-2 punti sui benchmark video rispetto a M-RoPE a parità di calcolo. Non è una rivoluzione, ma è più pulito.

### Visual Resolution Router (ViR)

Ottimizzazione di deploy. Non tutte le immagini richiedono la codifica a piena risoluzione. Una foto con un solo oggetto a basso dettaglio spreca token se codificata a 1280px nativi. ViR è un piccolo classificatore che prevede la risoluzione minima necessaria per rispondere alla domanda, prima della codifica.

Il routing ha tre livelli: bassa risoluzione (256 token), media (576), alta (2048+). Per il 60% delle query nel traffico di produzione bassa o media è sufficiente. Effetto netto: throughput 2-3x a parità di qualità.

### Deploy Decoupled Vision-Language (DvD)

Quando servi un VLM grande, l'encoder visivo gira una volta per immagine ma l'LLM gira in modo autoregressivo per ogni token di output. I due componenti hanno colli di bottiglia diversi (visione = larghezza di banda della memoria GPU per convoluzione + attenzione; LLM = KV cache). DvD li separa su GPU distinte con streaming in mezzo.

Per un modello da 8B + encoder da 400M, DvD raddoppia circa il throughput per nodo rispetto alla co-locazione.

### Qualità a stage singolo contro multi-stage

L'affermazione principale di InternVL3 sui benchmark: a 78B parametri, eguagliare MMMU-Pro di Gemini 2.5 Pro. A 38B, eguagliare GPT-4o. A 8B, guidare la classifica open degli 8B. Tutto con una ricetta di pretrain a stage singolo + instruction tuning.

L'ipotesi del debito di allineamento è misurabile: InternVL3-8B perde meno punti sui benchmark testuali (MMLU, GSM8K) di Qwen2.5-VL-7B per unità di guadagno sui benchmark visivi. Il modello è più generalista perché l'addestramento è stato un pezzo unico, non due.

### InternVL3.5 e InternVL-U

InternVL3.5 (agosto 2025) fa scalare la ricetta. Stesso approccio di pretrain nativo, più dati, più parametri. I miglioramenti su MMMU sono incrementali.

InternVL-U (2026) aggiunge la generazione unificata: output di immagini tramite head MMDiT sopra lo stesso backbone. La "U" sta per "Understanding + generation", e rincorre i modelli unificati in stile Transfusion (Lezione 12.13). Lo stesso backbone pre-addestrato nativamente supporta sia head di comprensione sia head di generazione.

### Compromessi del pretraining nativo

Il pretraining nativo non è gratis:

- Calcolo. Addestrare da zero un nuovo VLM costa quanto addestrare un LLM testuale: milioni di ore di GPU. L'adattamento a posteriori riusa i pesi dell'LLM esistente e risparmia la maggior parte del costo.
- Dati. I corpus immagine-testo interleaved su larga scala sono rari. OBELICS ha 141M di documenti; MMC4 571M. Il solo testo arriva a 15T di token. La scarsità di dati di pretraining multimodali è un vincolo duro.
- Riuso dell'LLM base. Il pretraining nativo rinuncia all'opzione di inserire un nuovo LLM in seguito. L'approccio a posteriori ti permette di sostituire Llama-3.1 con Llama-4 riaddestrando solo l'adapter.

La scommessa di InternVL3: il debito di allineamento è peggio della perdita di riuso. I benchmark confermano l'affermazione. Il costo di produzione impedisce ai laboratori futuri di replicare a buon mercato. I VLM a posteriori continueranno a esistere perché restano più economici per la maggior parte dei progetti.

```figure
l5-native-pretrain
```

## Usalo

`code/main.py` è un mixer di corpus di addestramento e un simulatore del router ViR. Il codice:

- Prende un mix di corpus target (%testo, %interleaved, %didascalie, %video) e calcola gli step attesi per modalità.
- Simula il routing ViR su un batch di query (distribuzione: 50% basso dettaglio, 30% medio, 20% alto dettaglio) e riporta il numero medio di token.
- Riporta stime di throughput DvD dati i FLOP di encoder contro LLM.
- Stampa un confronto affiancato tra pretraining a posteriori e nativo in parametri, calcolo, dati e sintomi attesi di debito di allineamento.

## Mettilo in produzione

Questa lezione produce `outputs/skill-native-vs-posthoc-auditor.md`. Dato un piano di addestramento di VLM proposto, verifica se andare su nativo o a posteriori, segnala il rischio di debito di allineamento e raccomanda un mix di corpus. Usalo quando dimensioni un nuovo progetto open-VLM e devi scegliere la strategia di addestramento.

## Esercizi

1. Stima la differenza di calcolo tra InternVL3-8B (pretrain nativo) e LLaVA-OneVision-7B (a posteriori). Rapporto approssimativo di ore di GPU? Che cosa spiega il divario?

2. InternVL3 riporta 40% testo / 35% interleaved / 20% didascalie / 5% video. Se il tuo compito target è pesante sul video, proponi un nuovo rapporto e argomenta perché il modello base ha comunque bisogno di molti dati di testo e didascalie.

3. Leggi MM1.5 Sezione 4 sulla dimenticanza. Nomina il benchmark esatto in cui l'addestramento a posteriori ha mostrato la regressione maggiore. Quanto è costata la regressione?

4. ViR instrada il 60% del traffico verso la codifica a bassa risoluzione. Che tipo di query instrada male (manda a bassa risoluzione quando serviva l'alta)? Proponi tre modalità di fallimento del router.

5. DvD separa visione e LLM su GPU distinte. Con quale pattern di traffico DvD peggiora il throughput anziché migliorarlo?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Pretraining multimodale nativo | "Da zero insieme" | Token di testo + immagine + video partecipano alla loss dallo step 1, non aggiunti dopo |
| Debito di allineamento | "Penalità a posteriori" | Regressione misurabile nelle abilità testuali e nella coerenza delle risposte che deriva dall'attaccare la visione a un LLM congelato |
| V2PE | "Codifica di posizione visiva variabile" | Allocazione apprendibile della codifica di posizione per modalità; il successore di M-RoPE in InternVL3 |
| ViR | "Router di risoluzione" | Piccolo classificatore che sceglie la risoluzione minima necessaria per query prima della codifica, risparmiando token in inferenza |
| DvD | "Deploy disaccoppiato" | Encoder visivo su una GPU, LLM su un'altra, con passaggio in streaming; raddoppia il throughput per VLM grandi |
| InternVL-U | "Comprensione + generazione unificate" | Seguito del 2026 che aggiunge head di generazione di immagini al backbone pre-addestrato nativamente |
| Corpus interleaved | "OBELICS / MMC4" | Documenti con testo e immagini nel loro ordine naturale di lettura; la materia prima del pretraining nativo |

## Letture consigliate

- [Chen et al. — InternVL 1 (arXiv:2312.14238)](https://arxiv.org/abs/2312.14238)
- [Zhu et al. — InternVL3 (arXiv:2504.10479)](https://arxiv.org/abs/2504.10479)
- [InternVL3.5 (arXiv:2508.18265)](https://arxiv.org/abs/2508.18265)
- [InternVL-U (arXiv:2603.09877)](https://arxiv.org/abs/2603.09877)
- [Zhang et al. — MM1.5 (arXiv:2409.20566)](https://arxiv.org/abs/2409.20566)
