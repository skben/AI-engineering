# Flamingo e la gated cross-attention per VLM few-shot

> Flamingo di DeepMind (2022) ha fatto due cose prima di chiunque altro. Ha mostrato che un singolo modello può elaborare sequenze arbitrariamente intercalate di immagini, video e testo. E ha mostrato che i VLM possono imparare in-context: dai un prompt few-shot con tre coppie di esempio (immagine, didascalia) e il modello scrive la didascalia di una nuova immagine senza alcun passo di gradiente. Il meccanismo: layer di gated cross-attention inseriti tra i layer esistenti dell'LLM congelato, con un gate tanh appreso che parte da zero, così all'inizializzazione la capacità testuale dell'LLM resta intatta. Questa lezione percorre il Perceiver resampler e l'architettura a gated cross-attention di Flamingo, l'antenato degli input intercalati di Gemini e dei token visivi di Idefics2.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, gated cross-attention + Perceiver resampler demo)
**Prerequisites:** Phase 12 · 03 (BLIP-2 Q-Former)
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Spiegare come la gated cross-attention preserva all'inizializzazione la capacità testuale di un LLM congelato grazie a tanh(gate) = 0.
- Seguire passo per passo un Perceiver resampler: N patch dell'immagine → K query "latenti" fisse tramite cross-attention.
- Descrivere come Flamingo gestisce sequenze intercalate di immagini e testo con un mascheramento causale che rispetta la posizione delle immagini.
- Riprodurre la struttura di un prompt multimodale few-shot (3 esempi immagine-didascalia e poi un'immagine di query).

## Il problema

BLIP-2 inserisce 32 token visivi nel layer di input di un LLM congelato. Funziona con un'immagine per prompt. Ma se vuoi fornire *molte* immagini intercalate con il testo, come in "ecco l'immagine A, descrivila; ecco l'immagine B, descrivila; ora ecco l'immagine C, descrivila"? La self-attention dell'LLM dovrebbe gestire token di immagine e token di testo in un unico flusso, e decidere quali posizioni possono prestare attenzione a quali immagini diventa complicato.

La risposta di Flamingo: non toccare affatto il flusso di input dell'LLM. Inserisci layer di cross-attention aggiuntivi tra i blocchi esistenti dell'LLM. I token di testo continuano ad attraversare la self-attention causale dell'LLM come sempre. Ogni pochi blocchi dell'LLM, i token di testo fanno anche cross-attention sulle feature dell'immagine tramite un nuovo layer con gate. Il gate (inizializzato a zero) fa sì che al passo zero i nuovi layer non facciano nulla: il modello si comporta esattamente come l'LLM preaddestrato. Man mano che l'addestramento procede, il gate si apre e l'informazione visiva comincia a fluire.

La seconda domanda a cui Flamingo ha risposto: come gestisci un numero variabile di immagini (0, 1 o molte) per prompt? Con un Perceiver resampler, un piccolo modulo di cross-attention che prende il numero di patch che hai, qualunque sia, e produce un numero fisso di token visivi latenti per immagine. Il totale cresce con il numero di immagini, ma ogni token di testo legge solo i latenti di una singola immagine. Quindi ciò che un singolo token di testo vede nella cross-attention ha la stessa forma, indipendentemente da quante immagini ci sono nel prompt.

## Il concetto

### L'LLM congelato

Flamingo parte da un LLM Chinchilla 70B congelato. Tutti i 70B di pesi restano intatti. La self-attention testuale e la FFN esistenti funzionano normalmente.

### Perceiver resampler

Per ogni immagine nel prompt, il ViT produce $N$ token di patch. Il Perceiver resampler ha $K$ latenti apprendibili fissi (Flamingo usa $K=64$). Ogni blocco del resampler ha due sotto-passi:

1. Cross-attention: i $K$ latenti prestano attenzione agli $N$ token di patch (Q dai latenti, K/V dalle patch).
2. Self-attention + FFN all'interno dei latenti.

Dopo 6 blocchi del resampler, l'output è $K=64$ token visivi di dimensione 1024, indipendentemente da quante patch ha prodotto il ViT. Un'immagine 224x224 (196 patch) e una 480x480 (900 patch) escono entrambe come 64 token del resampler.

Per i video il resampler si applica nel tempo: le patch di ogni frame producono 64 latenti, e una codifica posizionale temporale permette al modello di distinguere $t=0$ da $t=N$. L'intero video diventa $T \cdot 64$ token visivi.

### Gated cross-attention

Ogni $M$ layer dell'LLM congelato (Flamingo usa $M=4$), inserisci un nuovo blocco di gated cross-attention:

```
x_after_llm_block = llm_block(x_before)
cross = cross_attn(x_after, resampler_output)
gated = tanh(alpha) * cross + x_after
x_before_next_block = gated
```

- `alpha` è uno scalare apprendibile inizializzato a zero.
- `tanh(0) = 0`, quindi all'inizializzazione il ramo con gate contribuisce zero.
- Man mano che `alpha` si allontana da zero, il contributo della cross-attention cresce in modo graduale.
- La connessione residua fa sì che anche un gate completamente aperto non sovrascriva la rappresentazione testuale dell'LLM: aggiunge solo informazione visiva sopra di essa.

Questa è la scelta progettuale più importante di Flamingo: il condizionamento visivo è additivo, controllato da un gate e nullo all'inizializzazione. Un Flamingo al passo 0 è un Chinchilla 70B perfetto sugli input di solo testo.

### Cross-attention mascherata per input intercalati

In un prompt come "<image A> caption A <image B> caption B <image C> ?", ogni token di testo dovrebbe vedere solo le immagini che lo precedono nella sequenza. La maschera di cross-attention impone questo: il token di testo in posizione `t` presta attenzione solo ai token del resampler dell'immagine `i_t`, dove `i_t` è l'immagine più recente prima della posizione `t`; i token di tutte le altre immagini sono mascherati. "Vede solo l'ultima immagine precedente" e "vede tutte le immagini precedenti" sono entrambe scelte valide; Flamingo ha scelto la prima.

### Apprendimento few-shot in-context

Un prompt di Flamingo ha questo aspetto:

```
<image1> A photo of a cat. <image2> A photo of a dog. <image3> A photo of a
```

Il modello riconosce lo schema di completamento e produce "bird" (o qualunque cosa mostri image3). Nessun passo di gradiente. La capacità di apprendimento in-context dell'LLM congelato passa attraverso la gated cross-attention: è questo il punto chiave del paper e il motivo per cui conta.

### Dati di addestramento

Flamingo è stato addestrato su tre dataset:

1. MultiModal MassiveWeb (M3W): 43M pagine web con immagini e testo intercalati, ricostruendo l'ordine di lettura.
2. Coppie immagine-testo: ALIGN (1.8B coppie) più LTIP (312M coppie), circa 2.1B coppie in totale.
3. Coppie video-testo (VTP): 27M brevi clip video.

OBELICS (2023) è una riproduzione open del corpus web intercalato, su cui si addestrano Idefics, Idefics2 e la maggior parte dei modelli open "alla Flamingo".

### OpenFlamingo e Otter

OpenFlamingo (2023) è la riproduzione open. Architettura identica (Perceiver resampler + gated cross-attention su LLaMA o MPT congelati). Checkpoint da 3B, 4B e 9B. La qualità resta sotto Flamingo per via dell'LLM di base più piccolo e dei dati più scarsi.

Otter (2023) si basa su OpenFlamingo con un instruction tuning su MIMIC-IT (un dataset di istruzioni multimodali) e mostra che la gated cross-attention funziona anche per seguire istruzioni.

### I discendenti

- Idefics / Idefics2 / Idefics3: la linea di gated cross-attention di Hugging Face, via via più semplice (Idefics2 ha eliminato il resampler a favore di token di patch diretti con pooling adattivo).
- Transizione da Flamingo a Chameleon: nel 2024 molti team sono passati all'early fusion (Lezione 12.11); la gated cross-attention alla Flamingo resta in produzione dove è necessario congelare il backbone.
- Input intercalato di Gemini: concettualmente eredita la flessibilità del formato intercalato di Flamingo, anche se il meccanismo esatto è proprietario.

### Confronto con BLIP-2

| | BLIP-2 | Flamingo |
|---|---|---|
| Ponte visivo | Q-Former una volta all'input | Gated cross-attention ogni M layer |
| Token visivi | 32 per immagine | 64 per immagine per layer di cross-attn |
| LLM congelato | Sì | Sì |
| Few-shot in-context | Debole | Forte, il fulcro del paper |
| Input intercalati | Nessun supporto nativo | Sì, è l'obiettivo del design |
| Dati di addestramento | 130M coppie | ~2.1B coppie + 27M clip video + 43M pagine intercalate |
| Numero di parametri | 188M addestrati | ~10B addestrati (layer di cross-attn) |
| Calcolo | Giorni su 8 A100 | Settimane su migliaia di TPUv4 |

Scegli BLIP-2 per VQA su immagine singola con budget limitato. Scegli Flamingo/Idefics2 per ragionamento intercalato, few-shot o su più immagini.

```figure
cross-attention-fusion
```

## Usalo

`code/main.py` mostra:

1. Un Perceiver resampler su 36 token di patch finti con 8 latenti apprendibili (cross-attention in Python puro).
2. Un passo di gated cross-attention con `alpha = 0` → l'output è uguale all'input (LLM invariato), poi `alpha = 2.0` → il contributo visivo viene mescolato.
3. Un costruttore di maschere intercalate che produce la maschera di attenzione 2D per una sequenza "(image 1) (text 1) (image 2) (text 2)".

## Mettilo in produzione

Questa lezione produce `outputs/skill-gated-bridge-diagnostic.md`. Data la configurazione di un VLM open (resampler sì/no, frequenza della cross-attn, schema del gate), identifica gli elementi della linea Flamingo e spiega la strategia di congelamento. Utile per capire perché un fine-tuning ha peggiorato le prestazioni sul testo (risposta: il gate si è aperto troppo, troppo in fretta).

## Esercizi

1. Calcola il numero di parametri visivi di Flamingo-9B: LLM da 9B + 1.4B di layer di gated cross-attention + 64M di resampler. Quale frazione dei parametri totali viene addestrata?

2. Implementa il residuo con gate `y = tanh(alpha) * cross + x` in PyTorch. Mostra sperimentalmente che con `alpha=0` vale esattamente `y==x` all'inizializzazione.

3. Leggi la Sezione 3.2 di OpenFlamingo (arXiv:2308.01390) su come gestiscono più immagini in un batch quando ogni prompt ha un numero diverso di immagini. Descrivi la strategia di padding.

4. Perché la maschera di cross-attention di Flamingo permette a un token di testo di prestare attenzione *solo all'immagine precedente più recente* invece che a tutte le immagini precedenti? Leggi la Sezione 2.4 del paper di Flamingo e spiega il compromesso.

5. Few-shot in-context: costruisci un prompt con 4 esempi di "immagine → colore dell'oggetto principale" per una nuova variante di Flamingo. Descrivi l'andamento atteso dell'accuratezza al variare del numero di esempi da 0 a 8.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Perceiver resampler | "Cross-attention a latenti fissi" | Modulo che produce K token fissi da un numero variabile di patch in input |
| Gated cross-attention | "Ponte con gate tanh" | Layer residuo `y = tanh(alpha)*cross + x`, alpha apprendibile, inizializzato a 0 |
| Input intercalato | "Sequenza mista" | Formato di prompt con immagini e testo mescolati liberamente nell'ordine di lettura |
| LLM congelato | "Nessun gradiente sull'LLM" | I pesi dell'LLM testuale non si aggiornano; si addestrano solo il resampler e i layer di cross-attn |
| Few-shot | "Esempi in-context" | Fornisci alcune coppie (immagine, risposta) nel prompt; il modello generalizza senza fine-tuning |
| OBELICS | "Corpus web intercalato" | Dataset open di 141M pagine web con immagini e testo nell'ordine di lettura |
| Chinchilla | "Base congelata da 70B" | L'LLM testuale congelato di Flamingo, dal paper Chinchilla di DeepMind |
| Gate schedule | "Come si muove alpha" | La velocità con cui il gate della cross-attention si apre durante l'addestramento |
| Frequenza della cross-attn | "Ogni M layer" | Quanto spesso si inserisce un blocco di gated cross-attention; Flamingo usa $M=4$ |
| OpenFlamingo | "Riproduzione open" | Checkpoint open di MosaicML/LAION da 3-9B; architettura identica a Flamingo |

## Letture consigliate

- [Alayrac et al. — Flamingo (arXiv:2204.14198)](https://arxiv.org/abs/2204.14198) — il paper originale.
- [Awadalla et al. — OpenFlamingo (arXiv:2308.01390)](https://arxiv.org/abs/2308.01390) — riproduzione open.
- [Laurençon et al. — OBELICS (arXiv:2306.16527)](https://arxiv.org/abs/2306.16527) — corpus web intercalato.
- [Jaegle et al. — Perceiver IO (arXiv:2107.14795)](https://arxiv.org/abs/2107.14795) — l'architettura Perceiver generale.
- [Li et al. — Otter (arXiv:2305.03726)](https://arxiv.org/abs/2305.03726) — discendente di Flamingo con instruction tuning.
- [Laurençon et al. — Idefics2 (arXiv:2405.02246)](https://arxiv.org/abs/2405.02246) — semplificazione moderna dell'approccio di Flamingo.
