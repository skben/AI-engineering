# Vision-Language Pretraining

> L'encoder, la proiezione e il decoder sono collegati. Ora addestrali insieme. Due obiettivi guidano l'apprendimento: una loss contrastiva immagine-testo (InfoNCE) che avvicina le coppie corrispondenti nello spazio di embedding congiunto, e una loss di language modeling che chiede al decoder di scrivere la didascalia di ogni immagine. Combinate, insegnano alla rete sia a trovare l'immagine giusta per una didascalia sia a scrivere una didascalia per l'immagine.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37 (Track B foundations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare la loss contrastiva InfoNCE su un batch di coppie immagine-didascalia.
- Comporre la loss contrastiva con la loss di language modeling autoregressivo.
- Sintetizzare un corpus mock di 200 coppie immagine-didascalia senza scaricare alcun dataset reale.
- Eseguire un ciclo di addestramento demo di 50 step e osservare la diminuzione di entrambe le loss.

## Il problema

Un modello vision-language ha bisogno di due abilità. Deve ordinare: data una didascalia, trovare l'immagine giusta tra molte. Deve generare: data un'immagine, scrivere una didascalia. Pre-addestrare il modello su una sola abilità dà mezzo sistema. CLIP ha centrato l'ordinamento ma non sa scrivere didascalie. GPT-4V sa scrivere didascalie ma usa una testa di retrieval separata per l'ordinamento. Il pre-addestramento multi-obiettivo ottiene entrambe in un solo passaggio.

InfoNCE gestisce la metà dell'ordinamento. Per un batch di N coppie, il modello tratta le N coppie corrispondenti come positivi e le `N^2 - N` coppie non corrispondenti come negativi, poi applica una loss di cross-entropy alla matrice di similarità `(N, N)` risultante. La loss LM gestisce la metà della generazione: la predizione standard del token successivo condizionata sull'immagine. Entrambe le loss sono differenziabili e condividono i pesi di encoder e projector; il decoder si addestra solo con la loss LM.

## Il concetto

```mermaid
flowchart TB
  Batch[batch of N image-caption pairs] --> Enc[vision encoder]
  Batch --> Tok[tokenize captions]
  Enc --> Pool[CLS pool + projection]
  Tok --> TxtEnc[text encoder mean pool]
  Pool --> ImgEmb[image embeddings N x D]
  TxtEnc --> TxtEmb[text embeddings N x D]
  ImgEmb --> Sim[similarity matrix N x N]
  TxtEmb --> Sim
  Sim --> CL[InfoNCE bidirectional]
  Enc --> Dec[cross-attention decoder]
  Tok --> Dec
  Dec --> LM[language modeling cross-entropy]
  CL --> Total[contrastive + LM]
  LM --> Total
```

### InfoNCE in un paragrafo

Impila gli N embedding di immagine come righe e gli N embedding di testo come righe. Normalizza L2 entrambi. Calcola la matrice `N x N` `S = I T^T / tau`, dove `tau` è una temperatura appresa. Le voci diagonali sono le coppie corrispondenti; le voci fuori diagonale sono i negativi. Applica la cross-entropy con target `argmax` lungo la diagonale: la riga `i` deve avere la voce più alta nella colonna `i`. Fai lo stesso in modo simmetrico lungo le colonne. Il totale è la media dei due. Questa è la loss di CLIP in otto righe.

### La temperatura conta

La temperatura `tau` controlla quanto è piccato il softmax. Troppo piccola (es. `tau = 0.01`) e il gradiente viene solo dal negativo più difficile, l'addestramento è rumoroso. Troppo grande e il softmax si appiattisce e il gradiente svanisce. CLIP apprende `tau` come parametro; la demo qui fa lo stesso.

### Loss di language modeling

Il decoder consuma i token di memoria dell'immagine tramite cross-attention e predice il token successivo a ogni posizione. La loss è la cross-entropy standard con il target della posizione successiva. Le posizioni di padding sono escluse dalla loss.

### Combinare le loss

`total = contrastive + lm_weight * lm`, dove `lm_weight` è uno scalare (spesso 1.0). Le due loss condividono i gradienti verso encoder e proiezione; il decoder riceve il gradiente solo dalla loss LM. Questa è la ricetta multi-task usata da CoCa e BLIP, con pesi diversi. SigLIP tiene solo il termine contrastivo e sostituisce il softmax con una loss sigmoide a coppie.

| Componente | Superficie di loss | Influenza |
|-----------|--------------|---------|
| InfoNCE | Ordinamento delle coppie nello spazio congiunto | Encoder + proiezione + testa di testo |
| LM | Predizione dei token condizionata sull'immagine | Encoder + proiezione + decoder |
| Combinata | Multi-task | Tutto lo stack |

### Perché 50 step bastano per una demo

Il corpus mock è un insieme sintetico di 200 coppie con immagini casuali e id di didascalia casuali. Dopo 50 step di SGD con batch size 16, entrambe le loss calano in modo visibile anche se i valori assoluti restano sopra quelli che otterrebbe un modello su dati reali. Lo scopo della demo è confermare che l'impianto dei gradienti funziona end to end e che aggiungere la loss LM non destabilizza l'obiettivo contrastivo.

```figure
ch-infonce-diagonal
```

## Costruiscilo

`code/main.py` implementa:

- `MultimodalModel`, che combina un piccolo encoder ViT, il projector MLP, un minuscolo encoder lato testo (mean pool sugli id in embedding) e il decoder a cross-attention della lezione 61.
- `info_nce_loss(image_emb, text_emb, temperature)`, la loss contrastiva bidirezionale in stile CLIP.
- `lm_loss(logits, target_ids, padding_id)`, cross-entropy mascherata sul token successivo.
- `make_mock_corpus(seed, n_pairs)`, che restituisce 200 coppie deterministiche (immagine, caption_ids).
- Un ciclo di addestramento che esegue 50 step con batch size 16, ottimizzatore Adam e un parametro log-temperatura appreso. Entrambe le loss vengono stampate ogni 5 step.

Eseguila:

```bash
python3 code/main.py
```

Output: la loss contrastiva scende da circa `ln(16) = 2.77` verso 2.4; la loss LM scende dalla baseline uniforme casuale di `ln(512) ≈ 6.24` verso circa 4.7. Entrambe le diminuzioni provano che il gradiente è collegato correttamente. I modelli reali si addestrano per milioni di step; le dinamiche sono le stesse.

## Usalo

Questa è la stessa ricetta di loss presente in:

- **CLIP (2021).** Solo contrastiva immagine-testo, con una sonda separata per le didascalie a encoder congelato.
- **CoCa (2022).** Contrastiva immagine-testo più loss LM di captioning in un solo modello. Esattamente lo schema che costruisce questa lezione.
- **BLIP (2022) e BLIP-2.** Contrastiva più LM più testa di image-text matching. Tre loss combinate.
- **SigLIP (2023).** Sostituisce InfoNCE con una loss sigmoide a coppie; stesso ruolo contrastivo, forma funzionale diversa.
- **Famiglia LLaVA.** Addestramento in due fasi: la prima è l'allineamento (coseno su un LM congelato), la seconda aggiunge la loss LM con un LM scongelato. La lezione 60 corrisponde alla prima fase; questa lezione corrisponde alla seconda.

## Test

`code/test_main.py` copre:

- la loss InfoNCE è simmetrica tra righe di immagine e di testo
- la loss InfoNCE restituisce 0 quando la matrice di similarità è una diagonale perfetta di grandi numeri positivi
- la loss LM maschera correttamente le posizioni di padding
- il forward pass del modello produce entrambe le loss senza errori
- un ciclo di addestramento di 5 step riduce la loss combinata

Eseguili:

```bash
python3 -m unittest code/test_main.py
```

## Esercizi

1. Sostituisci InfoNCE con la loss sigmoide a coppie in stile SigLIP e confronta la convergenza sul corpus mock.

2. Aggiungi un passo di hard-negative mining: a batch alterni, seleziona la coppia fuori diagonale più difficile del batch precedente e aggiungila. Addestra e verifica se la loss contrastiva scende più in fretta.

3. Aggiungi una testa binaria di image-text matching sopra l'embedding congiunto (vero/falso: queste coppie corrispondono?) come terza loss, replicando la configurazione a tre head di BLIP.

4. Sostituisci il corpus mock con sequenze di id di didascalia tratte da una catena di Markov la cui matrice di transizione è condizionata dall'hash dell'immagine. La loss di captioning dovrebbe scendere ancora di più perché c'è un vero segnale apprendibile.

5. Addestra lo stesso modello con `lm_weight = 0` e poi con `lm_weight = 1`. Confronta la loss contrastiva; la loss LM non dovrebbe far regredire l'obiettivo di ordinamento.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| InfoNCE | Noise contrastive estimation: cross-entropy su una matrice di similarità |
| Temperatura | Scalare che controlla quanto è piccato il softmax contrastivo |
| Hard negative | Una coppia fuori diagonale che il modello trova confusa, utile per il campionamento |
| Loss LM | Cross-entropy standard sul token successivo lato captioning |
| Spazio di embedding congiunto | Lo spazio condiviso in cui vivono i vettori di immagine e di testo dopo la proiezione |

## Letture consigliate

- Il paper CLIP per la ricetta contrastiva originale.
- Il paper CoCa per contrastiva più captioning in un solo modello.
- Il paper SigLIP per la variante con loss sigmoide a coppie e perché scala meglio.
