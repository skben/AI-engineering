# DualPipe Parallelism

> DeepSeek-V3 è stato addestrato su 2.048 GPU H800, con gli expert MoE distribuiti tra i nodi. La comunicazione all-to-all tra nodi per gli expert costava 1 GPU-ora di comunicazione per ogni GPU-ora di calcolo. Le GPU restavano inattive metà del tempo. DualPipe (DeepSeek, dic 2024) è una pipeline bidirezionale che sovrappone il calcolo forward e backward alle comunicazioni all-to-all che questi innescano. Le bolle diminuiscono, il throughput sale, e tenere due copie dei parametri del modello (il "dual" che dà il nome) costa poco, visto che l'Expert Parallelism distribuisce comunque gli expert tra i rank. Questa lezione è una guida di tipo Learn a ciò che DualPipe fa davvero, e a perché il raffinamento DualPipeV di Sea AI Lab elimina il costo di parametri doppio a spese di una bolla leggermente più ampia.

**Type:** Learn
**Languages:** Python (stdlib, schedule simulator), Rust
**Prerequisites:** Phase 10 · 05 (distributed training, FSDP, DeepSpeed), Phase 10 · 14 (open-model architectures and MoE)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Nominare i quattro componenti di un chunk forward-backward di DualPipe e spiegare perché ciascuno ha la propria finestra di sovrapposizione.
- Spiegare il problema delle bolle di pipeline su larga scala, e cosa significa "senza bolle" in pratica rispetto al marketing.
- Tracciare a mano uno schedule DualPipe per 8 rank PP e 16 micro-batch e verificare che i flussi forward e inverso riempiano a vicenda gli slot inattivi.
- Enunciare il compromesso di DualPipeV (Sea AI Lab, 2025): elimina la replica doppia dei parametri al costo di una bolla leggermente più grande quando l'Expert Parallelism è inattivo.

## Il problema

Addestrare un modello MoE da 671B su 2k GPU H800 si scontra con tre colli di bottiglia che si sommano:

1. **Pressione sulla memoria.** Ogni GPU contiene una porzione del modello. La memoria delle attivazioni a sequenza 8k su 61 layer con 128 head è enorme.
2. **Bolle di pipeline.** Il pipeline parallelism tradizionale (GPipe, 1F1B) lascia le GPU inattive mentre aspettano l'input o il gradiente del proprio stadio. Con 8 stadi, circa il 12% del tempo GPU può essere bolla anche con lo scheduling 1F1B.
3. **All-to-all tra nodi.** L'MoE con expert parallelism distribuisce gli expert tra i nodi. Ogni forward pass innesca un all-to-all per inviare i token ai loro expert, e un altro per ricombinarli. Con 2k GPU diventa facilmente un rapporto 1:1 tra calcolo e comunicazione.

Ognuno ha soluzioni separate: il gradient checkpointing per la memoria, Zero Bubble (Sea AI Lab, 2023) per le bolle di pipeline, kernel di comunicazione per l'expert parallelism per l'all-to-all. Ciò che fa DualPipe è farli funzionare insieme. Lo schedule sovrappone calcolo e comunicazione all'interno di un singolo chunk forward-backward, inietta micro-batch da entrambe le estremità della pipeline contemporaneamente, e usa lo schedule risultante per nascondere l'all-to-all dentro le finestre di calcolo.

Risultato riportato: quasi eliminazione delle bolle di pipeline, oltre il 95% di utilizzo delle GPU nell'addestramento di DeepSeek-V3 su 14.8T token.

## Il concetto

### Ripasso del pipeline parallelism

Dividi un modello di N layer su P dispositivi. Il dispositivo `i` contiene i layer da `i * N/P` a `(i+1) * N/P - 1`. Un micro-batch scorre in forward attraverso i dispositivi da 0 a P-1, poi in backward da P-1 a 0. Ogni dispositivo può iniziare il proprio stadio forward solo quando il dispositivo precedente gli invia l'output, e può iniziare il backward solo quando il dispositivo a valle gli invia il gradiente.

GPipe (Huang et al., 2019) schedula un micro-batch alla volta, il che spreca la maggior parte del tempo GPU. 1F1B (Narayanan et al., 2021) alterna passaggi forward e backward per più micro-batch. Zero Bubble (Qi et al., 2023) divide il backward in due parti, backward-for-input (B) e backward-for-weights (W), e le schedula per riempire la bolla. Dopo Zero Bubble, la pipeline è quasi compatta.

DualPipe è il passo successivo. Aggiunge due idee:

### Idea 1: scomposizione del chunk

Ogni chunk forward è diviso in quattro componenti:

- **Attention.** Proiezioni Q/K/V, attenzione, proiezione di output.
- **All-to-all dispatch.** Comunicazione tra nodi che invia i token ai loro expert.
- **MLP.** Il calcolo degli expert MoE.
- **All-to-all combine.** Comunicazione tra nodi che riporta indietro gli output degli expert.

Un chunk backward aggiunge le versioni a gradiente di ciascuno. DualPipe li schedula in modo che l'all-to-all dispatch avvenga in parallelo al calcolo di attention del chunk successivo, e l'all-to-all combine in parallelo al calcolo dell'MLP del chunk seguente.

### Idea 2: scheduling bidirezionale

La maggior parte degli schedule di pipeline inietta i micro-batch dallo stadio 0 e li fa scorrere verso lo stadio P-1. DualPipe inietta i micro-batch da ENTRAMBE le estremità. Lo stadio 0 vede micro-batch forward che hanno origine lì; anche lo stadio P-1 vede micro-batch forward che hanno origine lì. I due flussi si incontrano a metà.

Perché funzioni, il dispositivo `i` deve contenere SIA il layer `i` della parte iniziale della pipeline SIA il layer `P - 1 - i` della parte finale. Questa è la parte "dual" di DualPipe: ogni dispositivo tiene due copie dei layer del modello che deve servire (una per ogni direzione). Alla scala di DeepSeek-V3, è un costo di replica dei parametri di 2x. È sostenibile perché l'Expert Parallelism distribuisce già gli expert MoE in modo così sottile che replicare due volte i layer non-expert è poca cosa.

Fatto cruciale, il flusso forward in una direzione e il flusso backward nell'altra si sovrappongono esattamente dove ci sarebbero le bolle in uno schedule a direzione singola. Le bolle spariscono.

### Uno schedule tracciato a mano

Considera P = 4 rank, 8 micro-batch, divisi 4 forward / 4 inversi. Il tempo scorre da sinistra a destra; le righe sono i rank dei dispositivi.

```
           Time →
rank 0:  F1 F2 F3 F4  F5R F6R F7R F8R  B1 B2 B3 B4  ...
rank 1:     F1 F2 F3  F4/F5R F6R F7R   B1 B2 ...
rank 2:        F1 F2  F3/F5R F4/F6R    B1 ...
rank 3:           F1  F2/F5R F3/F6R    ...
```

Leggendo la notazione "F4/F5R": il rank 1 esegue il forward del micro-batch 4 (da sinistra a destra nella pipeline) E il forward del micro-batch 5 (da destra a sinistra) nello stesso slot temporale. Questo è ciò che "bidirezionale" significa operativamente.

Al rank 2 i flussi incrociati si sovrappongono prima, ai rank 0 e P-1 si sovrappongono più tardi. Nella fase centrale stabile dello schedule, ogni rank esegue il forward in una direzione sovrapposto al backward nell'altra. Il calcolo è sempre occupato. Gli all-to-all dispatch del forward pass si nascondono dentro il calcolo backward. Gli all-to-all combine si nascondono dentro il calcolo forward. Le bolle vengono spremute via.

### Conteggio delle bolle

Bolla standard della pipeline 1F1B (tempo sprecato per rank):

```
bubble_1F1B = (P - 1) * forward_chunk_time
```

Il raffinamento Zero Bubble la riduce ma non a zero. DualPipe, nella fase stabile, ha bolla zero se il numero di micro-batch è divisibile per 2 volte la profondità della pipeline. Fuori dalla fase stabile (warmup e cooldown) c'è un po' di bolla, ma non cresce con il numero di micro-batch: una proprietà chiave che il paper mette in evidenza.

In termini di marketing: "senza bolle". In termini tecnici: le bolle non crescono con il numero di micro-batch. L'analisi successiva di Sea AI Lab (DualPipeV / Cut-in-half) mostra lo zero-bubble completo solo quando l'Expert Parallelism non è il collo di bottiglia; con l'all-to-all guidato dall'EP, un qualche compromesso di scheduling è sempre presente.

### DualPipeV, il raffinamento

Sea AI Lab (2025) ha osservato che la replica doppia dei parametri è uno spreco quando la sovrapposizione della comunicazione EP non è lo scopo. Il loro schedule DualPipeV ripiega l'iniezione bidirezionale in uno schedule a "V" che gira su una sola copia dei parametri. La bolla è leggermente più grande di quella di DualPipe, ma il risparmio di memoria è sostanziale. DeepSeek ha adottato DualPipeV nella propria implementazione open source di DualPipe come modalità con EP spento.

Il compromesso:

| Caratteristica | DualPipe | DualPipeV | 1F1B | Zero Bubble |
|---------|---------|-----------|------|------------|
| Copie dei parametri per dispositivo | 2 | 1 | 1 | 1 |
| Bolla rispetto ai micro-batch | costante | piccola crescita | cresce | cresce |
| Sovrapposizione calcolo-comunicazione | completa | parziale | minima | parziale |
| Quando usarlo | MoE con molto EP | denso o con poco EP | baseline | qualsiasi pipeline |

### Cosa significa per un addestramento da 14.8T token

Il pre-addestramento di DeepSeek-V3 ha consumato 14.8T token su 2.048 GPU H800 in circa 2.8M GPU-ore. Con un 1F1B ingenuo, ne avrebbero perso il 12-15% in bolle di pipeline: 340-420K GPU-ore, abbastanza per addestrare un intero modello da 70B. DualPipe ne ha recuperata la maggior parte. Quantificare direttamente il contributo è difficile senza i log interni, ma l'affermazione nel paper è un utilizzo GPU superiore al 95% in media durante l'addestramento.

Per esecuzioni più piccole (sotto 1k GPU), DualPipe è eccessivo: le bolle di pipeline sono più piccole rispetto al costo totale, e l'addestramento di modelli densi raramente incontra il collo di bottiglia dell'all-to-all. Per l'addestramento MoE di frontiera su scala di migliaia di GPU, è di fatto necessario.

### Dove si colloca nello stack

- Complementare a **FSDP** (Phase 10 · 05). FSDP suddivide in shard i parametri del modello tra i rank; DualPipe schedula il calcolo tra i rank. Si combinano.
- Compatibile con lo sharding dei gradienti di **ZeRO-3**. La contabilità per la replica a due copie deve cooperare con i gradienti shardati di ZeRO.
- Richiede **kernel all-to-all personalizzati** ottimizzati per la topologia specifica del cluster. I kernel open source di DeepSeek sono l'implementazione di riferimento.

```figure
expert-capacity
```

## Usalo

`code/main.py` è un simulatore di schedule di pipeline. Prende `(P, n_micro_batches, schedule)` e stampa l'utilizzo in fase stabile per ciascuno tra 1F1B, Zero Bubble, DualPipe e DualPipeV. È uno strumento didattico: i numeri corrispondono alle affermazioni qualitative dei paper, non sono un'affermazione sullo speedup misurato in produzione.

Il valore del simulatore: eseguilo con diversi P e numeri di micro-batch e osserva come la frazione di bolla cresce per 1F1B ma non per DualPipe.

Considerazioni di integrazione per un vero addestramento:

- Scegli una profondità di pipeline parallela che divida in modo netto il tuo numero di micro-batch.
- Assicurati che la tua mesh di expert parallelism supporti l'all-to-all bidirezionale. I kernel di DeepSeek sono il riferimento.
- Aspettati di bruciare una settimana di debugging sullo schedule stesso la prima volta. La contabilità è delicata.
- Monitora l'utilizzo GPU per rank, non solo aggregato. Il beneficio di DualPipe viene dallo stringere i rank più lenti (straggler).

## Mettilo in produzione

Questa lezione produce `outputs/skill-dualpipe-planner.md`. Data la specifica di un cluster di addestramento (numero di GPU, topologia, interconnessione, forma del modello), raccomanda una strategia di pipeline parallelism, l'algoritmo di scheduling da usare e la frazione di bolla attesa alla scala target.

## Esercizi

1. Esegui `code/main.py` su `(P=8, micro_batches=16, schedule=dualpipe)` e `(P=8, micro_batches=16, schedule=1f1b)`. Calcola la differenza di utilizzo delle GPU ed esprimila come GPU-ore recuperate per milione di token di addestramento.

2. Disegna a mano la tabella dello schedule per `(P=4, micro_batches=8, schedule=dualpipe)`. Marca ogni slot temporale con l'ID del micro-batch e la direzione. Individua il primo slot temporale in cui le bolle sono assenti.

3. Leggi la Figura 5 del technical report di DeepSeek-V3 (arXiv:2412.19437). Individua la finestra di sovrapposizione per l'all-to-all dispatch dentro un chunk forward di DualPipe. Spiega come lo schedule di calcolo lo nasconde.

4. Calcola l'overhead di parametri 2x di DualPipe per un modello denso da 70B con P=8 stadi di pipeline e per un modello MoE da 671B con P=16 stadi di pipeline. Mostra perché l'overhead del caso MoE è proporzionalmente più piccolo (la maggior parte dei parametri sono expert, shardati su un grande gruppo EP).

5. Confronta DualPipe con Chimera (uno scheduler bidirezionale concorrente del 2021). Individua le due proprietà specifiche che DualPipe ha aggiunto e Chimera non aveva, usando come riferimento la Sezione 3.4 del paper.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Bolla di pipeline | "Tempo inattivo per rank" | Cicli GPU sprecati perché uno stadio di pipeline aspetta il proprio input o gradiente |
| 1F1B | "Schedule di pipeline predefinito" | Scheduling con un forward / un backward alternati; la baseline che DualPipe batte |
| Zero Bubble | "Sea AI Lab 2023" | Divide il backward in B (gradiente dell'input) e W (gradiente dei pesi); stringe quasi del tutto la pipeline |
| DualPipe | "Schedule di DeepSeek-V3" | Pipeline bidirezionale + sovrapposizione calcolo-comunicazione; le bolle non crescono con il numero di micro-batch |
| DualPipeV | "Cut-in-half" | Raffinamento a V che elimina la replica doppia dei parametri al costo di bolle leggermente più grandi |
| Chunk | "Unità di lavoro della pipeline" | Un passaggio forward o backward di un micro-batch attraverso uno stadio di pipeline |
| All-to-all dispatch | "Invia i token agli expert" | Comunicazione tra nodi che instrada i token verso gli expert MoE assegnati |
| All-to-all combine | "Riporta indietro gli output degli expert" | Comunicazione tra nodi che raccoglie gli output degli expert dopo l'MLP |
| Expert Parallelism (EP) | "Expert tra le GPU" | Distribuisce gli expert MoE tra i rank, così GPU diverse tengono expert diversi |
| Pipeline Parallelism (PP) | "Layer tra le GPU" | Distribuisce i layer del modello tra i rank; la dimensione che DualPipe schedula |
| Frazione di bolla | "Tempo GPU sprecato" | (bubble_time / total_time); la frazione che DualPipe porta verso zero |

## Letture consigliate

- [DeepSeek-AI — DeepSeek-V3 Technical Report (arXiv:2412.19437), Section 3.3.2 and Figure 5](https://arxiv.org/abs/2412.19437) — il riferimento primario per DualPipe
- [DeepSeek — DualPipe GitHub repository](https://github.com/deepseek-ai/DualPipe) — l'implementazione open source di riferimento, inclusa la modalità DualPipeV (Cut-in-half)
- [Qi et al. — Zero Bubble Pipeline Parallelism (arXiv:2401.10241, Sea AI Lab 2023)](https://arxiv.org/abs/2401.10241) — il predecessore Zero Bubble
- [Sea AI Lab — DualPipe could be better without the Dual](https://sail.sea.com/blog/articles/63) — l'analisi DualPipeV che ha ispirato la modalità EP-off di DeepSeek
- [Narayanan et al. — PipeDream / 1F1B (arXiv:1806.03377, 2018-2021)](https://arxiv.org/abs/1806.03377) — lo schedule 1F1B con cui DualPipe si confronta
- [Huang et al. — GPipe (arXiv:1811.06965, 2018)](https://arxiv.org/abs/1811.06965) — il paper originale sul pipeline parallelism e sul problema delle bolle
