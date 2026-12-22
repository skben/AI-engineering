# Perché i transformer — I problemi delle RNN

> Le RNN elaborano i token uno alla volta. I transformer elaborano tutti i token insieme. Quella singola scommessa architetturale ha cambiato ogni curva di scaling nel deep learning dopo il 2017.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 3 (Deep Learning Core), Phase 5 · 09 (Sequence-to-Sequence), Phase 5 · 10 (Attention Mechanism)
**Time:** ~45 minutes

## Il problema

Prima del 2017, ogni modello di sequenze allo stato dell'arte del pianeta — linguaggio, traduzione, parlato — era una rete neurale ricorrente. LSTM e GRU hanno vinto i benchmark di traduzione, l'equivalente di ImageNet, per mezzo decennio. Erano l'unico strumento a disposizione.

Avevano tre debolezze fatali. Il calcolo sequenziale significava che non potevi parallelizzare lungo l'asse del tempo: il token `t+1` ha bisogno dello stato nascosto del token `t`. Una sequenza di 1,024 token significava 1,024 passi seriali su una GPU capace di 1,000,000 di operazioni in virgola mobile per ciclo. Il tempo reale di addestramento cresceva linearmente con la lunghezza della sequenza, su un hardware progettato per il parallelismo.

I gradienti che svaniscono (vanishing gradient) significavano che un'informazione di 50 token prima era già stata compressa attraverso 50 non linearità. Le unità ricorrenti con gate (LSTM, GRU) hanno attenuato la morsa ma non l'hanno mai eliminata. Le dipendenze a lungo raggio — "il libro che ho letto l'estate scorsa su un aereo per Kyoto era…" — fallivano di routine.

Gli stati nascosti di larghezza fissa significavano che l'encoder comprimeva l'intera sequenza sorgente in un singolo vettore prima che il decoder vedesse qualcosa. Non importa se la sorgente è di 5 token o di 500: il collo di bottiglia ha sempre la stessa forma.

L'articolo del 2017 "Attention Is All You Need" propose qualcosa di radicale: eliminare del tutto la ricorrenza. Lasciare che ogni posizione presti attenzione a ogni altra posizione in parallelo. Addestrare con un'unica grande moltiplicazione di matrici invece che con 1,024 moltiplicazioni sequenziali.

Entro il 2026 il risultato domina ogni modalità. Linguaggio (GPT-5, Claude 4, Llama 4), visione (ViT, DINOv2, SAM 3), audio (Whisper), biologia (AlphaFold 3), robotica (RT-2). Stesso blocco, input diversi.

## Il concetto

![Calcolo sequenziale della RNN contro attenzione parallela del transformer](../assets/rnn-vs-transformer.svg)

**La ricorrenza come collo di bottiglia.** Una RNN calcola $h_t = f(h_{t-1}, x_t)$. Ogni passo dipende dal precedente. Non puoi calcolare $h_5$ prima di $h_4$. Sulle GPU moderne con più di 10,000 core paralleli, su una sequenza lunga questo spreca il 99% del silicio.

**L'attenzione come broadcast.** La self-attention calcola `output_i = sum_j(a_ij * v_j)` per ogni coppia $(i, j)$ simultaneamente. L'intera matrice di attenzione N×N si riempie con un'unica matmul in batch. Nessun passo dipende da un altro. Le GPU la adorano.

**Il guadagno non è una costante.** È la differenza tra una profondità seriale $O(N)$ e una profondità seriale $O(1)$. In pratica, i transformer si addestrano 5–10× più velocemente per epoch a parità di hardware con N=512, e il divario cresce con la lunghezza della sequenza finché non si arriva al muro di memoria $O(N^2)$ dell'attenzione (che Flash Attention ha poi risolto — vedi Lezione 12).

**Quanto costano i transformer.** La memoria dell'attenzione scala come $O(N^2)$. Per un contesto da 2K va bene. Per un contesto da 128K servono finestre scorrevoli, estrapolazione RoPE, tiling di Flash Attention o varianti di linear attention. La ricorrenza era $O(N)$ sia in tempo sia in memoria; i transformer scambiano tempo con memoria e poi riguadagnano il tempo grazie al parallelismo.

**Lo spostamento del bias induttivo.** Le RNN assumono località e recenza. I transformer non assumono nulla: ogni coppia è candidata all'attenzione. Per questo i transformer hanno bisogno di più dati per addestrarsi bene, ma scalano più in là una volta che li hanno. Chinchilla (2022) lo ha formalizzato: con abbastanza token, un transformer batte sempre una RNN con lo stesso numero di parametri.

```figure
rnn-vs-parallel
```

## Costruiscilo

Qui non c'è nessuna rete neurale: simuliamo numericamente il collo di bottiglia di fondo, così senti il divario sul tuo laptop.

### Passo 1: misura la profondità seriale

Vedi `code/main.py`. Costruiamo due funzioni. Una codifica una sequenza come una catena di somme (seriale, come una RNN). L'altra la codifica come una riduzione parallela (broadcast, come l'attenzione). Stessa matematica, grafo delle dipendenze diverso.

```python
def rnn_style(xs):
    h = 0.0
    for x in xs:
        h = 0.9 * h + x   # can't parallelize: h depends on previous h
    return h

def attention_style(xs):
    return sum(xs) / len(xs)  # every x is independent
```

Misuriamo i tempi di entrambe su sequenze fino a 100,000 elementi. La versione RNN è $O(N)$ e usa una singola pipeline di CPU. Anche in puro Python, la riduzione in stile attenzione la batte da lunghezza ≥ 1,000, perché il `sum()` di Python è implementato in C e itera senza l'overhead dell'interprete a ogni passo.

### Passo 2: conta le operazioni teoriche

Entrambi gli algoritmi fanno N somme. La differenza è la *profondità delle dipendenze*: quante operazioni devono avvenire in sequenza prima che la successiva possa iniziare. Profondità RNN = N. Profondità dell'attenzione = log(N) con una riduzione ad albero, oppure 1 con una scansione parallela. È la profondità, non il numero di operazioni, a decidere il tempo su GPU.

### Passo 3: scaling empirico su sequenze lunghe

Stampiamo una tabella dei tempi che rende visibile il divario $O(N)$. Su un laptop Mac del 2026, le sequenze sotto i 1,000 elementi sono troppo veloci da misurare. Le sequenze da 100,000 mostrano una scansione lineare netta. Scala tutto a un transformer da 16,384 token confrontato con un equivalente LSTM a 12 layer e capirai perché nel 2016 il tempo reale di addestramento era un blocco.

## Usalo

Quando scegliere ancora una RNN nel 2026:

| Situazione | Scelta |
|-----------|------|
| Inferenza in streaming, un token alla volta, memoria costante | RNN o state-space model (Mamba, RWKV) |
| Sequenze molto lunghe (>1M di token) in cui la memoria dell'attenzione esplode | Linear attention, Mamba 2, Hyena |
| Dispositivo edge senza acceleratore per matmul | Una RNN depthwise-separable vince ancora in FLOPs/watt |
| Tutto il resto (addestramento, inferenza in batch, contesto fino a 128K) | Transformer |

Gli state-space model (SSM) come Mamba sono in sostanza RNN con una parametrizzazione strutturata che dà loro il meglio di entrambi i mondi: memoria di scansione $O(N)$, addestramento parallelo tramite selective scan. Recuperano il 90% della qualità dei transformer con un migliore scaling sul contesto lungo. Nel 2026 la maggior parte dei laboratori di frontiera addestra modelli ibridi SSM+transformer (es. Jamba, Samba): la ricorrenza non è morta, è un componente.

## Mettilo in produzione

Vedi `outputs/skill-architecture-picker.md`. La skill sceglie un'architettura per un nuovo problema di sequenze, dati i vincoli di lunghezza, throughput e budget di addestramento. Deve sempre rifiutarsi di raccomandare una RNN pura per addestramenti oltre 1B di token senza esplicitare il compromesso.

## Esercizi

1. **Facile.** Prendi `rnn_style` da `code/main.py` e sostituisci lo stato nascosto scalare con un vettore di stati nascosti di lunghezza 64. Misura di nuovo. Quanto cresce l'overhead seriale con la dimensione dello stato nascosto?
2. **Medio.** Implementa in puro Python una somma prefissa parallela (scansione di Hillis-Steele). Verifica che produca lo stesso output numerico di una scansione seriale su lunghezza 1024. Conta la profondità.
3. **Difficile.** Porta la riduzione in stile attenzione su PyTorch su GPU. Misura i tempi di entrambe variando la lunghezza della sequenza da 64 a 65,536. Disegna il grafico e spiega la forma della curva.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Recurrence (ricorrenza) | "Le RNN sono sequenziali" | Calcolo in cui il passo `t` dipende dal passo `t-1`, forzando un'esecuzione seriale lungo l'asse del tempo. |
| Serial depth (profondità seriale) | "Quanto è profondo il grafo" | La catena più lunga di operazioni dipendenti; limita il tempo reale anche con hardware infinito. |
| Attention (attenzione) | "Lascia che i token si guardino a vicenda" | Somma pesata $\sum_j a_{ij} v_j$ dove $a_{ij}$ deriva da un punteggio di similarità tra le posizioni $i$ e $j$. |
| Context window (finestra di contesto) | "Quanto vede il modello" | Numero di posizioni che un layer di attenzione può prendere in input; qui scala il costo quadratico di memoria. |
| Inductive bias (bias induttivo) | "Assunzioni incorporate nell'architettura" | Un'ipotesi a priori su come sono fatti i dati; le CNN assumono l'invarianza alla traslazione, le RNN la recenza. |
| State-space model | "Una RNN con l'algebra dietro" | Ricorrenza parametrizzata per l'addestramento parallelo tramite matrici di stato strutturate. |
| Quadratic bottleneck (collo di bottiglia quadratico) | "Perché il contesto costa tanto" | Memoria dell'attenzione = $O(N^2)$ nella lunghezza della sequenza; Flash Attention nasconde le costanti, non lo scaling. |

## Letture consigliate

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762) — l'articolo che ha ucciso la ricorrenza nell'NLP mainstream.
- [Bahdanau, Cho, Bengio (2014). Neural MT by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — dove è nata l'attenzione, innestata su una RNN.
- [Hochreiter, Schmidhuber (1997). Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) — l'articolo originale sulle LSTM, per la cronaca.
- [Gu, Dao (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) — la risposta ricorrente moderna ai transformer.
