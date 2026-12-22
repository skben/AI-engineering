# Scaling Laws

> Il paper di Kaplan del 2020 diceva: modello più grande, loss più bassa. Il paper di Hoffmann del 2022 diceva: stavi addestrando troppo poco. Il calcolo va in due contenitori, parametri e token, e la ripartizione non è ovvia.

**Type:** Learn
**Languages:** Python, Rust
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 7 · 07 (GPT)
**Time:** ~45 minutes

## Il problema

Quando hai C FLOP di calcolo per l'addestramento e vuoi il modello migliore, hai due manopole:

1. **Quanti parametri (N)?** Modello più grande, capacità maggiore.
2. **Quanti token di addestramento (D)?** Più dati, uso migliore della capacità.

I FLOP scalano approssimativamente come `6 × N × D`. Puoi alzare N e abbassare D, oppure alzare D e abbassare N. Quale scelta è migliore?

Prima del 2022, la risposta era "spingi forte su N". GPT-3 (2020) aveva 175B parametri addestrati su ~300B token. Un rapporto di circa 1.7 token per parametro. Le scaling law di Kaplan lo confermavano.

Hoffmann et al. (2022), addestrando una piccola famiglia di modelli chiamata Chinchilla, trovarono qualcosa di diverso: il rapporto ottimale è più vicino a **20 token per parametro**. GPT-3 era sottoaddestrato di 10 volte. Chinchilla (70B parametri, 1.4T token) batteva GPT-3 (175B, 300B token) su ogni benchmark, con un costo di inferenza 2.5 volte inferiore.

Il 2026 è il mondo di Chinchilla, con una svolta importante. Llama 3 8B è stato addestrato su 15 trilioni di token, un rapporto di 1.875 token per parametro. Novantaquattro volte oltre l'ottimo di Chinchilla. Per i modelli che verranno usati su larga scala il costo di inferenza conta più di quello di addestramento, quindi l'over-training (oltre Chinchilla) per ottenere un ingombro di deploy più piccolo è il default del 2026.

## Il concetto

![Curve di Chinchilla: loss rispetto al calcolo a vari rapporti N/D](../assets/scaling-laws.svg)

### La legge di Hoffmann

Dal paper di Chinchilla, la loss segue:

```math
L(N, D) = \frac{A}{N^\alpha} + \frac{B}{D^\beta} + E
```

- $N$ = parametri (esclusi gli embedding).
- $D$ = token di addestramento.
- $\alpha \approx 0.34$, $\beta \approx 0.28$ (grosso modo simmetrici).
- $E \approx 1.69$, il tetto della loss irriducibile.
- $A \approx 406$, $B \approx 411$.

I due termini si compensano a vicenda man mano che scali. Calcola la derivata rispetto a $N$ a calcolo fisso ($C = 6ND$) e risolvi. Con i valori di $\alpha$ e $\beta$ sopra, gli esponenti risultano circa 0.45 per $N$ e 0.55 per $D$, quindi il rapporto ottimale esatto cambia lentamente con il budget; `code/main.py` lo trova con una ricerca a griglia. I primi due approcci di fitting del paper, che misurano direttamente l'ottimo, portano entrambi gli esponenti a circa 0.5. Ne risulta la regola empirica di un rapporto fisso. Imponi $D = 20N$ in $C = 6ND$ e la regola pratica diventa:

```math
\begin{aligned}
N_{\text{opt}} &\approx 0.22 \times (C/6)^{0.5} \\
D_{\text{opt}} &\approx 4.5 \times (C/6)^{0.5} \\
D_{\text{opt}} / N_{\text{opt}} &\approx 20
\end{aligned}
```

Ottimo per il calcolo: 20 token per parametro.

### Perché fare over-training comunque

L'ottimo di Chinchilla minimizza la loss di addestramento per FLOP di addestramento. Ma il costo di addestramento lo paghi una volta; quello di inferenza per sempre.

Per un chatbot che serve mille miliardi di token al mese, l'inferenza domina il costo totale. L'approccio di Llama: addestrare più piccolo, più a lungo. Un 8B su 15T token è profondamente ottimizzato per l'inferenza:

- Sta su GPU consumer.
- La latenza è una frazione di quella di un 70B ottimo secondo Chinchilla.
- La qualità è abbastanza vicina per la maggior parte dei compiti.

Il paper di DeepMind del 2024 ("Over-training is the new optimal") lo ha formalizzato. Per i carichi dominati dall'inferenza, il rapporto giusto è più vicino a 100–500 token per parametro, a seconda del volume di servizio.

### Emergenza contro regolarità

Tesi: certe abilità (aritmetica, ragionamento a più passi, capacità di seguire la chain-of-thought) "emergono" improvvisamente a una certa scala.

Schaeffer et al. (2023) hanno sostenuto che è un artefatto di misura: le metriche "emergenti" usano punteggi discontinui (exact match, accuratezza a soglia) che nascondono il miglioramento regolare dei logit sottostanti. Le metriche continue (cross-entropy) mostrano curve regolari.

Nel 2026 il consenso è: le previsioni basate sulla loss continua sono affidabili. I salti nei benchmark sono spesso artefatti dello scorer. Pianifica i budget sulle metriche continue.

### Il quadro del 2026

Le scaling law funzionano ancora, ma:

| Fattore | Come è cambiato |
|---------|-----------------|
| Qualità dei dati | Curare token "buoni" (stile Phi) sposta le curve di oltre 2× di calcolo effettivo |
| MoE | I parametri totali si disaccoppiano dai FLOP attivi; scaling law per FLOP attivo |
| Post-training | Alcune capacità (seguire istruzioni, codice) cambiano con SFT+RLHF più che con il pretraining |
| Multimodalità | I token di immagine e di testo scalano insieme; curve separate per modalità |
| Dati sintetici | I modelli generano dati di addestramento; il calcolo effettivo può comporsi a catena |

L'ottimizzatore Muon (Kimi Moonlight, 2024) ha mostrato un guadagno di calcolo effettivo di circa 2× rispetto ad AdamW a parità di dati. Alcuni addestramenti del 2026 usano Muon di default. Cambia la costante assoluta nella scaling law, non la sua forma.

```figure
scaling-laws
```

## Costruiscilo

Vedi `code/main.py`. Implementiamo l'equazione di loss di Chinchilla e risolviamo per $(N, D)$ ottimi per il calcolo a diversi budget di calcolo.

### Passo 1: la loss di Chinchilla

```python
def chinchilla_loss(N, D, A=406.4, B=410.7, alpha=0.34, beta=0.28, E=1.69):
    return A / N ** alpha + B / D ** beta + E
```

Disegna $L$ come contorno su $(N, D)$ a $C = 6ND$ fisso. Trova il minimo.

### Passo 2: la frontiera ottima per il calcolo

Per budget di calcolo da `1e17` a `1e25` FLOP, trova $(N, D)$ che minimizzano la loss con il vincolo $6ND = C$. Verifica che il rapporto $D/N \approx 20$.

### Passo 3: il costo dell'over-training

Calcola la loss extra che paghi per addestrare un modello 10 volte più piccolo (1/10 dell'N ottimo, 10× il D ottimo). Riporta in cambio il risparmio di FLOP di inferenza (proporzionale a N).

### Passo 4: confronto con modelli reali

Inserisci le coppie `(N, D)` note per GPT-3, Chinchilla, Llama 3 8B, DeepSeek-V3 (parametri attivi) e confronta la loss prevista con quella riportata.

## Usalo

È improbabile che addestrerai tu stesso un modello di frontiera. Ma le scaling law ti dicono:

1. **Se il tuo fine-tune ha abbastanza dati.** Se i dati specifici del tuo compito sono sotto i 20 token per parametro del modello base, aspettati una saturazione a un certo pavimento di loss.
2. **Se scegliere un modello base più grande.** Se spendi tutto il budget in inferenza, preferisci un modello più piccolo e addestrato più a lungo.
3. **Dove i rendimenti diminuiscono.** Oltre 1000× l'ottimo di Chinchilla, le variazioni della log-loss diventano rumore.

**La traiettoria della ricerca nel 2026:**

- **Regime limitato dai dati.** Il web ha un numero finito di token di alta qualità (~5–10 trilioni in inglese dopo il filtraggio). Il pretraining di frontiera si avvicina a questo tetto. Dati sintetici, multilingua, multimodali e fine-tuning scalato con RLHF sono le prossime leve.
- **Trucchi moltiplicatori del calcolo.** Ottimizzatore Muon, MoE, migliore cura dei dati: ognuno sposta le costanti assolute, non l'asintoto.
- **Scaling law per l'RL.** Questione aperta. I primi indizi suggeriscono una legge di potenza nei campioni di RL, ma con esponenti molto diversi da quelli del pretraining.

## Mettilo in produzione

Vedi `outputs/skill-training-budget-estimator.md`. La skill sceglie `(N, D, hours, GPU)` per un nuovo addestramento, dati il budget di calcolo, i vincoli di deploy e la loss obiettivo.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Stampa $(N, D)$ ottimi secondo Chinchilla per budget di calcolo `1e20`, `1e22`, `1e24`. Confronta con la tabella dei modelli reali.
2. **Medio.** Implementa la loss di Hoffmann come funzione del calcolo. Disegna la loss rispetto a `log10(C)` per la frontiera ottima per il calcolo. Individua quando la legge prevede che serviranno oltre $10^{28}$ FLOP per la prossima riduzione di 0.1 della cross-entropy.
3. **Difficile.** Fai il fitting di una tua scaling law su 5 modelli minuscoli (da 100K a 10M di parametri) addestrati sullo stesso dataset. Stima $\alpha$ ed $E$. Quanto bene i tuoi esponenti corrispondono a quelli pubblicati?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---------|--------------------|------------------------|
| Parameters (N) | "Dimensione del modello" | Numero di pesi esclusi gli embedding; determina la capacità. |
| Tokens (D) | "Dati di addestramento" | Numero di token di addestramento visti; determina quanto bene vengono usati i parametri. |
| Compute (C) | "FLOP spesi" | Circa `6 × N × D` per un transformer standard. |
| Chinchilla-optimal | "D/N ≈ 20" | Rapporto che minimizza la loss per FLOP di pretraining. |
| Over-training | "Oltre Chinchilla" | Spendere FLOP di addestramento in più per risparmiare FLOP di inferenza; D/N >> 20. |
| Irreducible loss | "Il pavimento" | Il termine $E$ nella scaling law; l'entropia dei dati stessi. |
| Emergent capability | "Salti improvvisi con la scala" | Spesso un artefatto dello scorer; la loss continua è regolare. |
| Effective compute | "Moltiplicatore di efficienza dell'addestramento" | Dati / ottimizzatore / architettura migliori moltiplicano la strada che fa un FLOP. |

## Letture consigliate

- [Kaplan et al. (2020). Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — il primo paper sulle scaling law; sottoaddestrato.
- [Hoffmann et al. (2022). Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Chinchilla.
- [Schaeffer et al. (2023). Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) — l'emergenza come artefatto di misura.
- [Sardana, Frankle (2024). Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) — perché l'over-training di Llama è giusto per il suo carico.
- [Jordan et al. (2024). Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) — moltiplicatore di calcolo 2×.
