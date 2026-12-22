# La famiglia della Direct Preference Optimization

> Rafailov et al. (2023) hanno mostrato che l'ottimo di RLHF ha una forma chiusa in termini dei dati di preferenza, quindi puoi saltare il reward model esplicito e ottimizzare direttamente la policy. Questa intuizione ha generato una famiglia (IPO, KTO, SimPO, ORPO, BPO), ciascuno dei quali corregge un modo di fallimento di DPO. Nel 2026 i direct alignment algorithm sono alla base di più run di post-addestramento di frontiera rispetto a PPO. Ma la curva di over-ottimizzazione della Lezione 2 vale ancora: i DAA non sfuggono a Goodhart, ne spostano soltanto il punto di impatto.

**Type:** Learn
**Languages:** Python (stdlib, six-variant preference-loss comparator), TypeScript
**Prerequisites:** Phase 18 · 01 (InstructGPT), Phase 18 · 02 (Reward hacking), Phase 10 · 08 (DPO basics)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Derivare la forma chiusa di DPO dall'ottimo di RLHF con KL.
- Indicare quale modo di fallimento di DPO corregge ciascuno tra IPO, KTO, SimPO, ORPO, BPO.
- Distinguere il "divario di ricompensa implicita" dalla "forza della preferenza" e spiegare perché conta la mappatura identità di IPO.
- Spiegare perché Rafailov et al. (NeurIPS 2024) dimostrano che i DAA over-ottimizzano pur non avendo un RM esplicito.

## Il problema

L'obiettivo di RLHF (Lezione 1):

```math
\max_{\pi} \; \mathbb{E}_{x, y \sim \pi} \big[ r(x, y) \big] - \beta \, \mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})
```

ha un ottimo noto:

```math
\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)
```

Quindi la ricompensa è definita implicitamente dal rapporto tra la policy ottimale e quella di riferimento:

```math
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
```

Sostituiscila nella verosimiglianza di preferenza di Bradley-Terry e la funzione di partizione `Z(x)` si cancella, perché dipende solo da `x`. Ciò che resta è una loss nei soli parametri della policy: nessun reward model necessario. Questa è DPO.

La complicazione: la derivazione presuppone che l'ottimo sia raggiungibile, che i dati di preferenza siano in-distribution e che la policy di riferimento sia il vero ancoraggio della moda. Nessuna di queste ipotesi vale esattamente. Ogni membro della famiglia corregge un'ipotesi violata diversa.

## Il concetto

### DPO (Rafailov et al., 2023)

```math
L_{\text{DPO}} = -\log \sigma\!\left(
  \beta \log \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}
  - \beta \log \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\right)
```

Che cosa può andare storto:

- Il divario di ricompensa implicita `beta * (log(pi/pi_ref)_w - log(pi/pi_ref)_l)` è illimitato. Una preferenza minuscola può produrre un divario arbitrariamente grande.
- La loss spinge le log-prob di chosen e rejected in direzioni opposte. Può abbassare la log-prob assoluta di chosen finché quella di rejected scende più in fretta. Questo è il fenomeno Degraded Chosen Response.
- Le preferenze out-of-distribution (coppie in cui entrambe le risposte sono rare sotto la policy di riferimento) producono ricompense implicite arbitrarie.

### IPO (Azar et al., 2024)

Identity Preference Optimization sostituisce la log-sigmoide con una mappatura identità sulla probabilità di preferenza. La loss diventa un errore quadratico su un target limitato:

```math
L_{\text{IPO}} = \left( \log \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} - \frac{1}{2\beta} \right)^2
```

Il margine è limitato da `1/(2 beta)`. Forza della preferenza e divario di ricompensa implicita sono proporzionali. Nessuna esplosione.

### KTO (Ethayarajh et al., 2024)

Kahneman-Tversky Optimization abbandona del tutto la struttura a coppie. Dato un singolo output etichettato e un segnale binario "desiderabile" o "indesiderabile", lo mappa su un'utilità della prospect theory:

```math
v(x, y) = \sigma\!\left(\beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - z_{\text{ref}}\right)
```

con pesi diversi per guadagni e perdite (avversione alla perdita). Vantaggio: puoi usare dati non accoppiati, che sono molto più abbondanti.

### SimPO (Meng et al., 2024)

Simple Preference Optimization allinea il segnale di addestramento con la generazione. Rimuove del tutto la policy di riferimento e normalizza la log-verosimiglianza per la lunghezza:

```math
L_{\text{SimPO}} = -\log \sigma\!\left(
  \frac{\beta}{|y_w|} \log \pi(y_w \mid x)
  - \frac{\beta}{|y_l|} \log \pi(y_l \mid x)
  - \gamma
\right)
```

con un margine `gamma` per stabilizzare. La normalizzazione per la lunghezza elimina l'incentivo a sfruttare il bias di lunghezza di DPO (un `y_w` più lungo dà per costruzione un divario di log-prob maggiore).

### ORPO (Hong et al., 2024)

Odds-Ratio Preference Optimization aggiunge un termine di preferenza alla standard negative log-likelihood dell'SFT:

```math
\begin{aligned}
L_{\text{ORPO}} &= L_{\text{NLL}}(y_w) + \lambda L_{\text{OR}} \\
L_{\text{OR}} &= -\log \sigma\!\left(\log \frac{\text{odds}(y_w)}{\text{odds}(y_l)}\right)
\end{aligned}
```

Nessuna policy di riferimento: il termine SFT è il regolarizzatore. Si addestra in un'unica fase dal modello base al modello allineato. Nessun checkpoint SFT separato.

### BPO (sottomissione ICLR 2026, OpenReview id=b97EwMUWu7)

Identifica il problema delle Degraded Chosen Response: DPO preserva il ranking `y_w > y_l` ma la log-prob assoluta di `y_w` può calare. BPO aggiunge una correzione di una sola riga che penalizza i movimenti verso il basso sulla risposta chosen. Riporta un +10.1% di accuratezza su Llama-3.1-8B-Instruct nel ragionamento matematico rispetto a DPO.

### Il risultato universale: i DAA over-ottimizzano comunque

Rafailov et al. "Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms" (NeurIPS 2024) hanno addestrato policy con DPO, IPO, SLiC su più dataset al variare dei budget KL. Le curve ricompensa-gold contro KL hanno la stessa forma "picco e collasso" di Gao et al. La ricompensa implicita interroga campioni out-of-distribution durante l'addestramento; la regolarizzazione KL non stabilizza questo aspetto.

I DAA non sfuggono a Goodhart. Spostano la superficie in cui colpisce da "reward model over-ottimizzato" a "rapporto con la policy di riferimento over-ottimizzato". La correzione universale (dati migliori, ensemble, early stopping) vale per entrambi.

### Scegliere tra i metodi (2026)

- Se hai molti dati di preferenza accoppiati: DPO con beta conservativo, SimPO se il bias di lunghezza è evidente.
- Se hai feedback binario non accoppiato: KTO.
- Se vuoi una pipeline a fase unica da un modello base: ORPO.
- Se vedi log-prob di chosen degradate nei log di DPO: BPO.
- Se le forze di preferenza variano molto e DPO satura: IPO.

Ogni laboratorio esegue tutti e cinque su una batteria di test e sceglie il vincitore per ogni task. Non c'è motivo per cui l'ottimo sia lo stesso per il ragionamento matematico e per la sicurezza.

```figure
dpo-margin
```

## Usalo

`code/main.py` confronta sei loss (DPO, IPO, KTO, SimPO, ORPO, BPO) su un dataset di preferenze giocattolo in cui la vera forza della preferenza varia da coppia a coppia. Ogni loss viene ottimizzata sullo stesso campione di 500 coppie con una piccola policy softmax. Traccia il win rate finale, la deriva della log-prob di chosen e la dispersione della ricompensa implicita per ogni metodo.

## Mettilo in produzione

Questa lezione produce `outputs/skill-preference-loss-selector.md`. Date le statistiche del dataset (accoppiato o non accoppiato, forza di preferenza variabile o uniforme, distribuzione delle lunghezze) e un obiettivo (fase unica oppure SFT seguito da preferenza), raccomanda una loss di preferenza e riporta il modo di fallimento da cui protegge.

## Esercizi

1. Esegui `code/main.py`. Riporta il calo finale della log-prob di chosen per DPO e BPO. BPO dovrebbe mantenere una probabilità assoluta di chosen più alta: verificalo.

2. Modifica i dati di preferenza in modo che tutte le coppie abbiano la stessa forza. Quale dei sei metodi è più robusto? Quale peggiora? Spiega il vantaggio di IPO in questo caso.

3. Rendi le risposte rejected in media 2 volte più lunghe delle chosen. Senza cambiare altro, mostra numericamente lo sfruttamento della lunghezza da parte di DPO e la correzione di SimPO.

4. Rafailov et al. (NeurIPS 2024) sostengono che i DAA over-ottimizzano. Riproduci una versione a punto singolo: traccia la divergenza KL chosen-meno-rejected e osserva l'over-ottimizzazione in DPO con beta grande.

5. Leggi l'abstract del paper BPO (OpenReview b97EwMUWu7). Scrivi la correzione di una riga che BPO aggiunge a DPO. Confrontala con l'implementazione in `code/main.py`.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| DPO | "RLHF without a reward model" | Loss derivata dall'ottimo in forma chiusa di RLHF; solo parametri della policy |
| Implicit reward | "the log-ratio" | `beta * log(pi(y\|x) / pi_ref(y\|x))` — la ricompensa implicita in DPO |
| IPO | "bounded DPO" | Sostituisce la log-sigmoide con l'identità; divario di ricompensa implicita limitato da `1/(2 beta)` |
| KTO | "unpaired DPO" | Utilità della prospect theory su singole etichette con avversione alla perdita |
| SimPO | "reference-free DPO" | Log-verosimiglianza normalizzata per la lunghezza + margine; nessuna policy di riferimento |
| ORPO | "one-stage DPO" | NLL + termine di preferenza odds-ratio; si addestra dal modello base in un solo passaggio |
| BPO | "chosen-preserving DPO" | DPO più una penalità per la diminuzione della log-prob assoluta della risposta chosen |
| Degraded Chosen | "chosen goes down" | DPO riduce la log-prob di chosen finché quella di rejected scende più in fretta |
| DAA | "direct alignment algorithm" | Qualsiasi metodo con loss di preferenza che salta un RM esplicito |

## Letture consigliate

- [Rafailov et al. — Direct Preference Optimization (NeurIPS 2023, arXiv:2305.18290)](https://arxiv.org/abs/2305.18290)
- [Azar et al. — A General Theoretical Paradigm to Understand Learning from Human Preferences (AISTATS 2024, arXiv:2310.12036)](https://arxiv.org/abs/2310.12036) — IPO
- [Ethayarajh et al. — KTO: Model Alignment as Prospect Theoretic Optimization (arXiv:2402.01306)](https://arxiv.org/abs/2402.01306)
- [Meng, Xia, Chen — SimPO (NeurIPS 2024, arXiv:2405.14734)](https://arxiv.org/abs/2405.14734)
- [Hong, Lee, Thorne — ORPO (EMNLP 2024, arXiv:2403.07691)](https://arxiv.org/abs/2403.07691)
- [BPO — Behavior Preservation Optimization (ICLR 2026 OpenReview b97EwMUWu7)](https://openreview.net/forum?id=b97EwMUWu7)
- [Rafailov et al. — Scaling Laws for RM Overoptimization in DAAs (NeurIPS 2024, arXiv:2406.02900)](https://arxiv.org/abs/2406.02900)
