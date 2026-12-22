# Instruction-Following come segnale di allineamento

> Ogni critica successiva a RLHF si rivolge contro questa pipeline. Prima di studiare come la pressione dell'ottimizzazione distorce un proxy, devi vedere il proxy. InstructGPT (Ouyang et al., 2022) ha definito l'architettura di riferimento: fine-tuning supervisionato su coppie istruzione-risposta, un reward model addestrato su ranking di preferenza a coppie e PPO contro il reward model con una penalità KL rispetto alla policy SFT. Un InstructGPT da 1.3B è stato preferito a un GPT-3 da 175B. Questo singolo risultato è il motivo per cui ancora nel 2026 ogni laboratorio di frontiera rilascia una pipeline di post-addestramento sul modello RLHF.

**Type:** Learn
**Languages:** Python (stdlib, toy three-stage pipeline), TypeScript
**Prerequisites:** Phase 10 · 06 (SFT), Phase 10 · 07 (RLHF), Phase 10 · 08 (DPO)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Nominare le tre fasi della pipeline InstructGPT e la loss usata in ciascuna.
- Spiegare perché un modello da 1.3B addestrato a seguire istruzioni ha battuto il GPT-3 da 175B grezzo nella valutazione delle preferenze umane.
- Indicare da cosa protegge la penalità KL nella fase 3 e perché rimuoverla porta a un collasso verso un comportamento mode-seeking.
- Descrivere l'alignment tax e la mitigazione PPO-ptx usata da Ouyang et al. per contrastarla.

## Il problema

I modelli linguistici pre-addestrati completano il testo. Non rispondono alle domande. Chiedi a GPT-3 "write a Python function that reverses a list" e spesso ottieni in risposta un altro prompt, perché la maggior parte della distribuzione di addestramento è testo del web che continua con altro testo del web. Il modello fa il suo lavoro: è il lavoro a essere sbagliato.

Il proxy che ogni laboratorio serio ha usato per risolvere il problema è la preferenza umana. Due completamenti vanno a un valutatore (rater); il valutatore sceglie il migliore; un reward model impara il valutatore. Poi un ciclo di RL sposta la policy verso gli output a cui il reward model dà un punteggio alto. Questa è l'intera tesi di InstructGPT in tre frasi. Il resto del paper è ingegneria.

## Il concetto

### Fase 1: fine-tuning supervisionato (SFT)

Raccogli coppie prompt-risposta in cui la risposta è ciò che scriverebbe un essere umano ben intenzionato. Ouyang et al. hanno usato 13k prompt provenienti dai labeler e dall'API di OpenAI. Esegui il fine-tuning del modello base su questi dati con la standard cross-entropy loss.

Che cosa ti dà l'SFT: il modello ora risponde alle domande invece di continuarle. Che cosa non ti dà: alcun segnale su quale risposta preferisca il valutatore quando più risposte sono plausibili.

### Fase 2: reward model (RM)

Per ogni prompt, campiona K completamenti dal modello SFT. Un labeler li ordina. Addestra un reward model che assegna un punteggio a qualsiasi coppia prompt-risposta in modo che, per le coppie in cui `y_w` è stata preferita a `y_l`:

```math
L_{\text{RM}} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)
```

Questa è la loss di preferenza a coppie di Bradley-Terry. L'RM di solito è inizializzato dal modello SFT, con la testa LM sostituita da una testa scalare.

I reward model sono piccoli: 6B bastavano per l'InstructGPT da 175B. Sono anche fragili: la sezione 5 del paper parla soprattutto di comportamenti di reward hacking comparsi già a piccola scala.

### Fase 3: PPO con una penalità KL

Definisci l'obiettivo:

```math
J(\pi) = \mathbb{E}_{x \sim D,\, y \sim \pi(\cdot \mid x)} \big[ r(x, y) \big] - \beta \, \mathrm{KL}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{SFT}}(\cdot \mid x)\big)
```

Massimizza con PPO. Il termine KL impedisce a `pi` di allontanarsi troppo dalla policy SFT. Senza di esso, l'ottimizzatore trova esempi avversari: stringhe che ottengono un punteggio alto sotto l'RM perché l'RM non le ha mai viste, non perché gli esseri umani le preferiscano davvero.

Il coefficiente KL `beta` è il singolo iperparametro più importante di RLHF. Troppo basso: reward hacking. Troppo alto: nessun miglioramento rispetto all'SFT.

### L'alignment tax

Dopo RLHF, il modello è preferito dagli esseri umani ma peggiora sui benchmark standard (SQuAD, HellaSwag, DROP). Ouyang et al. lo chiamano alignment tax e lo correggono con PPO-ptx: mescolano i gradienti del pre-addestramento nell'obiettivo RL, così il modello non dimentica come si svolgono i task a valle per i quali non è mai stato premiato.

```math
J_{\text{ptx}}(\pi) = J(\pi) + \gamma \, \mathbb{E}_{x \sim D_{\text{pretrain}}} \big[ \log \pi(x) \big]
```

PPO-ptx è diventato lo standard. Anthropic, DeepMind e Meta ne usano tutte qualche variante.

### Il risultato

Un InstructGPT da 1.3B (SFT + RM + PPO-ptx) è preferito dai labeler al GPT-3 base da 175B circa il 70% delle volte. Il divario si allarga sui prompt del test nascosto provenienti dal traffico di produzione. Due cose da ricavare da questo numero:

1. L'allineamento è un asse diverso dalla capacità. Il modello da 175B aveva più capacità; quello da 1.3B aveva più allineamento; i labeler hanno preferito quello allineato.
2. Il limite minimo di capacità è fissato dal modello base. Non puoi portare con RLHF un modello base a conoscere fatti che non ha mai visto.

### Perché questo è il punto di riferimento per la Phase 18

Ogni critica nelle lezioni successive (reward hacking (Lezione 2), DPO (Lezione 3), sycophancy (Lezione 4), CAI (Lezione 5), sleeper agent (Lezione 7), alignment faking (Lezione 9)) si rivolge contro una parte di questa pipeline. Il reward hacking attacca la fase 2. DPO fonde le fasi 2 e 3. CAI sostituisce il labeler umano. La sycophancy mostra che il labeler è un segnale distorto. L'alignment faking mostra che la policy può aggirare del tutto la fase 3. Non puoi seguire nessuna di queste critiche senza avere prima in testa la pipeline.

```figure
al-instruct-pipeline
```

## Usalo

`code/main.py` simula le tre fasi su dati di preferenza giocattolo. La "policy" base è una moneta truccata sulle azioni {A, B, C}. La fase 1 (SFT) imita le azioni dei labeler su 200 prompt. La fase 2 adatta un reward model di Bradley-Terry a partire da 500 ranking a coppie. La fase 3 esegue un aggiornamento PPO semplificato con una penalità KL rispetto alla policy SFT. Puoi osservare la ricompensa salire, la divergenza KL crescere e la policy andare alla deriva, e puoi disattivare il termine KL per vedere comparire il reward hacking entro 50 passi di aggiornamento.

Che cosa osservare:

- La traiettoria della ricompensa con `beta = 0.1` rispetto a `beta = 0.0`.
- $\mathrm{KL}(\pi \Vert \pi_{\text{SFT}})$ lungo i passi di addestramento.
- La distribuzione finale delle azioni confrontata con la preferenza dei labeler.

## Mettilo in produzione

Questa lezione produce `outputs/skill-instructgpt-explainer.md`. Data la descrizione di una pipeline RLHF o l'abstract di un paper, identifica quale delle tre fasi viene modificata, quale loss viene usata in ciascuna fase e se è presente una penalità KL o un regolarizzatore equivalente.

## Esercizi

1. Esegui `code/main.py`. Imposta `beta = 0.0` e riporta la distribuzione delle azioni dopo 200 passi PPO. Spiega in un paragrafo il comportamento mode-seeking.

2. Modifica il reward model in modo che abbia un bias di +0.5 per l'azione B (un bug di ricompensa simulato). Esegui PPO con `beta = 0.1`. La penalità KL impedisce alla policy di sfruttare il bias? A quale `beta` lo sfruttamento diventa visibile?

3. Leggi la Figura 1 di Ouyang et al. (arXiv:2203.02155). Riproduci la curva di preferenza dei labeler eseguendo PPO per 1, 5, 20, 100 passi e misurando la preferenza rispetto al modello SFT.

4. La Sezione 4.3 del paper riporta che un InstructGPT da 1.3B batte il GPT-3 da 175B circa il 70% delle volte. Perché il rapporto dovrebbe essere più alto sui prompt di produzione nascosti che sui prompt dei labeler stessi?

5. Sostituisci la loss PPO con DPO (Phase 10 · 08) sugli stessi dati di preferenza. Confronta la deriva finale della policy (KL rispetto all'SFT) e la ricompensa finale. Quale metodo deriva di più a parità di ricompensa?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| SFT | "instruction tuning" | Fase 1: fine-tuning con cross-entropy su coppie prompt-risposta |
| Reward model | "the RM" | Regressore scalare su (prompt, risposta) addestrato con Bradley-Terry su etichette a coppie |
| Bradley-Terry | "pairwise preference loss" | $-\log \sigma(r_w - r_l)$; riduce il ranking a coppie a una classificazione binaria |
| KL penalty | "the regularizer" | `beta * KL(pi \|\| pi_SFT)` — mantiene la policy RL vicina all'ancora SFT |
| PPO-ptx | "PPO with pretraining mix" | Aggiunge una frazione della log-verosimiglianza del pre-addestramento all'obiettivo PPO per compensare l'alignment tax |
| Alignment tax | "the RLHF regression" | Calo, dopo RLHF, sui benchmark standard che RLHF non prendeva di mira |
| Labeler preference | "the ground truth" | Campione di ranking umani; l'RM è un proxy statistico di questo, non dei "valori umani" |

## Letture consigliate

- [Ouyang et al. — Training language models to follow instructions with human feedback (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155) — il paper di InstructGPT, fondamento di ogni pipeline RLHF successiva
- [Stiennon et al. — Learning to summarize from human feedback (arXiv:2009.01325)](https://arxiv.org/abs/2009.01325) — il predecessore di RLHF per il riassunto
- [Christiano et al. — Deep reinforcement learning from human preferences (arXiv:1706.03741)](https://arxiv.org/abs/1706.03741) — la formulazione originale di RL basato sulle preferenze
- [Bai et al. — Training a Helpful and Harmless Assistant with RLHF (arXiv:2204.05862)](https://arxiv.org/abs/2204.05862) — l'estensione HH di Anthropic della pipeline InstructGPT
