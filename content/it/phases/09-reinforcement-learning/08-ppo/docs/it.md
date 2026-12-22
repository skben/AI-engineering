# Proximal Policy Optimization (PPO)

> A2C butta via ogni rollout dopo un solo aggiornamento. PPO avvolge il policy gradient in un rapporto di importanza con clipping, così puoi fare più di 10 epoch sugli stessi dati senza che la policy esploda. Schulman et al. (2017). Ancora oggi, nel 2026, l'algoritmo policy-gradient di default.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 9 · 06 (REINFORCE), Phase 9 · 07 (Actor-Critic)
**Time:** ~75 minutes

## Il problema

A2C (Lezione 07) è on-policy: il gradiente $\mathbb E_{\pi_\theta}[A \cdot \nabla \log \pi_\theta]$ richiede dati campionati dalla $\pi_\theta$ *corrente*. Fai un aggiornamento e $\pi_\theta$ cambia; i dati che hai usato ora sono off-policy. Se li riusi, il gradiente è distorto.

I rollout sono costosi. Su Atari, un rollout su 8 ambienti × 128 passi = 1024 transizioni e una dozzina di secondi di tempo d'ambiente. Buttarli via dopo un solo passo di gradiente è uno spreco.

Trust Region Policy Optimization (TRPO, Schulman 2015) è stato il primo rimedio: vincola ogni aggiornamento in modo che la divergenza KL fra vecchia e nuova policy resti sotto $\delta$. Teoricamente pulito, ma richiede una risoluzione con gradiente coniugato a ogni aggiornamento. Nel 2026 nessuno usa TRPO.

PPO (Schulman et al. 2017) sostituisce il vincolo rigido di trust region con un semplice obiettivo con clipping. Una riga di codice in più. Dieci epoch per rollout. Niente gradienti coniugati. Garanzie teoriche abbastanza buone. Nove anni dopo è ancora l'algoritmo policy-gradient di default per tutto, da MuJoCo a RLHF.

## Il concetto

![Obiettivo surrogato di PPO con clipping: clipping del rapporto a 1 ± ε](../assets/ppo.svg)

**Il rapporto di importanza.**

```math
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
```

È il rapporto di verosimiglianza fra la nuova policy e quella che ha raccolto i dati. $r_t = 1$ significa nessun cambiamento. $r_t = 2$ significa che la nuova policy ha probabilità doppia di scegliere $a_t$ rispetto alla vecchia.

**Il surrogato con clipping.**

```math
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) A_t, \mathop{\mathrm{clip}}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]
```

Due termini:

- Se l'advantage $A_t > 0$ e il rapporto tenta di crescere oltre $1 + \epsilon$, il clip appiattisce il gradiente: non spingere un'azione buona oltre $+\epsilon$ sopra la vecchia probabilità.
- Se l'advantage $A_t < 0$ e il rapporto tenta di scendere sotto $1 - \epsilon$ (cioè renderemmo un'azione cattiva molto meno probabile di quanto facesse la vecchia policy), il clip appiattisce il gradiente: non spingere un'azione cattiva oltre $-\epsilon$ sotto la vecchia probabilità.

Il `min` gestisce l'altra direzione: se il rapporto si è spostato nella direzione *vantaggiosa*, il gradiente resta (nessun clipping sul lato che ti danneggerebbe).

Valore tipico $\epsilon = 0.2$. Se tracci l'obiettivo in funzione di $r_t$, ottieni una funzione lineare a tratti con un tetto piatto sul «lato buono» e un pavimento piatto sul «lato cattivo».

**La loss completa di PPO.**

```math
L(\theta, \phi) = L^{\text{CLIP}}(\theta) - c_v \cdot (V_\phi(s_t) - V_t^{\text{target}})^2 + c_e \cdot H(\pi_\theta(\cdot \mid s_t))
```

Stessa struttura actor-critic di A2C. Tre coefficienti, di solito $c_v = 0.5$, $c_e = 0.01$, $\epsilon = 0.2$.

**Il ciclo di addestramento.**

1. Raccogli $N \times T$ transizioni su $N$ ambienti paralleli, per $T$ passi ciascuno.
2. Calcola gli advantage (GAE) e congelali come costanti.
3. Congela $\pi_{\theta_{\text{old}}}$ come istantanea della $\pi_\theta$ corrente.
4. Per $K$ epoch, per ogni minibatch di `(s, a, A, V_target, log π_old(a|s))`:
   - Calcola $r_t(\theta) = \exp(\log \pi_\theta(a \mid s) - \log \pi_{\text{old}}(a \mid s))$.
   - Applica $L^{\text{CLIP}}$ + loss del valore + entropia.
   - Passo di gradiente.
5. Scarta il rollout. Torna al passo 1.

$K = 10$ e minibatch da 64 è un set di iperparametri standard. PPO è robusto: i numeri esatti contano raramente entro ±50%.

**Variante con penalità KL.** Il paper originale proponeva un'alternativa con penalità KL adattiva: $L = L^{\text{PG}} - \beta \cdot \mathrm{KL}(\pi_\theta \Vert \pi_{\text{old}})$ con $\beta$ regolato in base alla KL osservata. La versione con clipping è diventata dominante; la variante KL sopravvive in RLHF (dove la KL verso la policy di riferimento è comunque un vincolo separato che vuoi sempre).

```figure
ppo-clip
```

## Costruiscilo

### Passo 1: registra `log π_old(a | s)` durante il rollout

```python
for step in range(T):
    probs = softmax(logits(theta, state_features(s)))
    a = sample(probs, rng)
    s_next, r, done = env.step(s, a)
    buffer.append({
        "s": s, "a": a, "r": r, "done": done,
        "v_old": value(w, state_features(s)),
        "log_pi_old": log(probs[a] + 1e-12),
    })
    s = s_next
```

L'istantanea viene presa una volta sola, durante il rollout. Non cambia durante le epoch di aggiornamento.

### Passo 2: calcola gli advantage GAE (Lezione 07)

Come in A2C. Normalizza sul batch.

### Passo 3: aggiornamento con surrogato clippato

```python
for _ in range(K_EPOCHS):
    for mb in minibatches(buffer, size=64):
        for rec in mb:
            x = state_features(rec["s"])
            probs = softmax(logits(theta, x))
            logp = log(probs[rec["a"]] + 1e-12)
            ratio = exp(logp - rec["log_pi_old"])
            adv = rec["advantage"]
            surrogate = min(
                ratio * adv,
                clamp(ratio, 1 - EPS, 1 + EPS) * adv,
            )
            # backprop -surrogate, add value loss, subtract entropy
            grad_logpi = onehot(rec["a"]) - probs
            if (adv > 0 and ratio >= 1 + EPS) or (adv < 0 and ratio <= 1 - EPS):
                pg_grad = 0.0  # clipped
            else:
                pg_grad = ratio * adv
            for i in range(N_ACTIONS):
                for j in range(N_FEAT):
                    theta[i][j] += LR * pg_grad * grad_logpi[i] * x[j]
```

Lo schema «clippato → gradiente zero» è il cuore di PPO. Se la nuova policy si è già allontanata troppo nella direzione vantaggiosa, l'aggiornamento si ferma.

### Passo 4: valore ed entropia

Aggiungi la MSE standard al target del critic e un bonus di entropia sull'actor, come in A2C.

### Passo 5: diagnostica

Tre cose da controllare a ogni aggiornamento:

- **KL media** $\mathbb{E}[\log \pi_{\text{old}} - \log \pi_\theta]$. Dovrebbe restare in `[0, 0.02]`. Se supera `0.1`, riduci `K_EPOCHS` o `LR`.
- **Clip fraction** — la frazione di campioni il cui rapporto sta fuori da $[1-\epsilon, 1+\epsilon]$. Dovrebbe essere `~0.1-0.3`. Se è `~0`, il clip non scatta mai → alza `LR` o `K_EPOCHS`. Se è `~0.5+`, stai facendo overfitting sul rollout → abbassali.
- **Varianza spiegata** $1 - \text{Var}(V_{\text{target}} - V_{\text{pred}}) / \text{Var}(V_{\text{target}})$. Metrica di qualità del critic. Dovrebbe salire verso 1 man mano che il critic apprende.

## Insidie

- **Coefficiente di clip mal regolato.** $\epsilon = 0.2$ è lo standard de facto. Scendere a `0.1` rende gli aggiornamenti troppo timidi; `0.3+` invita all'instabilità.
- **Troppe epoch.** $K > 20$ destabilizza di routine perché la policy si allontana molto da $\pi_{\text{old}}$. Limita le epoch, soprattutto con reti grandi.
- **Nessuna normalizzazione della ricompensa.** Scale di ricompensa grandi erodono l'intervallo di clip. Normalizza le ricompense (deviazione standard mobile) prima di calcolare gli advantage.
- **Dimenticare la normalizzazione degli advantage.** La normalizzazione per batch a media zero e deviazione standard unitaria è standard. Saltarla rovina PPO sulla maggior parte dei benchmark.
- **Learning rate non decrescente.** PPO trae vantaggio da un decadimento lineare del learning rate fino a zero. Un LR costante spesso è peggio.
- **Errori nel calcolo del rapporto di importanza.** Usa sempre `exp(log_new - log_old)` per stabilità numerica, non `new / old`.
- **Segno del gradiente sbagliato.** Massimizzare il surrogato = *minimizzare* $-L^{\text{CLIP}}$. Un segno invertito è il bug più comune di PPO.

## Usalo

PPO è l'algoritmo di RL di default del 2026 in un numero sorprendente di domini:

| Caso d'uso | Variante di PPO |
|----------|-------------|
| Controllo MuJoCo / robotica | PPO con policy gaussiana, GAE(0.95) |
| Atari / giochi discreti | PPO con policy categorica, rollout mobili da 128 passi |
| RLHF per LLM | PPO con penalità KL verso il modello di riferimento, ricompensa dal RM a fine risposta |
| Agent di gioco su larga scala | IMPALA + PPO (AlphaStar, OpenAI Five) |
| LLM di ragionamento | GRPO (Lezione 12) — variante di PPO senza critic |
| Dati con sole preferenze | DPO — riduzione in forma chiusa di PPO+KL, nessun campionamento online |

La *forma della loss* di PPO — surrogato clippato + valore + entropia — è l'impalcatura di DPO, GRPO e di quasi ogni pipeline RLHF.

## Mettilo in produzione

Salva come `outputs/skill-ppo-trainer.md`:

```markdown
---
name: ppo-trainer
description: Produce a PPO training config and a diagnostic plan for a given environment.
version: 1.0.0
phase: 9
lesson: 8
tags: [rl, ppo, policy-gradient]
---

Given an environment and training budget, output:

1. Rollout size. `N` envs × `T` steps.
2. Update schedule. `K` epochs, minibatch size, LR schedule.
3. Surrogate params. `ε` (clip), `c_v`, `c_e`, advantage normalization on.
4. Advantage. GAE(`λ`) with explicit `γ` and `λ`.
5. Diagnostics plan. KL, clip fraction, explained variance thresholds with alerts.

Refuse `K > 30` or `ε > 0.3` (unsafe trust region). Refuse any PPO run without advantage normalization or KL/clip monitoring. Flag clip fraction sustained above 0.4 as drift.
```

## Esercizi

1. **Facile.** Esegui PPO su un GridWorld 4×4 con $\epsilon=0.2, K=4$. Confronta l'efficienza di campioni con A2C (una epoch per rollout) a parità di passi d'ambiente.
2. **Medio.** Esplora $K \in \lbrace 1, 4, 10, 30 \rbrace$. Traccia ritorno contro passi d'ambiente e monitora la KL media per aggiornamento. A quale $K$ la KL esplode su questo compito?
3. **Difficile.** Sostituisci il surrogato clippato con una penalità KL adattiva ($\beta$ raddoppiato se $\mathrm{KL} > 2 \cdot \text{target}$, dimezzato se $\mathrm{KL} < \text{target}/2$). Confronta ritorno finale, stabilità e assenza di clipping.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Rapporto di importanza | «r_t(θ)» | $\pi_\theta(a \mid s) / \pi_{\text{old}}(a \mid s)$; scostamento dalla policy che ha raccolto i dati. |
| Surrogato clippato | «Il trucco principale di PPO» | $\min(r \cdot A, \mathop{\mathrm{clip}}(r, 1-\epsilon, 1+\epsilon) \cdot A)$; gradiente piatto oltre il clip sul lato vantaggioso. |
| Trust region | «L'intento di TRPO / PPO» | Limita la KL di ogni aggiornamento per garantire un miglioramento monotono. |
| Penalità KL | «Trust region morbida» | PPO alternativo: $L - \beta \cdot \mathrm{KL}(\pi_\theta \Vert \pi_{\text{old}})$. $\beta$ adattivo. |
| Clip fraction | «Quanto spesso scatta il clipping» | Diagnostica: dovrebbe essere 0.1-0.3; fuori da questo intervallo indica una regolazione sbagliata. |
| Addestramento multi-epoch | «Riuso dei dati» | K epoch su ogni rollout; si scambia costo in varianza con efficienza di campioni. |
| Quasi on-policy | «Per lo più on-policy» | PPO è nominalmente on-policy, ma con K>1 epoch usa in sicurezza dati leggermente off-policy. |
| PPO-KL | «L'altro PPO» | Variante con penalità KL; usata in RLHF dove la KL verso il riferimento è già un vincolo. |

## Letture consigliate

- [Schulman et al. (2017). Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — il paper.
- [Schulman et al. (2015). Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477) — TRPO, il predecessore di PPO.
- [Andrychowicz et al. (2021). What Matters In On-Policy RL? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990) — ogni iperparametro di PPO studiato per ablazione.
- [Ouyang et al. (2022). Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — InstructGPT; la ricetta di PPO dentro RLHF.
- [OpenAI Spinning Up — PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) — esposizione moderna e pulita con PyTorch.
- [CleanRL PPO implementation](https://github.com/vwxyzjn/cleanrl) — PPO di riferimento in un solo file, usato da molti paper.
- [Hugging Face TRL — PPOTrainer](https://huggingface.co/docs/trl/main/en/ppo_trainer) — la ricetta di produzione per PPO sui modelli linguistici; da leggere insieme alla Lezione 09 (RLHF).
- [Engstrom et al. (2020). Implementation Matters in Deep Policy Gradients](https://arxiv.org/abs/2005.12729) — il paper sulle «37 ottimizzazioni a livello di codice»; quali trucchi di PPO sono determinanti e quali folklore.
