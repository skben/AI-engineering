# Valutazione — FID, CLIP score, preferenza umana

> Ogni classifica di modelli generativi cita FID, CLIP score e un win rate da un'arena di preferenza umana. Ogni numero ha una modalità di fallimento che un ricercatore determinato può sfruttare. Se non conosci le modalità di fallimento, non puoi distinguere un miglioramento reale da una corsa truccata.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 8 · 01 (Taxonomy), Phase 2 · 04 (Evaluation Metrics)
**Time:** ~45 minutes

## Il problema

Un modello generativo viene giudicato sulla *qualità dei campioni* e sull'*aderenza al condizionamento*. Nessuna delle due ha una misura in forma chiusa. Il tuo modello deve generare 10.000 immagini; qualcosa deve assegnare loro dei numeri; devi fidarti di quei numeri tra famiglie di modelli, tra risoluzioni, tra architetture. Tre metriche sono sopravvissute alla prova del 2014-2026:

- **FID (Fréchet Inception Distance).** Una distanza tra due distribuzioni — reale e generata — nello spazio delle feature di una rete Inception. Più basso è meglio.
- **CLIP score.** Similarità coseno tra l'embedding CLIP-immagine di un'immagine generata e l'embedding CLIP-testo di un prompt. Più alto è meglio. Misura l'aderenza al prompt.
- **Preferenza umana.** Metti due modelli uno contro l'altro sullo stesso prompt, fai scegliere agli umani (o a un modello di classe GPT-4) il migliore, aggrega in un punteggio Elo.

Vedrai anche: IS (inception score, in gran parte ritirato), KID, CMMD, ImageReward, PickScore, HPSv2, MJHQ-30k. Ciascuna corregge un difetto della precedente.

## Il concetto

![FID, CLIP e preferenza: tre assi, modalità di fallimento diverse](../assets/evaluation.svg)

### FID — qualità dei campioni

Heusel et al. (2017). Passi:

1. Estrai le feature di Inception-v3 (2048-D) per N immagini reali e N generate.
2. Adatta una gaussiana a ciascun insieme: calcola media $\mu_r, \mu_g$ e covarianza $\Sigma_r, \Sigma_g$.
3. $\text{FID} = \lVert \mu_r - \mu_g \rVert^2 + \mathop{\mathrm{Tr}}\left(\Sigma_r + \Sigma_g - 2 \cdot (\Sigma_r \cdot \Sigma_g)^{0.5}\right)$.

Interpretazione: distanza di Fréchet tra due gaussiane multivariate nello spazio delle feature. Più basso = distribuzioni più simili.

Modalità di fallimento:
- **Distorto con N piccolo.** Il FID è un errore quadratico medio sulla distribuzione delle feature: un N piccolo sottostima la covarianza e dà un FID falsamente basso. Usa sempre $N \ge 10{,}000$.
- **Dipendente da Inception.** Inception-v3 è stata addestrata su ImageNet. I domini lontani da ImageNet (volti, arte, immagini di testo) producono un FID privo di significato. Usa un estrattore di feature specifico per il dominio.
- **Manipolazione.** Fare overfitting al prior di Inception dà un FID basso senza miglioramenti di qualità visiva. Lo si batte con CMMD (sotto).

### CLIP score — aderenza al prompt

Radford et al. (2021). Per un'immagine generata + prompt:

```
clip_score = cos_sim( CLIP_image(x_gen), CLIP_text(prompt) )
```

Media su 30k immagini generate → uno scalare confrontabile tra modelli.

Modalità di fallimento:
- **I punti ciechi di CLIP.** CLIP ha un ragionamento compositivo debole ("a red cube on a blue sphere" spesso fallisce). I modelli possono posizionarsi bene nel CLIP score senza seguire davvero prompt complessi.
- **Bias per prompt corti.** I prompt corti hanno più corrispondenze CLIP-immagine in natura. I prompt più lunghi hanno meccanicamente CLIP score più bassi.
- **Manipolazione del prompt.** Includere "high quality, 4k, masterpiece" nel prompt gonfia il CLIP score senza migliorare il legame immagine-testo.

CMMD (Jayasumana et al., 2024) ne risolve alcuni: usa feature CLIP al posto di Inception, la maximum-mean discrepancy al posto di Fréchet. Migliore nel rilevare differenze di qualità sottili.

### Preferenza umana — la verità di riferimento

Scegli un insieme di prompt. Genera con il modello A e il modello B. Mostra le coppie a degli umani (o a un forte giudice LLM). Aggrega le vittorie in un punteggio Elo o Bradley-Terry. Benchmark:

- **PartiPrompts (Google)**: 1.600 prompt diversi, 12 categorie.
- **HPSv2**: 107k annotazioni umane, molto usato come proxy automatico.
- **ImageReward**: 137k coppie di preferenze prompt-immagine, licenza MIT.
- **PickScore**: addestrato su 2.6M preferenze di Pick-a-Pic.
- **Arene di immagini in stile Chatbot Arena**: https://imagearena.ai/ e altre.

Modalità di fallimento:
- **Varianza dei giudici.** I non esperti hanno preferenze diverse dagli esperti. Usa entrambi.
- **Distribuzione dei prompt.** Prompt scelti ad arte favoriscono una famiglia. Documenta sempre.
- **Reward hacking del giudice LLM.** Il giudice GPT-4 si fa ingannare da output belli ma sbagliati. Triangola con gli umani.

## Usali insieme

Un report di valutazione in produzione dovrebbe includere:

1. FID su 10-30k campioni contro una distribuzione reale tenuta da parte (qualità dei campioni).
2. CLIP score / CMMD sugli stessi campioni rispetto ai loro prompt (aderenza).
3. Win rate in un'arena in cieco contro il modello precedente (preferenza complessiva).
4. Analisi delle modalità di fallimento: 50 output campionati a caso, segnalati per problemi noti (anatomia delle mani, resa del testo, conteggio coerente degli oggetti).

Qualsiasi metrica singola è una bugia. Tre metriche concordi + una revisione qualitativa sono un'affermazione.

```figure
gx-fid-distributions
```

## Costruiscilo

`code/main.py` implementa FID, un analogo del CLIP score e l'aggregazione Elo su "vettori di feature" sintetici (usiamo vettori 4-D come sostituti delle feature di Inception). Vedrai:

- Il calcolo del FID con un N piccolo e con un N grande: il bias.
- Il "CLIP score" come similarità coseno tra insiemi di feature.
- La regola di aggiornamento Elo da un flusso di preferenze sintetico.

### Passo 1: FID in quattro righe

```python
def fid(real_features, gen_features):
    mu_r, cov_r = mean_and_cov(real_features)
    mu_g, cov_g = mean_and_cov(gen_features)
    mean_diff = sum((a - b) ** 2 for a, b in zip(mu_r, mu_g))
    trace_term = trace(cov_r) + trace(cov_g) - 2 * sqrt_cov_product(cov_r, cov_g)
    return mean_diff + trace_term
```

### Passo 2: similarità coseno in stile CLIP

```python
def clip_like(image_feat, text_feat):
    dot = sum(a * b for a, b in zip(image_feat, text_feat))
    norm = math.sqrt(dot_self(image_feat) * dot_self(text_feat))
    return dot / max(norm, 1e-8)
```

### Passo 3: aggregazione Elo

```python
def elo_update(r_a, r_b, winner, k=32):
    expected_a = 1 / (1 + 10 ** ((r_b - r_a) / 400))
    actual_a = 1.0 if winner == "a" else 0.0
    r_a_new = r_a + k * (actual_a - expected_a)
    r_b_new = r_b - k * (actual_a - expected_a)
    return r_a_new, r_b_new
```

## Insidie

- **FID con N=1000.** L'euristica è inaffidabile sotto N=10k. I paper che riportano FID con N basso stanno barando.
- **Confrontare il FID tra risoluzioni.** Il ridimensionamento a 299×299 di Inception cambia la distribuzione delle feature. Confronta solo a risoluzione uguale.
- **Riportare un solo seed.** Esegui almeno 3 seed. Riporta la deviazione standard.
- **Gonfiare il CLIP score con i negative prompt.** Alcune pipeline aumentano CLIP facendo overfitting al prompt. Controlla la saturazione visiva.
- **Bias dell'Elo dovuto a sovrapposizione di prompt.** Se entrambi i modelli hanno visto un prompt del benchmark durante l'addestramento, l'Elo non ha significato. Usa insiemi di prompt tenuti da parte.
- **Distorsione della valutazione umana a pagamento.** Gli annotatori di Prolific e MTurk tendono a essere più giovani / vicini alla tecnologia. Mescola con esperti di arte/design reclutati.

## Usalo

Protocollo di valutazione in produzione nel 2026:

| Pilastro | Minimo | Consigliato |
|--------|---------|-------------|
| Qualità dei campioni | FID su 10k contro reali tenuti da parte | + CMMD su 5k + FID su un sottoinsieme per categoria |
| Aderenza al prompt | CLIP score su 30k | + HPSv2 + ImageReward + question answering in stile VQA |
| Preferenza | 200 coppie in cieco contro la baseline | + 2000 coppie umane + giudice LLM + Chatbot Arena |
| Analisi dei fallimenti | 50 segnalati a mano | 500 segnalati a mano + classificatore di sicurezza automatico |

Tutti e quattro i pilastri in un solo report = un'affermazione. Uno solo = marketing.

## Mettilo in produzione

Salva `outputs/skill-eval-report.md`. La skill prende un nuovo checkpoint del modello + baseline e restituisce un piano di valutazione completo: dimensioni dei campioni, metriche, sonde per le modalità di fallimento, criteri di approvazione.

## Esercizi

1. **Facile.** Esegui `code/main.py`. Confronta il FID a N=100 contro N=1000 sulle stesse distribuzioni sintetiche. Riporta l'entità del bias.
2. **Medio.** Implementa CMMD a partire da feature sintetiche in stile CLIP (vedi Jayasumana et al., 2024 per la formula). Confronta la sensibilità alle differenze di qualità rispetto al FID.
3. **Difficile.** Replica il setup di HPSv2: prendi 1000 coppie immagine-prompt da un sottoinsieme di Pick-a-Pic, fai il fine-tuning di un piccolo scorer basato su CLIP sulle preferenze e misura il suo accordo con un insieme tenuto da parte.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| FID | "Fréchet Inception Distance" | Distanza di Fréchet tra i fit gaussiani delle feature Inception reali e generate. |
| CLIP score | "Similarità testo-immagine" | Similarità coseno tra gli embedding CLIP di immagine e testo. |
| CMMD | "Il sostituto del FID" | MMD sulle feature CLIP; meno distorta, nessuna assunzione gaussiana. |
| IS | "Inception score" | Exp KL(p(y|x) || p(y)); correla male sui modelli moderni, ritirato. |
| HPSv2 / ImageReward / PickScore | "Proxy di preferenza appresi" | Piccoli modelli addestrati su preferenze umane; usati come giudici automatici. |
| Elo | "Punteggio degli scacchi" | Aggregazione Bradley-Terry delle vittorie a coppie. |
| PartiPrompts | "L'insieme di prompt di benchmark" | 1.600 prompt curati da Google in 12 categorie. |
| FD-DINO | "Sostituto auto-supervisionato" | FD con feature DINOv2; migliore per i domini fuori da ImageNet. |

## Nota di produzione: anche la valutazione è un carico di inferenza

Calcolare il FID su 10k campioni significa generare 10k immagini. Per un SDXL base a 50 passi a 1024² su una singola L4, sono ~11 ore di inferenza a richiesta singola. I budget di valutazione sono reali, e l'inquadramento è esattamente lo scenario di inferenza offline (massimizza il throughput, ignora il TTFT):

- **Batch al massimo, dimentica la latenza.** Valutazione offline = batching statico alla dimensione massima che entra in memoria. `pipe(...).images` con `num_images_per_prompt=8` su una H100 da 80GB è 4-6× più veloce in tempo reale rispetto alla richiesta singola.
- **Metti in cache le feature reali.** L'estrazione di feature Inception (FID) o CLIP (CLIP-score, CMMD) sull'insieme di riferimento reale si esegue *una volta*, salvata come `.npz`. Non ricalcolarla a ogni valutazione.

Per CI / gate di regressione: esegui FID + CLIP score su un sottoinsieme di 500 campioni per PR (~30 min); esegui ogni notte il FID completo su 10k + HPSv2 + Elo.

## Letture consigliate

- [Heusel et al. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID)](https://arxiv.org/abs/1706.08500) — il paper sul FID.
- [Jayasumana et al. (2024). Rethinking FID: Towards a Better Evaluation Metric for Image Generation (CMMD)](https://arxiv.org/abs/2401.09603) — CMMD.
- [Radford et al. (2021). Learning Transferable Visual Models from Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020) — CLIP.
- [Wu et al. (2023). HPSv2: A Comprehensive Human Preference Score](https://arxiv.org/abs/2306.09341) — HPSv2.
- [Xu et al. (2023). ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation](https://arxiv.org/abs/2304.05977) — ImageReward.
- [Yu et al. (2023). Scaling Autoregressive Models for Content-Rich Text-to-Image Generation (Parti + PartiPrompts)](https://arxiv.org/abs/2206.10789) — PartiPrompts.
- [Stein et al. (2023). Exposing flaws of generative model evaluation metrics](https://arxiv.org/abs/2306.04675) — rassegna delle modalità di fallimento.
