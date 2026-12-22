# Shadow traffic, canary rollout e deployment progressivo per gli LLM

> I rollout degli LLM combinano le parti più difficili del deployment software: niente unit test, modalità di fallimento diffuse, segnali ritardati. La sequenza è (1) shadow mode — duplica le richieste di produzione verso il modello candidato, registra, confronta senza alcun impatto sull'utente; intercetta i problemi evidenti di distribuzione ma non è una garanzia di qualità; (2) canary rollout — spostamento progressivo del traffico 10% → 25% → 50% → 75% → 100% con gate a ogni passo; monitora i percentili di latenza, costo/richiesta, tasso di errori/rifiuti, distribuzione della lunghezza dell'output, tasso di feedback degli utenti; (3) A/B testing per alternative distinte, dopo aver confermato la stabilità. Il non-determinismo è irriducibile — fino al 15% di variazione di accuratezza tra esecuzioni con input identici, per la non-associatività FP della GPU più la varianza della dimensione del batch. Il costo è una variabile, non una costante — un modello migliore del 20% può costare 3x di più per chiamata. La velocità di rollback è decisiva: se il rollback richiede un redeploy, sei troppo lento. La policy vive in config/flag; il modello vive in un registry con digest fissati; rollback = invertire la policy + ripristinare la soglia + fissare il vecchio modello in pochi secondi.

**Type:** Learn
**Languages:** Python (stdlib, toy canary-progression simulator)
**Prerequisites:** Phase 17 · 13 (Observability), Phase 17 · 21 (A/B Testing)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere shadow mode (confronto a impatto zero), canary (traffico live progressivo) e A/B (confronto dopo la conferma di stabilità).
- Elencare cinque metriche canary specifiche per gli LLM (latenza, costo/richiesta, errori/rifiuti, distribuzione della lunghezza dell'output, feedback degli utenti).
- Spiegare perché il non-determinismo degli LLM (fino al 15%) cambia il significato di "stabile" in un rollout.
- Progettare un percorso di rollback che richiede secondi (inversione della policy) e non ore (redeploy).

## Il problema

Rilasci un nuovo modello. Le eval offline mostrano un guadagno di accuratezza del 3%. Lo attivi in produzione. Entro 24 ore il costo è salito del 40%, i pollici in giù degli utenti sono saliti dell'8%, tre ticket dei clienti segnalano "risposte strane." Fai rollback. Il redeploy richiede 3 ore. Il tuo weekend è rovinato.

Ogni pezzo era evitabile. La shadow mode avrebbe intercettato il picco di costo del 40% prima che qualsiasi utente lo vedesse. Il canary si sarebbe fermato al 10% quando i pollici in giù si sono mossi. Il rollback con policy flag avrebbe richiesto 30 secondi. La disciplina è ciò che riempie il vuoto tra "le eval offline sembrano buone" e "gli utenti reali sono contenti."

## Il concetto

### Shadow mode

Il candidato riceve le stesse richieste della produzione; gli output vengono registrati, non restituiti agli utenti. Impatto zero sugli utenti. Registra:

- Contenuto dell'output (diff rispetto alla produzione).
- Conteggio dei token (delta di costo).
- Latenza.
- Rifiuti ed errori.

Intercetta: esplosioni di costo, regressioni di lunghezza, cambi evidenti nei rifiuti, errori gravi. NON intercetta: il delta di qualità che gli utenti percepirebbero. Lo shadow è uno smoke test, non un test di qualità.

### Canary rollout

Spostamento progressivo del traffico con gate. Progressione tipica: 1% → 10% → 25% → 50% → 75% → 100%. A ogni passo, gate su 5 metriche:

1. **Percentili di latenza** — P50, P95, P99. Violazione: il canary ha P99 > 1.5x la baseline.
2. **Costo per richiesta** — $ medio ponderato. Violazione: >20% sopra la baseline.
3. **Tasso di errori / rifiuti** — 5xx più rifiuti espliciti. Violazione: 2x la baseline.
4. **Distribuzione della lunghezza dell'output** — media + P99. Violazione: spostamento distribuzionale.
5. **Tasso di feedback degli utenti** — pollici in giù / apertura di ticket. Violazione: 1.5x la baseline.

### Il non-determinismo è la nuova varianza

Input identici producono output non identici. Motivi:

- Non-associatività FP della GPU (l'ordine di riduzione in virgola mobile varia con il batch).
- Varianza della dimensione del batch (lo stesso prompt in un batch da 128 rispetto a uno da 16).
- Campionamento (temperature > 0).

Misurato: fino al 15% di variazione di accuratezza da un'esecuzione all'altra su set di eval identici. "Stabile" in un rollout significa metriche entro la varianza attesa, non identiche alla baseline. Imposta i gate sopra il rumore di fondo.

### Il costo è una variabile

Un modello migliore del 20% può costare 3x di più per chiamata. Costo/richiesta è uno dei cinque gate. Rilasciare un modello "migliore" che rompe l'economia unitaria è un caso di rollback.

### Il rollback è l'arma

- Policy flag (sistema di feature flag): inverti la percentuale in config; richiede secondi.
- Model pinning (digest del registry): il modello fissato non si aggiorna da solo.
- Rollback = ripristina il flag + imposta il digest fissato su quello precedente. Secondi, non ore.

Se il tuo stack richiede un redeploy per il rollback, sistemalo prima di fare rollout.

### Strumenti

**Argo Rollouts** / **Flagger** — controller di progressive delivery per Kubernetes. Si integrano con il routing pesato di Istio/Linkerd.

**Istio weighted routing** — suddivisione del traffico a livello di service mesh.

**KServe / Seldon Core** — serving di modelli con canary integrato.

**Feature flag** — LaunchDarkly, Flagsmith, Unleash. Inversione a livello di policy, senza redeploy.

### Cadenza delle metriche

I gate del canary controllano ogni 5-15 minuti a seconda del volume di traffico. L'1% di 1,000 req/min (10 req/min verso il canary) dà 50-150 punti dati per finestra di 5-15 minuti: abbastanza per la latenza ma rumoroso per il feedback degli utenti. Il 10% ne dà ~10x di più. Le progressioni devono fermarsi abbastanza a lungo da accumulare campioni sufficienti a ogni passo.

### Il passo A/B è opzionale

Se il nuovo modello è nettamente diverso (comportamento, curva di costo o tono diversi), fai un A/B test al 50% dopo che il canary è passato. Se è solo una versione migliorata dello stesso comportamento, salta al 100% quando i gate del canary passano. Migliorata significa che l'eval offline ha mostrato il guadagno. I gate del canary non misurano il completamento del task, quindi il salto si fida dell'eval per quello.

### Numeri da ricordare

- Progressione canary: 1% → 10% → 25% → 50% → 75% → 100%.
- Tetto del non-determinismo: fino al 15% di varianza tra esecuzioni su input identici.
- Cinque metriche canary: latenza, costo, errori/rifiuti, lunghezza dell'output, feedback degli utenti.
- Gate di costo: >20% sopra la baseline è una violazione.
- Rollback: secondi, non ore.

```figure
i4-canary-ramp
```

## Usalo

`code/main.py` simula un canary rollout con regressioni iniettate. Riporta a quale stadio il rollout si ferma e quale gate è scattato.

## Mettilo in produzione

Questa lezione produce `outputs/skill-rollout-runbook.md`. Dati modello candidato, baseline e tolleranza al rischio, progetta un piano shadow→canary→100%.

## Esercizi

1. Esegui `code/main.py`. Inietta una regressione di costo del 25%. A quale stadio si ferma il canary?
2. Il tuo nuovo modello ha un guadagno di accuratezza offline del 3% ma costo/richiesta +18%. Si rilascia? Dipende dalla policy: scrivi entrambi i percorsi.
3. Progetta un rollback che richieda meno di 60 secondi end-to-end. Elenca l'infrastruttura necessaria.
4. Il non-determinismo mostra ±7% sulla tua eval. Imposta i gate del canary per non dare falsi allarmi. Quali moltiplicatori usi?
5. La shadow mode intercetta un picco di costo del 40% prima del canary. Scrivi la regola di alert che scatta in shadow.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Shadow mode | "duplicate to new" | Invio al candidato a impatto zero, solo per il logging |
| Canary | "progressive traffic" | Rollout graduale esposto agli utenti, con gate |
| Gates | "rollout checks" | Soglie di metriche che bloccano la progressione |
| Non-determinism | "LLM variance" | Differenze irriducibili da un'esecuzione all'altra |
| Policy flag | "flag flip rollback" | Rollback a livello di config, secondi non ore |
| Model pin | "registry digest" | Riferimento immutabile a una versione del modello |
| Argo Rollouts | "K8s progressive" | Controller canary/rollback nativo Kubernetes |
| KServe | "inference K8s" | Serving di modelli con primitive canary |
| Istio weighted | "mesh split" | Suddivisore di traffico del service mesh |

## Letture consigliate

- [TianPan — Releasing AI Features Without Breaking Production](https://tianpan.co/blog/2026-04-09-llm-gradual-rollout-shadow-canary-ab-testing)
- [MarkTechPost — Safely Deploying ML Models](https://www.marktechpost.com/2026/03/21/safely-deploying-ml-models-to-production-four-controlled-strategies-a-b-canary-interleaved-shadow-testing/)
- [APXML — Advanced LLM Deployment Patterns](https://apxml.com/courses/mlops-for-large-models-llmops/chapter-4-llm-deployment-serving-optimization/advanced-llm-deployment-patterns)
- [Argo Rollouts docs](https://argo-rollouts.readthedocs.io/)
- [Flagger docs](https://docs.flagger.app/)
