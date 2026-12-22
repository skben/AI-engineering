# A/B testing delle funzionalità LLM — GrowthBook, Statsig e il problema delle sensazioni

> L'A/B testing tradizionale non è stato pensato per gli LLM non deterministici. La distinzione cruciale: le eval rispondono a "il modello sa fare il lavoro?" Gli A/B test rispondono a "agli utenti importa?" Servono entrambi; rilasciare sulla base di controlli a sensazione è finita. Cosa testare nel 2026: prompt engineering (formulazione), scelta del modello (GPT-4 vs GPT-3.5 vs OSS; accuratezza vs costo vs latenza), parametri di generazione (temperature, top-p). Casi reali: una variante di reward model per un chatbot ha portato +70% di lunghezza delle conversazioni e +30% di retention; gli esperimenti di Nextdoor sugli oggetti delle email AI hanno portato +1% di CTR dopo il raffinamento della funzione di ricompensa; Khanmigo di Khan Academy ha iterato su un asse latenza vs accuratezza matematica. Divisione tra le piattaforme: **Statsig** (acquisita da OpenAI per $1.1B a settembre 2025) — sequential testing, CUPED, tutto in uno. **GrowthBook** — open source, warehouse-native, motori Bayesiano + Frequentista + Sequenziale, CUPED, controlli SRM, correzioni Benjamini-Hochberg + Bonferroni. Scegli in base alla preferenza per SQL sul warehouse e a quanto conti per la tua organizzazione che sia "acquisita da OpenAI".

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy sequential test simulator)
**Prerequisites:** Phase 17 · 13 (Observability), Phase 17 · 20 (Progressive Deployment)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Distinguere le eval ("il modello sa fare il lavoro") dagli A/B test ("agli utenti importa").
- Elencare tre assi testabili (prompt, modello, parametri) e scegliere la metrica per ciascuno.
- Spiegare CUPED, il sequential testing e le correzioni per confronti multipli di Benjamini-Hochberg.
- Scegliere Statsig o GrowthBook in base all'approccio SQL sul warehouse e alla posizione sull'acquisizione aziendale.

## Il problema

Hai messo a punto a mano un system prompt. Sembra migliore. Lo rilasci. La conversione cambia per puro rumore. Dai la colpa alla metrica. Oppure hai rilasciato un nuovo modello e la conversione non si è mossa: il modello è peggiorato o il cambiamento era troppo piccolo per essere rilevato? Non lo sai, perché hai rilasciato senza un A/B.

Le eval rispondono se il modello sa svolgere un task su un set etichettato. Non rispondono se gli utenti preferiscono l'output. Solo un esperimento online controllato risponde, e solo se l'esperimento ha abbastanza potenza, tiene conto del non-determinismo e corregge per i confronti multipli.

## Il concetto

### Eval vs A/B test

**Eval** — offline, set etichettato, giudice (rubrica, LLM-as-judge o umano). Risposta: "L'output è corretto / utile / sicuro su questa distribuzione fissa?"

**A/B test** — online, utenti reali, randomizzato. Risposta: "La nuova variante sposta la metrica a livello di utente che conta?"

Servono entrambi. Le eval intercettano le regressioni prima dell'esposizione; l'A/B conferma l'impatto sul prodotto dopo.

### Cosa testare

1. **Prompt engineering** — formulazione, struttura del system prompt, esempi. Metrica: successo del task, retention degli utenti, costo/richiesta.
2. **Scelta del modello** — GPT-4 vs GPT-3.5-Turbo vs Llama-OSS. Metrica: accuratezza (task) + costo/richiesta + latenza P99. Multi-obiettivo.
3. **Parametri di generazione** — temperature, top-p, max_tokens. Metrica: specifica del task (diversità dell'output vs determinismo).

### CUPED — riduzione della varianza

Controlled-experiments Using Pre-Experiment Data. Elimina per regressione la varianza del periodo pre-esperimento prima di confrontare il periodo post. Riduzione tipica della varianza: 30-70%. La dimensione effettiva del campione aumenta gratis.

Implementazione: la implementano sia Statsig sia GrowthBook.

### Sequential testing

L'A/B classico assume una dimensione del campione fissa. I test sequenziali ("guarda e decidi") controllano il tasso di falsi positivi con osservazioni ripetute. Le procedure sequenziali sempre valide (mSPRT, le confidence sequence di Howard) permettono di fermarsi presto sui vincitori chiari.

### Correzioni per confronti multipli

Eseguire 20 A/B test al 95% di confidenza produce un falso positivo per puro caso. La correzione di Bonferroni restringe l'α per singolo test; Benjamini-Hochberg controlla il false discovery rate. GrowthBook implementa entrambe.

### SRM — sample ratio mismatch

L'hash di assegnazione randomizza gli utenti sulle varianti. Se una divisione 50/50 produce 47/53, qualcosa è rotto: il controllo SRM lo segnala. Entrambe le piattaforme lo implementano.

### Statsig vs GrowthBook

**Statsig**:
- Acquisita da OpenAI per $1.1B (settembre 2025). Hosted, SaaS.
- Sequential testing, CUPED, popolazioni held-out.
- Tutto in uno: feature flag + sperimentazione + osservabilità.
- Adatta a: team che vogliono già un prodotto integrato e non si preoccupano della proprietà di OpenAI.

**GrowthBook**:
- Open source (MIT); warehouse-native (legge direttamente da Snowflake/BigQuery/Redshift).
- Più motori: Bayesiano, Frequentista, Sequenziale.
- CUPED, SRM, correzioni Bonferroni e BH.
- Self-host o cloud gestito.
- Adatta a: realtà basate su SQL sul warehouse, in cui il data team controlla il livello delle metriche e si vuole l'OSS.

### Il non-determinismo complica la potenza

Lo stesso prompt produce output diversi. I calcoli di potenza tradizionali assumono osservazioni IID. Con il non-determinismo degli LLM la dimensione effettiva del campione è inferiore a quella nominale. Moltiplica la dimensione del campione richiesta per ~1.3-1.5x come margine di sicurezza.

### Risultati di casi reali

- Variante di reward model per chatbot: +70% di lunghezza delle conversazioni, +30% di retention.
- Oggetti delle email di Nextdoor: +1% di CTR dopo il raffinamento della funzione di ricompensa.
- Khanmigo di Khan Academy: compromesso iterativo tra latenza e accuratezza matematica.

### L'anti-pattern: rilasciare a sensazione

Ogni ingegnere senior sa citare una funzionalità rilasciata perché "sembra migliore", senza A/B. Per la maggior parte di esse le metriche di prodotto sono regredite senza che il team se ne accorgesse per mesi. L'A/B è la funzione che forza la disciplina.

### Numeri da ricordare

- Statsig acquisita da OpenAI: $1.1B, settembre 2025.
- GrowthBook: open source MIT; Bayesiano + Frequentista + Sequenziale.
- Riduzione della varianza con CUPED: 30-70%.
- Non-determinismo LLM → +30-50% di margine sulla dimensione del campione.

```figure
mx-sequential-test
```

## Usalo

`code/main.py` simula un A/B test sequenziale con confini fissi e sequenziali. Mostra come il sequenziale permetta di fermarsi presto.

## Mettilo in produzione

Questa lezione produce `outputs/skill-ab-plan.md`. Dati modifica della funzionalità, carico di lavoro e baseline, sceglie piattaforma, gate e dimensione del campione.

## Esercizi

1. Esegui `code/main.py`. Per un incremento atteso del 5% con una conversione di base del 3%, quale dimensione del campione serve per l'80% di potenza?
2. Scegli Statsig o GrowthBook per un cliente on-prem del settore sanitario regolamentato.
3. Progetta un A/B che testi GPT-4 vs GPT-3.5 sul costo per ticket risolto. Qual è la metrica primaria, la metrica di guardrail, la secondaria?
4. Il tuo canary passa ma l'A/B mostra -1.2% di conversione. Rilasci? Scrivi i criteri di escalation.
5. Applica CUPED con una covariata del periodo pre che spiega il 60% della varianza del periodo post (correlazione al quadrato 0.6). Calcola l'aumento della dimensione effettiva del campione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Eval | "offline test" | Valutazione della capacità del modello su un set etichettato |
| A/B test | "experiment" | Confronto randomizzato dal vivo sugli utenti |
| CUPED | "variance reduction" | Regressione sul periodo pre per ridurre la varianza |
| Sequential test | "peek-ok test" | Procedura sempre valida che consente di fermarsi presto |
| Multiple comparison | "the family error" | Eseguire molti test gonfia i falsi positivi |
| Bonferroni | "tight correction" | Divide α per il numero di test |
| Benjamini-Hochberg | "BH FDR" | Controllo del false discovery rate, meno conservativo |
| SRM | "bad split" | Sample ratio mismatch; bug di assegnazione |
| Statsig | "OpenAI owned" | Piattaforma commerciale tutto in uno, acquisita nel 2025 |
| GrowthBook | "the OSS one" | Piattaforma warehouse-native MIT |
| mSPRT | "sequential probability ratio test" | Procedura sequenziale classica |

## Letture consigliate

- [GrowthBook — How to A/B Test AI](https://blog.growthbook.io/how-to-a-b-test-ai-a-practical-guide/)
- [Statsig — Beyond Prompts: Data-Driven LLM Optimization](https://www.statsig.com/blog/llm-optimization-online-experimentation)
- [Statsig vs GrowthBook comparison](https://www.statsig.com/perspectives/ab-testing-feature-flags-comparison-tools)
- [Deng et al. — CUPED](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)
- [Howard — Confidence Sequences](https://arxiv.org/abs/1810.08240)
