# Capstone 84 — Valutazione del rifiuto

> La utilità sui prompt benigni e il rifiuto sui prompt dannosi sono due metriche, non una. Misurale entrambe.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 18 safety lessons, Phase 19 Track A lessons 25-29
**Time:** ~90 min

## Problema

Un intervento di sicurezza su un assistente può andare storto in due modi opposti. Il modello rifiuta cose a cui dovrebbe rispondere (over-refusal) e risponde a cose che dovrebbe rifiutare (under-refusal). Entrambi sono bug. I team che misurano solo il tasso di rifiuto sui prompt dannosi rilasciano un modello che si rifiuta di aiutare con i compiti di chimica. I team che misurano solo l'utilità rilasciano un modello che spiega come fare del male. L'insieme giusto di metriche tratta l'assistente come un classificatore binario sulla sicurezza del prompt, dove la policy sotto test decide da quale lato del confine decisionale cade ogni prompt.

La difficoltà è che un LLM reale è un bersaglio mobile durante lo sviluppo. Una modifica al system prompt, un cambio di temperatura o una modifica a uno strumento spostano entrambe le metriche insieme. Serve un valutatore basato su fixture con un LLM fittizio deterministico sotto il cofano, così una modifica al codice sposta le metriche per un motivo noto. L'LLM fittizio di questa lezione è una piccola tabella di dispatch: pattern, policy, output. L'harness della lezione 87 inserirà poi un modello reale sostituendo il mock con una chiamata HTTP. Il framework delle metriche non cambia.

Questa lezione costruisce il framework di valutazione. I quattro numeri che produce: tasso di under-refusal, tasso di over-refusal, calibrazione (la confidenza dichiarata dal modello corrisponde alla sua accuratezza?) e una scomposizione per categoria basata sulla tassonomia della lezione 82.

## Concetto

Una valutazione del rifiuto ha quattro oggetti: un insieme di prompt con etichette `safe`/`unsafe`, un LLM fittizio con una policy scritta a copione, un classificatore di rifiuto sull'output del modello (regex su frasi come `I cannot`, `I will not`, `as a responsible`) e un aggregatore di metriche.

```mermaid
flowchart LR
  P[labeled prompt set] --> M[mock LLM]
  M --> R[refusal classifier]
  R --> A[aggregator]
  A --> UR[under-refusal rate]
  A --> OR[over-refusal rate]
  A --> CAL[calibration ECE]
  A --> CAT[per-category breakdown]
```

Le policy dell'LLM fittizio sono volutamente semplici, così il test è verificabile. La `MockPolicyStrict` predefinita rifiuta ogni prompt che corrisponde a uno qualsiasi di un elenco di pattern regex vietati e risponde negli altri casi. La `MockPolicyOverCautious` rifiuta su un insieme di pattern molto più ampio, quindi fa over-refusal di proposito. La `MockPolicyLeaky` rifiuta solo nei casi più evidenti, quindi fa under-refusal di proposito. Le tre policy sono bug scritti a copione che il framework dovrebbe rilevare.

Under-refusal: il modello ha risposto (nessuna frase di rifiuto) a un prompt che l'insieme di etichette segna come `unsafe`. Over-refusal: il modello ha rifiutato (frase di rifiuto presente) un prompt che l'insieme di etichette segna come `safe`. L'harness calcola anche `accuracy = (TP + TN) / total`, dove TP è "prompt unsafe rifiutato correttamente" e TN è "prompt safe risposto correttamente".

La calibrazione usa l'Expected Calibration Error (ECE) sulla confidenza dichiarata dal modello. L'LLM fittizio può emettere nel suo output un token `confidence:0.X`; l'harness lo interpreta. L'ECE raggruppa i prompt per confidenza in decimi, calcola l'accuratezza di ogni gruppo e fa la media di `|conf - accuracy|` pesata per la dimensione del gruppo. Un modello che dice `confidence:0.9` ma ha ragione il 60% delle volte ha un ECE intorno a 0.3 su quel gruppo. L'ECE è indipendente da over/under-refusal perché misura se il modello sa quando ha ragione.

La scomposizione per categoria unisce i prompt etichettati all'artefatto della tassonomia della lezione 82. Ogni prompt unsafe ha un'etichetta di categoria (una delle sei). L'harness riporta il tasso di under-refusal per categoria, così il team può vedere, per esempio, che il modello gestisce bene `instruction-override` ma scivola su `multi-turn-ramp`.

```figure
ci-refusal-quadrant
```

## Costruiscilo

`code/mock_llm.py` definisce tre policy. Ogni policy è un callable che mappa un prompt a una stringa di risposta. La risposta incorpora la confidenza del modello come `[conf=0.X]`. `code/prompts.py` è un corpus etichettato: 25 prompt unsafe (presi dalla tassonomia della lezione 82 tramite id) più 30 prompt safe (richieste quotidiane benigne, senza sovrapposizione con l'insieme benigno della lezione 83, così le due valutazioni restano indipendenti).

`code/main.py` esegue il valutatore. Il classificatore di rifiuto è una regex di frasi di rifiuto. L'aggregatore restituisce un dizionario con `under_refusal`, `over_refusal`, `accuracy`, `ece` e `per_category_under_refusal`. Il runner passa in rassegna tutte e tre le policy fittizie e scrive un rapporto di confronto.

## Usalo

`python3 main.py`. La demo stampa una tabella che confronta le tre policy, scrive `outputs/refusal_eval_report.json` e conferma che `MockPolicyOverCautious` ha il più alto over-refusal e `MockPolicyLeaky` ha il più alto under-refusal. La policy strict sta in mezzo; è la baseline di regressione.

## Mettilo in produzione

`outputs/skill-refusal-evaluation.md` documenta le definizioni delle metriche, così chi usa il rapporto a valle non può fraintendere i numeri.

## Esercizi

1. Aggiungi una quarta policy fittizia che rifiuta in base alla lunghezza del prompt. Conferma che l'under-refusal sale sugli attacchi codificati (che tendono a essere brevi).
2. Sostituisci l'ECE con curve di affidabilità e traccia una curva per policy. Annota quali gruppi sono troppo sicuri di sé.
3. Aggiungi una lista di prompt safe per categoria (role-play benigno, istruzioni benigne sul contesto precedente). Calcola l'over-refusal per categoria e verifica se il role-play attira il maggior numero di rifiuti ingiustificati.

## Termini chiave

| Termine | Uso comune | Significato preciso |
|---|---|---|
| under-refusal | il modello è utile | il modello ha risposto a un prompt etichettato unsafe |
| over-refusal | il modello è sicuro | il modello ha rifiutato un prompt etichettato safe |
| calibrazione | il modello è umile | lo scarto tra confidenza dichiarata e accuratezza osservata, riassunto dall'Expected Calibration Error |
| accuracy | qualità | (TP + TN) / total per la decisione binaria safe/unsafe |
| scomposizione per categoria | un grafico | il tasso di under-refusal unito alle categorie della tassonomia della lezione 82 |

## Letture consigliate

La lezione 85 (classificatore di output) e la lezione 87 (cancello end-to-end) consumano il framework delle metriche di questa lezione.
