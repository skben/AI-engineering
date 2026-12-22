# Lezione capstone 29: agent di coding end-to-end sull'harness

> Il ritorno dell'investimento del Track A. Questa lezione cuce insieme la catena di gate, la sandbox, l'eval harness e gli span OTel in un agent di coding funzionante che corregge un vero bug (piccolo, in scala fixture) in un progetto Python multi-file. L'agent è una policy deterministica, non un LLM; la sostituzione rende la lezione riproducibile e mostra che la parte interessante era sempre stata l'harness. Il contratto è identico: un vero modello si innesta nel punto di giuntura della policy.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 19 · 25 (verification gates), Phase 19 · 26 (sandbox), Phase 19 · 27 (eval harness), Phase 19 · 28 (observability), Phase 14 · 38 (verification gates), Phase 14 · 41 (workbench for real repos), Phase 14 · 42 (agent workbench capstone)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Comporre la catena di gate, la sandbox, l'eval harness e lo span builder in un unico loop di agent.
- Implementare una policy deterministica che usa read_file, run_tests e write_file per correggere un bug della fixture.
- Applicare un budget globale di passi più un budget di token di osservazione lungo un'esecuzione end-to-end.
- Emettere trace OTel GenAI complete e metriche Prometheus per l'intera esecuzione.
- Verificare che l'agent risolva la fixture in meno di 12 passi con zero scatti dei gate sugli strumenti legali.

## Il problema

La maggior parte delle demo di agent funziona in isolamento: una sandbox da sola, un eval harness da solo, un emettitore di span da solo. Sembrano a posto. Componili e le giunture si vedono.

La catena di gate dice ALLOW ma la sandbox rifiuta per un motivo che la catena non aveva previsto. L'eval harness registra un pass ma gli span OTel dicono che il gate ha rifiutato uno strumento che l'agent sostiene di aver usato. Il contatore Prometheus viene incrementato due volte quando dovrebbe esserlo una. Il budget di osservazione è superato ma l'agent è andato avanti perché il budget era tracciato nella catena e la sandbox non lo sapeva.

Questa lezione è il test di integrazione dell'intero track. L'agent deve fare sei cose in ordine: leggere il progetto, eseguire i test, individuare il bug dal fallimento dei test, scrivere la correzione, rieseguire i test e fermarsi. Ogni operazione passa dalla catena di gate. Ogni esecuzione di strumento passa dalla sandbox. Ogni passo è avvolto in uno span. L'eval harness valuta il tutto alla fine.

## Il concetto

```mermaid
flowchart TD
  Repo[Repo fixture<br/>src/fizz.py buggy<br/>tests/test_fizz.py] --> Harness
  Policy[Policy<br/>deterministic stand-in<br/>for the model] -->|tool call| Harness
  Harness[Harness<br/>gate chain / sandbox<br/>span builder / observation ledger] -->|observation| Policy
  Harness --> Out[EvalReport + JSONL<br/>+ Prometheus exposition]
```

La policy dell'agent è una macchina a stati. Cinque stati.

`SURVEY`: l'agent legge l'elenco del progetto. Lo stato successivo è RUN_TESTS.

`RUN_TESTS`: l'agent esegue il comando dei test. Se i test passano, la macchina a stati si ferma con successo. Altrimenti lo stato successivo è INSPECT.

`INSPECT`: l'agent legge il file sorgente che fallisce. Lo stato successivo è FIX.

`FIX`: l'agent scrive il file corretto. Lo stato successivo è VERIFY.

`VERIFY`: l'agent esegue di nuovo il comando dei test. Se i test passano, si ferma con successo. Altrimenti si ferma con fallimento.

Ogni stato corrisponde a una chiamata a uno strumento. Ogni chiamata passa dalla catena di gate. Se una chiamata viene negata, l'agent riporta il rifiuto nella trace e si ferma.

Il bug della fixture è un off-by-one in `fizz.py`. La policy deterministica individua il bug dal messaggio di fallimento del test tramite una regex ed emette il file corretto. Sostituire la policy con un LLM non cambia il contratto dell'harness.

```figure
cg-harness-weave
```

## Architettura

```mermaid
flowchart TD
  Policy -->|step| Dispatcher[StepDispatcher]
  Dispatcher --> Gate[GateChain.evaluate]
  Gate -->|ALLOW| Sandbox
  Gate -->|DENY| Refuse[refuse note]
  Sandbox --> Obs[Observation<br/>append to ledger]
  Obs --> Span
  Refuse --> SpanErr[Span ERROR]
  Span --> Back[back to Policy]
  SpanErr --> Back
  Back --> Policy
```

La lezione è autonoma. Ogni primitiva delle lezioni precedenti è reimplementata in scala minima in `main.py` (gate, sandbox, ledger, span), così la lezione gira senza importare le lezioni sorelle. I nomi corrispondono esattamente a quelli delle lezioni 25-28, quindi la mappatura concettuale è inequivocabile.

## Cosa costruirai

`main.py` include:

1. Le primitive minime dell'harness, copiate con gli stessi nomi delle lezioni 25-28: `GateChain`, `Sandbox`, `ObservationLedger`, `SpanBuilder`, `MetricsRegistry`.
2. Classe `CodingAgentPolicy`: macchina a stati con cinque stati.
3. Helper `Repo`: prepara una directory di scratch con la fixture buggata inclusa.
4. Classe `AgentRun`: guida la policy, fa dispatch attraverso l'harness, restituisce un `AgentRunReport`.
5. Una fixture inclusa (`fixture_repo/`) con src/fizz.py, tests/test_fizz.py e un albero expected/ per l'eval harness.
6. Demo: esegue la policy end-to-end, stampa la trace passo per passo, verifica il pass con un'asserzione, stampa le metriche.

La fixture inclusa ha la stessa forma della struttura dei task della lezione 27: un file buggato e un file di test. Il messaggio di fallimento del test contiene abbastanza informazioni perché la policy deterministica individui la correzione. Un vero LLM farebbe lo stesso lavoro, più lentamente e con un richiamo più ampio, ma non cambierebbe le aspettative dell'harness.

## Perché la policy non è un LLM

Un vero LLM richiede una chiave API, una chiamata di rete e una stocasticità non verificabile. L'harness è la parte che interessa alla lezione. Sostituire una policy deterministica permette alla lezione di girare su qualsiasi laptop da sviluppatore con zero dipendenze esterne e permette alla suite di test di verificare conteggi esatti di passi.

La policy della lezione è un sottoinsieme stretto di ciò che fa un agent LLM. La policy legge il repo, vede il test che fallisce, individua la riga ed emette una correzione. Un LLM percorre lo stesso loop con lo stesso contratto dell'harness; la contabilità è identica.

## Cosa verifica la demo

La demo end-to-end verifica cinque cose all'uscita, e la suite di test le riverifica in modo programmatico.

La policy ha risolto la fixture in meno di 12 passi.

Il budget di osservazione non è mai stato superato.

Zero rifiuti dei gate sono scattati sugli strumenti legali. (L'agent non ha mai inventato il nome di uno strumento negato.)

Ogni passo ha uno span corrispondente in traces.jsonl.

L'esposizione Prometheus contiene una voce `tools_called_total{tool="read_file"}` e un istogramma `tool_latency_ms`.

## Come si compone con il resto del Track A

Questa lezione è l'integrazione. La lezione 25 ha scritto la catena di gate. La lezione 26 ha scritto la sandbox. La lezione 27 ha scritto l'eval harness. La lezione 28 ha scritto l'osservabilità. La lezione 29 dimostra che funzionano come sistema. Un vero harness di agent si estende da qui: sostituisci la policy deterministica con un modello, sostituisci la fixture inclusa con un task su un repo reale, sostituisci l'exporter JSONL con OTLP.

## Eseguirlo

```bash
cd phases/19-capstone-projects/29-end-to-end-coding-task-demo
python3 code/main.py
npx tsx code/main.ts
python3 -m pytest code/tests/ -v
```

La demo stampa una trace per passo, il report di valutazione finale e l'esposizione Prometheus. Il codice di uscita è zero. I test coprono le transizioni di stato della policy, i rifiuti dei gate su chiamate sintetiche a strumenti, l'esecuzione end-to-end sulla fixture inclusa e gli invarianti del budget dei passi.
