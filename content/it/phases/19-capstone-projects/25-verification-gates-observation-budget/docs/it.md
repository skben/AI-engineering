# Lezione capstone 25: gate di verifica e budget di osservazione

> Un harness di agent senza un livello di verifica è un desiderio in trench. Questa lezione costruisce la catena deterministica di gate che decide se una chiamata a uno strumento può partire, quanta parte del suo output l'agent può vedere e quando il loop deve fermarsi perché l'agent ha letto troppo. La catena è una funzione di piccoli gate con nome più un ledger di osservazione che tiene traccia di ogni token mostrato al modello.

**Type:** Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 19 · 20-24 (Track A1: agent loop, tool registry, message store, prompt builder, model router), Phase 14 · 33 (instructions as constraints), Phase 14 · 36 (scope contracts), Phase 14 · 38 (verification gates)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Costruire un protocollo `VerificationGate` con un metodo deterministico `evaluate(call)`.
- Comporre gate di budget, recency, whitelist e regex in una catena con semantica di short-circuit.
- Tracciare ogni osservazione tramite un `ObservationLedger` indicizzato per strumento e turno.
- Rifiutare una chiamata a uno strumento quando il budget cumulativo di osservazione verrebbe superato.
- Esporre un record strutturato `GateDecision` che l'osservabilità a valle possa ingerire.

## Il problema

Quando un harness di agent lascia che il modello chiami gli strumenti liberamente, tre classi di bug compaiono entro la prima ora di uso reale.

La prima è l'osservazione illimitata. Un grep su un repo da 200K righe scarica mezzo milione di token di output nel turno successivo. Il modello vede una corrispondenza per kilobyte e il resto del contesto è sprecato. Il conto dei token è alto e l'agent ora è peggiore, non migliore, nel compito.

La seconda è la recency obsoleta. Un compito di lunga durata accumula cinquanta chiamate a strumenti. Il modello rilegge il primo read_file del turno tre come se fosse stato vivo. Le modifiche fatte al turno quarantasette non compaiono mai perché il prompt builder ha serializzato per prime le osservazioni più vecchie.

La terza è lo scivolamento dei privilegi. Un compito di ricerca inizia chiamando `web_search`, poi in qualche modo finisce per eseguire `shell` perché il modello ha inventato il nome di uno strumento e l'harness ha ripiegato su un comportamento permissivo. Quando qualcuno legge la trace, un file spazzatura sta in /tmp e un curl è stato eseguito contro un'API privata.

Un gate di verifica è il componente dell'harness che dice no. Non è un modello. Non è un giudice. È una funzione deterministica di `(call, history, ledger)` che restituisce ALLOW o DENY con un motivo. Il motivo viene registrato. Il modello viene informato. Il loop continua o si interrompe.

## Il concetto

```mermaid
flowchart LR
  Call[tool_call] --> Chain[Gate chain]
  Chain -->|ALLOW| Dispatch[dispatch tool]
  Chain -->|DENY| Reason[reason]
  Reason --> Store[append to message store]
  Reason --> Refusal[increment refusal_count]
  Reason --> Loop[loop continues<br/>or aborts at threshold]
```

Un gate è qualsiasi cosa con un metodo `evaluate(call, ctx) -> GateDecision`. La catena è una lista ordinata. La valutazione fa short-circuit al primo deny. L'ordine conta: i gate strutturali economici girano prima dei gate costosi che contano i token.

Questa lezione include quattro gate:

- `WhitelistGate`. I nomi di strumento ammessi sono un insieme esplicito. Tutto ciò che sta fuori viene negato. È il gate più economico e gira per primo.
- `RegexGate`. Gli argomenti dello strumento vengono confrontati con una regex. Utile per rifiutare chiamate shell con `rm -rf` o chiamate HTTP a IP interni. Pura sul payload della chiamata.
- `RecencyGate`. Il modello vede solo le osservazioni degli ultimi N turni. Quelle più vecchie vengono mascherate. Il gate rifiuta una chiamata a uno strumento il cui risultato estenderebbe una finestra di osservazione già scaduta.
- `BudgetGate`. I token cumulativi letti dal modello nella sessione hanno un tetto. Quando il ledger dice che il tetto è raggiunto, ogni ulteriore chiamata a strumenti viene negata.

Il ledger di osservazione è la contabilità. Ogni chiamata riuscita a uno strumento scrive una riga: nome dello strumento, turno, token emessi, cumulativo. Il ledger risponde a due domande: quanto ha visto il modello in totale e quanto ha visto dello strumento X. Il gate di budget legge la prima. Un gate di budget per strumento, che scriverai come esercizio, legge la seconda.

```figure
cg-gate-chain
```

## Architettura

```mermaid
flowchart TD
  Harness[AgentHarness<br/>lessons 20-24] --> Chain[GateChain<br/>WhitelistGate / RegexGate<br/>RecencyGate / BudgetGate]
  Chain -->|ALLOW| Dispatch[tool_dispatch]
  Dispatch --> Result[Tool result]
  Result -->|write| Ledger[ObservationLedger<br/>per-tool count<br/>cumulative]
  Ledger -->|record| Store[MessageStore]
```

L'harness interroga la catena. La catena acconsente o rifiuta. Se acconsente, lo strumento gira, il ledger registra e il risultato viene aggiunto al message store. Se rifiuta, al modello viene passato il rifiuto come messaggio di sistema e il loop decide se riprovare o interrompersi.

## Cosa costruirai

L'implementazione è un singolo `main.py` più i test.

1. Le dataclass `Observation` e `ToolCall` definiscono le forme sul cavo.
2. `ObservationLedger` registra righe `(turn, tool, tokens)` e risponde a `cumulative()` e `per_tool(name)`.
3. `GateDecision` porta `(allow, reason, gate_name)`.
4. `VerificationGate` è il protocollo. Ogni gate implementa `evaluate(call, ctx)`.
5. `GateChain` avvolge una lista ordinata. Chiama ogni gate, restituisce il primo deny, oppure restituisce allow se ogni gate passa.
6. La demo esegue un minuscolo loop di agent sintetico. Tre turni. Il terzo turno fa scattare il gate di budget e il loop riporta un rifiuto pulito con un conteggio di rifiuti diverso da zero.

Il contatore di token è volutamente una stupida euristica `len(text) // 4`. Il punto di questa lezione è l'impianto dei gate, non il tokenizer. In produzione inserisci un tokenizer vero.

## Perché l'ordine della catena conta

Un deny costa meno di un allow. `WhitelistGate` gira con una ricerca hash $O(1)$. `RegexGate` gira in $O(\text{pattern} \cdot \text{argv})$. `RecencyGate` legge una piccola fetta del message store. `BudgetGate` legge l'intero ledger. Li ordini per costo crescente, così una chiamata negata fa short-circuit prima di fare il lavoro costoso.

Li ordini anche per raggio d'azione. La whitelist è l'affermazione più forte: questo strumento non è nel contratto. Il gate regex viene dopo: questo argomento non è nel contratto. La recency viene ancora dopo: l'harness se ne preoccupa ancora, ma la chiamata è strutturalmente legale. Il budget è ultimo perché, per definizione, scatta solo quando tutto il resto è passato.

## Come si compone con il resto del Track A

Le lezioni precedenti ti hanno dato il loop, il registro degli strumenti, il message store, il prompt builder e il model router. Questa lezione aggiunge il livello tra il modello e gli strumenti. La lezione 26 include la sandbox a cui il dispatcher passa la chiamata quando la catena di gate dice ALLOW. La lezione 27 include l'eval harness che registra i conteggi di rifiuto come segnale di qualità. La lezione 28 collega le decisioni dei gate agli span OpenTelemetry. La lezione 29 cuce il tutto in un agent di coding funzionante.

## Eseguirlo

```bash
cd phases/19-capstone-projects/25-verification-gates-observation-budget
python3 code/main.py
npx tsx code/main.ts
python3 -m pytest code/tests/ -v
```

La demo stampa una trace turno per turno che include ogni decisione dei gate ed esce con zero. I test coprono il ledger, ogni gate in isolamento, lo short-circuit della catena e il loop sintetico end-to-end.
