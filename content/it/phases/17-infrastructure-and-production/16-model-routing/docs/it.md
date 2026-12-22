# Model routing come primitiva per ridurre i costi

> Un broker dinamico valuta ogni richiesta (tipo di task, lunghezza in token, similarità degli embedding, confidenza) e manda le query semplici a un modello economico, passando quelle complesse a un modello frontier. Si chiama anche model cascading. I casi di studio in produzione mostrano riduzioni dei costi del 20-60% a parità di qualità in deployment negli USA, nel Regno Unito e nell'UE; un miglioramento del 30% dell'efficienza del routing su un SaaS ad alto volume si traduce in risparmi annuali a sei cifre. Il contesto del 2026 è che i prezzi dell'inferenza LLM a livello di capacità fisso sono scesi di circa 10x all'anno (stima LLMflation di a16z); al livello GPT-4 il calo è più lento, da $20/M a ~$0.40/M (circa 50x) tra fine 2022 e 2026. La maggior parte del calo viene da stack di serving migliori (Phase 17 · 04-09), non dall'hardware. Il routing è il modo per convertire quel calo di prezzo in margine senza regressioni di prodotto. La modalità di fallimento è la deriva verso il modello economico: la route manda il 40% a un modello più debole, la qualità sui task di ragionamento cala del 3-5% e nessuno se ne accorge per un trimestre. Controlla le route con metriche di qualità online, non solo con set di eval offline.

**Type:** Learn
**Languages:** Python (stdlib, toy cascading router simulator)
**Prerequisites:** Phase 17 · 01 (Managed LLM Platforms), Phase 17 · 19 (AI Gateways)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Spiegare il model cascading: prima il modello economico con controllo di confidenza, escalation se la confidenza è bassa.
- Elencare i quattro segnali di routing (classificazione del task, lunghezza del prompt, similarità degli embedding con un set di casi difficili noti, auto-confidenza dal primo passaggio).
- Calcolare il costo medio ponderato atteso per una data ripartizione del routing e una data tolleranza di perdita di qualità.
- Nominare la metrica di monitoraggio della deriva (quality gate online) che intercetta lo scivolamento verso il modello economico.

## Il problema

Il tuo servizio costa $80k/mese su GPT-5. Le analytics mostrano che il 70% delle query è semplice: "che ore sono a Parigi?" "riformula questa frase." Un modello di classe Haiku le gestisce perfettamente al 3% del costo. Il 30% richiede il ragionamento di GPT-5: coding, matematica, pianificazione in più passaggi.

Se mandi il 70% al modello economico e il 30% a quello costoso, la bolletta scende di ~65% con la stessa qualità di prodotto. Questo è il routing. Il trucco è costruire il broker senza far regredire la qualità.

## Il concetto

### Quattro segnali di routing

1. **Classificazione del task**: semplice/complesso/codegen/matematica/chat. Può essere un classificatore basato su regole, un piccolo LLM (classe Haiku a $0.25/M) o la similarità degli embedding con bucket etichettati. Output: route = economica / bilanciata / frontier.

2. **Lunghezza del prompt**: i prompt >4K token spesso richiedono un frontier per la coerenza. I prompt <500 token di solito no.

3. **Similarità degli embedding con un set di casi difficili noti**: se la query è vicina (coseno > 0.88) a un bucket di casi difficili noti, passa direttamente al frontier.

4. **Auto-confidenza dal primo passaggio**: invia al modello economico; se i log-prob del modello mostrano bassa confidenza OPPURE rifiuta OPPURE produce un linguaggio vago, riprova sul frontier. Aggiunge latenza P95 su ~10% del traffico ma fa risparmiare più del 50% sull'altro 90%.

### Tre pattern

**Pre-route** (classificatore all'inizio): ~5-10ms di latenza aggiunta; il più veloce in assoluto.

**Cascade** (prima l'economico, escalation se la confidenza è bassa): ~1.2x di latenza mediana (esecuzione economica più verifica), ~2x sulle richieste con escalation. Il miglior limite inferiore di qualità.

**Ensemble route** (esegui in parallelo economico e frontier su un campione, scelta tramite reward model): qualità massima, costo massimo; usalo solo per A/B critici.

### Implementazione

I gateway AI (Phase 17 · 19) espongono il routing. LiteLLM ha una configurazione `router` con fallback e routing per costo. Portkey ha guard + routing. Kong AI Gateway ha un routing basato su plugin. Il marketplace di modelli di OpenRouter espone un'API di raccomandazione.

Open source: RouteLLM (LMSYS), Prompt Mule. Commerciale: Not Diamond.

### La curva dei prezzi 2026

| Classe di modello | Fine 2022 | 2026 | Variazione |
|-------------|-----------|------|--------|
| Qualità livello GPT-4 | ~$20/M | ~$0.40/M | 50x più economico |
| Frontier (GPT-5, Claude 4) | — | ~$3-10/M | nuova fascia |

La maggior parte del miglioramento è efficienza di serving: le lezioni centrali della Phase 17 · 04-09 si sono tradotte in cali di costo lato provider. Il routing ti permette di catturare questi guadagni a livello di app, invece di aspettare che tutti i tuoi utenti migrino alla fascia economica.

### La deriva è il vero rischio

La tua route manda il 40% al modello economico. Nel corso di sei mesi la distribuzione dei task cambia (gli utenti diventano più esperti, fanno domande più lunghe). Il router non se ne accorge perché il suo classificatore è stato addestrato sui dati del Q1. La qualità cala in silenzio. Nessuno si lamenta abbastanza forte. Lo scopri in un benchmark dei concorrenti che hai perso.

Controlla le route con metriche di qualità online:

- Pollice su / pollice giù degli utenti per route.
- LLM-judge automatico su un campione escluso (5%) per route.
- Tasso di escalation: se la cascade passa a un modello superiore in >30% dei casi, il modello economico viene instradato troppo.
- Tasso di rifiuto per route.

### Numeri da ricordare

- Risparmi del routing nel 2026 a parità di qualità: 20-60% nei casi di studio.
- Calo del prezzo degli LLM a livello di capacità fisso: ~10x all'anno (stima LLMflation di a16z); circa 50x in totale al livello GPT-4 dal 2022 al 2026.
- Livello GPT-4, 2022 vs 2026: ~$20/M → ~$0.40/M.
- Impatto sulla latenza della cascade: ~1.2x mediana, ~2x con escalation (~10% del traffico).

```figure
model-cascade-router
```

## Usalo

`code/main.py` simula pre-route, cascade ed ensemble su un carico di lavoro misto. Riporta costo medio ponderato, perdita di qualità e tasso di escalation.

## Mettilo in produzione

Questa lezione produce `outputs/skill-router-plan.md`. Dati il carico di lavoro e il budget di qualità, sceglie un pattern di routing e i segnali.

## Esercizi

1. Esegui `code/main.py`. A quale soglia di accuratezza la cascade batte il pre-route?
2. La tua base utenti è per il 30% enterprise (query complesse) e per il 70% free tier (semplici). Progetta la ripartizione del routing. Quale metrica online la controlla?
3. Una route fa calare la qualità del 2% ma fa risparmiare il 40%. Si mette in produzione? Dipende dal prodotto: argomenta entrambe le posizioni.
4. Implementa un controllo di confidenza usando i logprobs delle API OpenAI / Anthropic. Da quale soglia parti?
5. Nell'arco di sei mesi il tasso di escalation sale dall'8% al 22%. Diagnostica tre cause e la correzione per ciascuna.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Model routing | "cost broker" | Scelta dinamica del modello per ogni richiesta |
| Model cascade | "cheap-first escalate" | Esegui l'economico, passa al frontier se la confidenza è bassa |
| Pre-route | "classify first" | Classificatore all'inizio; nessuna riesecuzione |
| Ensemble route | "parallel pick" | Ne esegui più d'uno, il reward model sceglie il migliore |
| Escalation rate | "uprouted %" | Frazione di richieste cascade che hanno fatto escalation |
| RouteLLM | "LMSYS router" | Libreria router OSS |
| Not Diamond | "commercial router" | Prodotto SaaS di model routing |
| Drift | "cheap creep" | Cambio di distribuzione senza che il router se ne accorga |
| Online quality gate | "live check" | LLM-judge automatico che campiona il traffico live |

## Letture consigliate

- [AbhyashSuchi — Model Routing LLM 2026 Best Practices](https://web.archive.org/web/20260413143335/https://abhyashsuchi.in/model-routing-llm-2026-best-practices/)
- [Lukas Brunner — Rise of Inference Optimization 2026](https://dev.to/lukas_brunner/the-rise-of-inference-optimization-the-real-llm-infra-trend-shaping-2026-4e4o)
- [RouteLLM paper / code](https://github.com/lm-sys/RouteLLM)
- [Not Diamond — model routing](https://www.notdiamond.ai/)
- [OpenRouter](https://openrouter.ai/) — gateway multi-modello con primitive di routing.
