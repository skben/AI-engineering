# Il panorama dei coding agent autonomi (2026)

> SWE-bench Verified è passato dal 4% all'80.9% in meno di tre anni. Lo stesso Claude Sonnet 4.5 ha ottenuto il 43.2% su SWE-agent v1 e il 59.8% su Cline autonomous: l'impalcatura attorno al modello ormai conta quanto il modello stesso. OpenHands (già OpenDevin) è la piattaforma con licenza MIT più attiva e il suo ciclo CodeAct esegue azioni Python direttamente in una sandbox invece di usare chiamate a strumenti in JSON. I numeri in evidenza nascondono un problema metodologico: 161 task su 500 di SWE-bench Verified richiedono solo una modifica di 1–2 righe, e SWE-bench Pro (task da 10+ righe) si ferma al 23–59% per gli stessi modelli di frontiera.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, CodeAct vs JSON tool-call comparison)
**Prerequisites:** Phase 14 · 07 (Tool use), Phase 15 · 01 (Long-horizon agents)
**Time:** ~45 minutes

## Il problema

«Qual è il miglior coding agent» è la domanda sbagliata. La domanda giusta è: su una distribuzione di task che corrisponde al mio lavoro, con l'impalcatura che userò in produzione, quale affidabilità end-to-end ottengo?

Tra il 2022 e il 2026 il settore ha imparato che l'impalcatura (scaffolding) — lo strato di retrieval, il planner, la sandbox, il ciclo modifica-verifica, il formato del feedback — è portante. Claude Sonnet 4.5 su SWE-agent v1 ha ottenuto il 43.2% su SWE-bench Verified; lo stesso modello dentro lo scaffold autonomo di Cline ha ottenuto il 59.8%. Sono 16.6 punti assoluti di differenza, con gli stessi pesi. Il modello di base è un componente; il ciclo è il prodotto.

Il problema collegato è che la saturazione dei benchmark nasconde le regressioni. SWE-bench Verified è vicino alla saturazione, e la coda dei task facili (161 su 500 che richiedono ≤2 righe) spinge in alto i punteggi massimi. La qualità nel mondo reale si misura meglio su distribuzioni come SWE-bench Pro (modifiche da 10+ righe), dove gli stessi leader si fermano ancora al 23–59%.

## Il concetto

### SWE-bench in un paragrafo

SWE-bench (Jimenez et al.) prende issue reali di GitHub con patch di riferimento e chiede a un agent di produrre una patch che faccia passare la suite di test. SWE-bench Verified (OpenAI, 2024) è un sottoinsieme di 500 task curato da persone, da cui sono stati rimossi i task ambigui o difettosi. SWE-bench Pro è il successore più difficile: task che richiedono 10+ righe di modifica, dove gli agent di frontiera attuali si fermano al 23–59%.

### Che cosa mostra davvero la curva 2022 → 2026

- **2022**: modelli di ricerca al ~4% su SWE-bench grezzo.
- **2024**: GPT-4 + scaffolding in stile Devin al ~14%; SWE-agent al ~12%.
- **2025**: Claude 3.5/3.7 Sonnet dentro Aider e SWE-agent arrivano all'intervallo 40–55%.
- **2026**: Claude Sonnet 4.5 e i concorrenti di frontiera al 70–80%+ su SWE-bench Verified. La classifica di Epoch AI lo monitora in tempo reale.

La pendenza è venuta da tre fonti che si sommano: modelli di base migliori, scaffolding migliore (CodeAct, riflessione, cicli di verifica) e benchmark migliori (Verified che elimina il rumore).

### CodeAct contro chiamate a strumenti in JSON

OpenHands (All-Hands-AI, arXiv:2407.16741, già OpenDevin) ha fatto una scommessa architetturale precisa: invece di far emettere al modello chiamate a strumenti in JSON che un host decodifica ed esegue, il modello emette codice Python e un kernel in stile Jupyter lo esegue in una sandbox. L'agent può iterare sui file, concatenare strumenti e intercettare le proprie eccezioni dentro una sola azione.

Il compromesso:

- **Chiamate a strumenti in JSON**: ogni azione è un turno; facile da verificare; componibilità limitata; sicure per impostazione predefinita perché ogni chiamata passa per un validatore esplicito.
- **CodeAct**: una sola azione può essere un intero programma; componibile; richiede una sandbox rinforzata (OpenHands usa l'isolamento Docker); i modi di fallimento includono tutto ciò che il runtime della sandbox consente.

Entrambe le architetture sono in produzione. CodeAct domina nelle piattaforme aperte (OpenHands, smolagents). Le chiamate a strumenti in JSON restano dominanti nei servizi gestiti (Anthropic Managed Agents, OpenAI Assistants) dove è il provider a controllare l'esecutore.

### Gli scaffold nel panorama 2026

| Scaffold | Licenza | Modello di esecuzione | Proprietà notevole |
|---|---|---|---|
| OpenHands (OpenDevin) | MIT | CodeAct in Docker | Piattaforma aperta più attiva; flusso di eventi riproducibile |
| SWE-agent | MIT | Agent-Computer Interface (ACI) | Primo scaffold end-to-end per SWE-bench |
| Aider | Apache-2 | modifica via diff nel repo locale | Scaffold minimale, forte stabilità contro le regressioni |
| Cline | Apache-2 | Agent per VS Code con policy sugli strumenti | Scaffold aperto con il punteggio più alto su Sonnet 4.5 |
| Devin (Cognition) | Proprietario | VM gestita + planner | Prima categoria di prodotto «AI software engineer» |
| Claude Code | Proprietario | Modalità di permesso + routine | La lezione 10 tratta il ciclo dell'agent in dettaglio |

### Perché lo scaffolding domina

Un'esecuzione di coding è una traiettoria a lungo orizzonte (lezione 1). L'affidabilità si compone lungo i passi. Tre punti in cui lo scaffolding guadagna punti:

1. **Retrieval**: trovare i file giusti da leggere è il collo di bottiglia silenzioso. L'ACI di SWE-agent, il file-index di OpenHands e la repo-map di Aider lo affrontano tutti.
2. **Ciclo di verifica**: eseguire i test, leggere gli stack trace e riprovare vale un delta di 10+ punti su SWE-bench.
3. **Contenimento dei fallimenti**: una sandbox che fa rollback in caso di errore impedisce che i danni si accumulino. Lo stesso modello con e senza ciclo di verifica sembra due prodotti diversi.

### Saturazione dei benchmark e distribuzione reale

Gli autori di OpenHands ed Epoch AI segnalano entrambi che SWE-bench Verified ha una coda facile: 161 task su 500 richiedono solo 1–2 righe di modifica. I punteggi alti dipendono in parte da questa coda. SWE-bench Pro si limita a modifiche di 10+ righe e restituisce punteggi nell'intervallo 23–59% anche per i sistemi di frontiera. La tua distribuzione di produzione è quasi certamente più vicina a Pro che a Verified.

Implicazione per la scelta di un agent: esegui un sottoinsieme in stile Pro del tuo backlog di bug. Il punteggio che conta è quello sui task rappresentativi di ciò che rilasci.

```figure
a5-scaffold-delta
```

## Usalo

`code/main.py` confronta due scaffold di agent giocattolo su una mini-distribuzione di task fissa:

1. Uno scaffold con **chiamate a strumenti in JSON** che esegue un'azione per turno.
2. Uno scaffold **CodeAct** che può emettere un piccolo snippet Python per azione.

Entrambi usano un «modello» fittizio (regole deterministiche) così il confronto isola lo scaffold dalla qualità del modello. L'output mostra che lo scaffold CodeAct risolve più task in meno turni al prezzo di un raggio d'azione per singola azione più ampio.

## Mettilo in produzione

`outputs/skill-scaffold-audit.md` ti aiuta a verificare uno scaffold di coding agent proposto prima di adottarlo: qualità del retrieval, presenza del verificatore, isolamento della sandbox e adeguatezza del benchmark alla tua distribuzione.

## Esercizi

1. Esegui `code/main.py`. Quanti turni impiega ciascuno scaffold sullo stesso insieme di task? Qual è il raggio d'azione per singola azione di ciascuno?

2. Leggi il paper di OpenHands (arXiv:2407.16741). Il paper sostiene che CodeAct batte le chiamate a strumenti in JSON sui task complessi. Individua una modalità di fallimento che il paper riconosce e scrivi una frase su quando quella modalità prevarrebbe in produzione.

3. Scegli un task dal tuo backlog di bug che richiederebbe 10+ righe di modifica su due file. Stima la probabilità di successo end-to-end per un modello di frontiera con (a) chiamate a strumenti in JSON e (b) CodeAct. Giustifica la differenza.

4. SWE-bench Verified ha 161 task a file singolo da 1–2 righe. Costruisci un punteggio che li escluda. Come si rimescola la classifica?

5. Leggi «Introducing SWE-bench Verified» (OpenAI). Spiega la metodologia specifica usata per rimuovere i task ambigui e indica una categoria che la curatela non intercetterebbe.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| SWE-bench | «Benchmark di coding» | Issue reali di GitHub con patch di riferimento e suite di test |
| SWE-bench Verified | «Sottoinsieme ripulito» | 500 task curati da persone, con la coda facile ancora presente |
| SWE-bench Pro | «Sottoinsieme più difficile» | Modifiche da 10+ righe; la frontiera si ferma al 23–59% |
| CodeAct | «Codice come azione» | L'agent emette Python; un kernel in stile Jupyter lo esegue in una sandbox |
| Chiamata a strumento in JSON | «Function calling» | Ogni azione è un payload JSON strutturato, validato prima dell'esecuzione |
| Scaffold | «Framework per agent» | Retrieval + planner + esecutore + ciclo di verifica attorno al modello di base |
| ACI (Agent-Computer Interface) | «Il formato di SWE-agent» | Insieme di comandi pensato per l'ergonomia degli LLM, non delle shell umane |
| Ciclo di verifica | «Testa e riprova» | Eseguire i test, leggere l'output, rivedere la patch; il maggior guadagno di affidabilità non legato al modello |

## Letture consigliate

- [Jimenez et al. — SWE-bench](https://www.swebench.com/) — il benchmark originale e la sua metodologia.
- [OpenAI — Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) — come è stato costruito il sottoinsieme curato.
- [Wang et al. — OpenHands: An Open Platform for AI Software Developers](https://arxiv.org/abs/2407.16741) — architettura CodeAct e progetto del flusso di eventi.
- [Epoch AI — SWE-bench leaderboard](https://epoch.ai/benchmarks) — punteggi monitorati in tempo reale.
- [Anthropic — Measuring agent autonomy](https://www.anthropic.com/research/measuring-agent-autonomy) — inquadramento dell'affidabilità dei coding agent a lungo orizzonte.
