# Modalità di guasto: MAST, groupthink, monocultura, errori a cascata

> La tassonomia di riferimento per il 2026 è **MAST** (Cemri et al., NeurIPS 2025, arXiv:2503.13657), ricavata da 1642 trace di esecuzione di 7 MAS open source allo stato dell'arte, che mostrano un **tasso di fallimento del 41–86.7%**. Tre categorie radice: **Problemi di specifica** (41.77%), cioè ambiguità dei ruoli e definizioni poco chiare dei compiti; **Guasti di coordinamento** (36.94%), cioè comunicazioni interrotte e stato desincronizzato; **Lacune di verifica** (21.30%), cioè validazione assente e controlli di qualità mancanti. La famiglia **Groupthink** (arXiv:2508.05687) aggiunge: collasso da monocultura (stesso modello di base, quindi guasti correlati), conformity bias (gli agent si rinforzano a vicenda gli errori), theory of mind carente, dinamiche a motivazioni miste, guasti di affidabilità a cascata. Esempio di cascata: le retry storm, in cui il fallimento di un pagamento fa ritentare gli ordini, che fanno ritentare l'inventario, che sovraccarica il servizio di inventario (carico 10x in pochi secondi: servono circuit breaker). Memory poisoning: l'allucinazione di un agent entra nella memoria condivisa, gli agent a valle la trattano come un fatto; l'accuratezza decade gradualmente e la diagnosi della causa radice diventa penosa. **STRATUS** (NeurIPS 2025) riporta un miglioramento di 1.5x nel successo delle mitigazioni grazie ad agent specializzati in rilevamento / diagnosi / validazione. In questa lezione tratti le modalità di guasto come obiettivi di ingegneria di prima classe.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 13 (Shared Memory), Phase 16 · 14 (Consensus and BFT), Phase 16 · 15 (Voting and Debate Topology)
**Time:** ~75 minutes

## Problema

I sistemi multi-agent falliscono nel 41-86.7% dei casi su compiti reali (Cemri et al. 2025 lo hanno misurato su 7 MAS open source). Non si risolve con "basta aggiungere più agent". I fallimenti hanno cause strutturali. La tassonomia MAST ti dà le categorie. Questa lezione associa a ogni categoria un pattern concreto di rilevamento, diagnosi e mitigazione, così che i numeri smettano di sembrare arbitrari.

La pratica di produzione del 2026 è trattare le modalità di guasto come input di design. La tua architettura non è "abbastanza buona" finché non riesci a indicare ogni categoria MAST e a nominare la mitigazione che hai messo in campo.

## Concetto

### Le categorie MAST

**Problemi di specifica (41.77% dei fallimenti).** Il compito dell'agent non era definito abbastanza nel dettaglio. Esempi:

- Ambiguità dei ruoli: due agent pensano entrambi di essere il revisore.
- Compito sotto-specificato: "riassumi questo" quando l'utente voleva un taglio preciso.
- Criteri di successo impliciti: l'agent non sa dire se ha avuto successo.

Mitigazioni:
- Scrivi contratti di ruolo espliciti. Il prompt di ogni agent dichiara cosa fa *e cosa non fa*.
- Test di accettazione per ogni compito. Prima che l'agent parta, definisci "fatto significa X".
- Controllo pre-flight della specifica: un agent separato rivede la definizione del compito prima dell'invio.

**Guasti di coordinamento (36.94%).** Interruzioni di comunicazione o di stato.

Esempi:
- Due agent aggiornano lo stato condiviso senza sincronizzarsi.
- Un messaggio si perde tra gli agent (guasto della coda, timeout).
- Deriva dello stato: l'agent A pensa che il compito sia finito; l'agent B sta ancora eseguendo.

Mitigazioni:
- Stato condiviso versionato con concorrenza ottimistica.
- Conferma esplicita per i messaggi critici (ritenta finché non c'è l'ack).
- Checkpoint periodici di sincronizzazione dello stato; rileva presto la deriva.

**Lacune di verifica (21.30%).** Nessun controllo indipendente sugli output.

Esempi:
- Un agent dichiara successo; nessuno verifica.
- Una catena di agent in cui ciascuno si fida dell'output del precedente.
- Copertura dei test assente sul comportamento emergente della composizione.

Mitigazioni:
- Agent verificatore indipendente (Lezione 13). Sola lettura, accesso indipendente alle fonti.
- Contratto di handoff esplicito: "l'output di A deve superare il checker C prima che parta B".
- Registrazione degli esiti per l'analisi a posteriori.

### La famiglia Groupthink (arXiv:2508.05687)

Cinque guasti collegati che si presentano quando gli agent si omogeneizzano o si imitano a vicenda:

**Collasso da monocultura.** Stesso modello di base o stessi dati di addestramento, quindi errori correlati. Quando tre agent condividono un LLM, condividono le sue allucinazioni.

**Conformity bias.** Gli agent si spostano verso il pari più rumoroso o più sicuro di sé, anche quando ha torto.

**ToM carente.** Gli agent non riescono a modellare le credenze degli altri; il coordinamento si sgretola (Lezione 18).

**Dinamiche a motivazioni miste.** Agent con incentivi solo in parte allineati scivolano verso il compromesso di mezzo, che non soddisfa nessuno.

**Guasti di affidabilità a cascata.** Il pattern di errore di un componente innesca pattern di errore nei componenti che ne dipendono.

### Esempio di cascata: la retry storm

Un classico pattern di incidente del 2026:

```
payment service fails 10% of requests
   ↓
order agent retries payment (exponential backoff but naive)
   ↓
each retry is a new order-inventory check
   ↓
inventory service sees 2x normal load
   ↓
inventory service starts timing out
   ↓
every order retries inventory check
   ↓
inventory service sees 10x normal load
   ↓
cluster goes down
```

La soluzione è classica: i **circuit breaker**. Quando il tasso di errore a valle supera una soglia, si va in corto circuito con risultati in cache o di default. In più, budget di retry limitati per ogni richiesta.

I circuit breaker sono una delle poche mitigazioni dei guasti multi-agent che prendi direttamente dai sistemi distribuiti senza modificarla.

### Memory poisoning (riletto)

Dalla Lezione 13: l'allucinazione di un agent diventa un fatto della memoria condivisa; gli agent a valle ragionano sul fatto avvelenato. In termini MAST, è una lacuna di verifica a livello della memoria condivisa.

Il sintomo è un decadimento graduale dell'accuratezza. Non hai un crash; hai una deriva lenta, difficile da ricondurre alla causa radice.

Mitigazione: log append-only, provenienza, verificatore non scrivibile. Già trattata nella Lezione 13.

### STRATUS: agent specializzati nel rilevamento dei guasti

STRATUS (NeurIPS 2025) riporta un miglioramento di 1.5x nel successo delle mitigazioni quando metti in campo:

- **Agent di rilevamento.** Osserva i pattern di sintomi (forte disaccordo, picchi di retry, deriva dell'accuratezza).
- **Agent di diagnosi.** Dati i sintomi, deduce la causa radice più probabile dalla tassonomia MAST.
- **Agent di validazione.** Dopo l'applicazione di una mitigazione, controlla che i sintomi spariscano.

È la risposta agli incidenti in stile SRE applicata ai sistemi di agent. Tutti e tre i ruoli possono essere agent LLM con prompt specializzati.

### L'audit delle modalità di guasto

Una buona pratica del 2026 è un audit trimestrale (e a ogni release importante) delle modalità di guasto:

1. **Campione di trace.** Raccogli ~1000 trace di esecuzione reali.
2. **Categorizza.** Per i fallimenti di ogni trace, associa le categorie MAST + Groupthink.
3. **Calcola il tasso di fallimento per categoria.** Quali categorie dominano nel tuo sistema?
4. **Ordina le mitigazioni.** Quale correzione eliminerebbe più fallimenti?
5. **Scegli 2-3 mitigazioni.** Implementale; rifai l'audit il trimestre successivo.

La disciplina conta più delle scelte specifiche. Senza audit, i fallimenti si confondono nel rumore e non vengono mai affrontati in modo sistematico.

### Quando i sistemi falliscono in silenzio

La categoria di guasto più pericolosa è il fallimento silenzioso di correttezza. Un sistema che fallisce in modo rumoroso (crash, eccezione, alert) si può monitorare. Un sistema che produce output plausibili ma sbagliati non si rileva con i log delle eccezioni. Per questo le lacune di verifica sono la categoria più costosa per singolo guasto, anche se sono solo il 21.30% per numero.

Investi in:
- Revisione umana a campione.
- Test di regressione su dataset golden.
- Controlli incrociati tra agent sugli output importanti.

### Guasto rapido contro guasto lento

Alcuni guasti sono immediati, altri sono lenti. I guasti immediati (timeout, schema non corrispondente, errore di autenticazione) sono economici da rilevare. I guasti lenti (memory poisoning, deriva da monocultura, ambiguità dei ruoli) sono costosi da rilevare e prevenire.

La mossa di ingegneria del 2026: strumenta dei proxy dei guasti lenti, così da cogliere la deriva prima che diventi un errore visibile. Tasso di accordo, tasso di retry, distribuzione della lunghezza degli output e distanza di edit tra versioni consecutive dell'agent sono tutti proxy utili.

```figure
a5-retry-cascade
```

## Costruiscilo

`code/main.py` implementa:

- `FailureTaxonomy` — categorizza gli incidenti simulati nelle categorie MAST + Groupthink.
- `CircuitBreaker` — pattern classico; si apre quando il tasso di errore supera la soglia.
- `RetryStormSimulator` — mostra il guasto a cascata; attiva e disattiva il circuit breaker.
- `DetectionAgent` — riconoscitore di sintomi scriptato in stile STRATUS.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso:
- retry storm senza circuit breaker: gli errori dell'inventario esplodono (simulato).
- con circuit breaker: si resta alla soglia; vengono servite risposte in modalità degradata.
- l'agent di rilevamento segnala il pattern e nomina la categoria MAST.

## Usalo

`outputs/skill-mast-auditor.md` esegue un audit delle modalità di guasto in stile MAST su un sistema multi-agent. Trace → categorizzazione → classifica delle mitigazioni.

## Mettilo in produzione

Disciplina sulle modalità di guasto in produzione:

- **Audit MAST ogni trimestre.** Non annuale. Le categorie cambiano man mano che il sistema cresce.
- **Circuit breaker ovunque.** Su ogni chiamata in uscita verso qualsiasi servizio da cui dipendi. Soglia di apertura di default al 5-10% di tasso di errore.
- **Dataset golden.** Piccoli, di alta qualità, verificati a mano. Fai test di regressione settimanali su di essi.
- **Trio STRATUS.** Agent di rilevamento + diagnosi + validazione che monitorano la produzione. Parti solo con l'agent di rilevamento; aggiungi la diagnosi quando i sintomi sono rumorosi.
- **Budget di fallimento.** SLO esplicito per il tasso di fallimento per categoria. Superare il budget fa partire una discussione su fermare le release.

## Esercizi

1. Esegui `code/main.py`. Conferma che il circuit breaker limita la retry storm. Varia la soglia di fallimento e osserva il compromesso.
2. Implementa un **proxy di guasto lento**: il tasso di accordo tra 3 agent paralleli. Quando cala di colpo, fai scattare un alert. Simula una deriva da monocultura correlando gradualmente gli output degli agent.
3. Leggi Cemri et al. (arXiv:2503.13657). Scegli uno dei loro 7 sistemi MAS e mappane le prime 3 categorie di fallimento. Come si confrontano con ciò che prevede MAST?
4. Leggi il paper sul Groupthink (arXiv:2508.05687). Individua quale dei cinque pattern è il più difficile da rilevare in produzione. Proponi una metrica proxy.
5. Progetta un trio rilevamento-diagnosi-validazione in stile STRATUS per un sistema multi-agent specifico che conosci. Quali sintomi osserva il rilevamento? Quali mitigazioni raccomanda la diagnosi? Come conferma la validazione che funzionano?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| MAST | "La tassonomia del 2026" | Cemri 2025; 3 categorie radice + 14 sottotipi di fallimenti. |
| Specification Problem | "Ambiguità dei ruoli" | Compito o ruolo definito in modo insufficiente; gli agent non sanno cosa fare. |
| Coordination Failure | "Deriva dello stato" | Interruzione di comunicazione o sincronizzazione tra agent. |
| Verification Gap | "Nessuno ha controllato" | Output accettati senza validazione indipendente. |
| Groupthink family | "Guasti da omogeneità" | Monocultura, conformismo, ToM carente, motivazioni miste, cascata. |
| Monoculture collapse | "Stesso modello, stesse allucinazioni" | Errori correlati da modello di base o dati di addestramento condivisi. |
| Retry storm | "Amplificazione a cascata degli errori" | Un guasto innesca retry che amplificano il carico a valle. |
| Circuit breaker | "Fallisci subito in base al tasso di errore" | Si apre quando il tasso di errore supera la soglia; corto circuito con un valore di default. |
| STRATUS | "Trio per la risposta agli incidenti" | Agent di rilevamento + diagnosi + validazione. Successo delle mitigazioni 1.5x. |
| Memory poisoning | "Le allucinazioni si propagano" | Fatto della memoria condivisa contaminato; gli agent a valle ragionano sul veleno. |

## Letture consigliate

- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — tassonomia MAST, NeurIPS 2025
- [Groupthink failures in multi-agent LLMs](https://arxiv.org/abs/2508.05687) — monocultura, conformismo e la tassonomia a cinque famiglie
- [STRATUS — specialized agents for MAS incident response](https://neurips.cc/) — voce degli atti NeurIPS 2025 (rilevamento + diagnosi + validazione)
- [Release It! — stability patterns (Nygard)](https://pragprog.com/titles/mnee2/release-it-second-edition/) — il riferimento canonico sui circuit breaker
- [Anthropic — Multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — note sulle modalità di guasto in produzione
