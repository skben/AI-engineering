# Economie di agent, incentivi in token, reputazione

> Gli agent autonomi a lungo orizzonte (la curva di lavoro di METR da 1 a 8 ore) hanno bisogno di agency economica. Lo **stack a 5 livelli** emergente è: **DePIN** (calcolo fisico) → **Identity** (DID W3C + capitale di reputazione) → **Cognition** (RAG + MCP) → **Settlement** (account abstraction) → **Governance** (Agentic DAO). Le reti di incentivi per agent in produzione includono **Bittensor** (le subnet TAO ricompensano modelli specifici per task), **Fetch.ai / ASI Alliance** (LLM ASI-1 Mini + token FET) e **Gonka** (PoW basato su transformer che riassegna il calcolo a task di AI produttivi). Lavori accademici: il LaMAS decentralizzato di AAMAS 2025 usa l'**attribuzione del credito con valore di Shapley** per ricompensare in modo equo gli agent che contribuiscono; "Mechanism design for large language models" di Google Research propone **aste di token** con pagamento a secondo prezzo sotto aggregazione monotona. Questa lezione costruisce un marketplace di agent minimale, applica l'attribuzione del credito con valore di Shapley a una pipeline multi-agent ed esegue un'asta di token a secondo prezzo, così che gli strumenti di teoria dei giochi diventino concreti.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 16 (Negotiation and Bargaining), Phase 16 · 09 (Parallel Swarm Networks)
**Time:** ~75 minutes

## Problema

I sistemi multi-agent si complicano quando gli agent producono valore insieme ma vanno ricompensati individualmente. I meccanismi classici (divisione in parti uguali, l'ultimo contributore prende tutto) sono iniqui o manipolabili. La ricompensa basata su coalizioni tramite i valori di Shapley è equa per costruzione ma costosa da calcolare. La letteratura del 2025-2026 spinge approssimazioni utili: campionamento di Shapley, aste con aggregazione monotona e reputazione on-chain che si accumula da contributi confermati.

Oltre all'attribuzione del credito, il settore si è rivolto ad agent economici veri e propri: Bittensor TAO ricompensa il calcolo di mining per fare il fine-tuning di modelli specifici per subnet, Fetch.ai/ASI ricompensa l'uso dell'LLM ASI-1 Mini con token FET, Gonka riassegna il proof-of-work dei transformer a task di AI produttivi. Gli agent che transano in autonomia esistono oggi; la domanda è come allineare gli incentivi.

Questa lezione tratta le economie di agent come una specifica famiglia di problemi (attribuzione del credito, mechanism design e reputazione) e costruisce ciascuna con la matematica minima, perché le idee restino impresse.

## Concetto

### Lo stack a 5 livelli dell'economia di agent

1. **DePIN (calcolo fisico).** Infrastruttura decentralizzata che affitta GPU, storage, banda. Subnet Bittensor, Render Network, Akash. Non è specifica per gli agent; gli agent la usano.
2. **Identity.** Gli identificatori decentralizzati W3C (DID) danno a ogni agent un ID durevole indipendente da qualsiasi piattaforma. La reputazione si accumula sul DID. L'Agent Network Protocol (ANP) usa il DID come livello di discovery.
3. **Cognition.** Il ciclo di ragionamento dell'agent: LLM + RAG + MCP. È ciò che costruiscono le altre fasi.
4. **Settlement.** L'account abstraction (ERC-4337) permette agli agent di pagare il gas dai propri saldi senza detenere ETH. Gli agent possono pagare servizi, altri agent o calcolo.
5. **Governance.** Le Agentic DAO: strutture di governance in cui votano sulle modifiche al protocollo sia gli umani *sia* gli agent, con un potere di voto legato alla reputazione.

Non ogni sistema di produzione usa tutti e cinque. Bittensor usa 1, 2, in parte 3, in parte 4, nessuno del 5. Gli agent OpenAI non usano nulla tranne il 3. Lo stack è una mappa di riferimento, non un requisito.

### Bittensor, Fetch.ai, Gonka: cosa gira

**Bittensor (TAO).** Le subnet sono task specializzati (language modeling, generazione di immagini, previsione). I miner inviano output dei modelli. I validator li classificano; il punteggio pesato per stake distribuisce le ricompense TAO. Ogni subnet ha la propria valutazione. La lezione economica: paga la qualità dell'output specifico del task, non il calcolo usato.

**Fetch.ai / ASI Alliance.** L'LLM ASI-1 Mini gira sulla rete di Fetch.ai; gli utenti pagano token FET per l'inferenza. La narrativa degli agent-come-pari qui è più forte: un agent su Fetch può chiamarne un altro per un task e pagare in FET.

**Gonka.** Proof-of-work con transformer: il "lavoro" sono i forward pass di un transformer. I miner guadagnano eseguendo task di inferenza con output corretti noti (dai dati di addestramento). PoW produttivo in termini di risorse invece del PoW basato su hash.

Tutti e tre sono di livello produzione ad aprile 2026. La distribuzione dei payoff differisce. Bittensor ricompensa la qualità relativa ai validator della subnet; Fetch ricompensa l'utilità misurata dagli utenti paganti; Gonka ricompensa il lavoro di inferenza verificabile.

### Attribuzione del credito con valore di Shapley

Tre agent collaborano a un task. L'output ottiene 0.8. Chi ha contribuito con cosa?

Valore di Shapley: l'unica allocazione del credito che soddisfa quattro assiomi (efficienza, simmetria, linearità, null). Per l'agent `i`:

```
shapley(i) = (1/N!) * sum over all orderings O of (v(S_i_O ∪ {i}) - v(S_i_O))
```

dove `S_i_O` è l'insieme degli agent prima di `i` nell'ordinamento `O`. In pratica: enumera tutte le permutazioni, registra il contributo marginale di ogni agent in ogni permutazione, fai la media.

Per N=3 agent ci sono 6 permutazioni. Per N=10, 3.6M, quindi in pratica campioni gli ordinamenti invece di enumerarli.

### Asta a secondo prezzo per l'aggregazione

Google Research ("Mechanism design for large language models") propone aste di token a secondo prezzo per aggregare gli output degli LLM. Impostazione: N agent propongono ciascuno un completamento; ognuno ha un valore privato per essere selezionato. Il banditore sceglie la proposta di valore più alto e paga il *secondo* valore più alto. Sotto aggregazione monotona (il valore dipende da quale proposta viene scelta, non da quante offerte sono state fatte), il meccanismo è truthful: gli agent offrono il proprio vero valore.

Perché conta per i sistemi LLM: puoi esternalizzare task di completamento a più agent con prezzi diversi; l'asta sceglie il migliore e paga in modo equo, e gli agent non hanno incentivo a dichiarare il falso.

### Capitale di reputazione

Un punteggio di reputazione legato al DID si accumula dai contributi confermati. Una semplice regola di aggiornamento:

```math
\text{rep}(i, t+1) = \alpha \cdot \text{rep}(i, t) + (1 - \alpha) \cdot \text{contribution\_quality}(i, t)
```

Con un fattore di decadimento `alpha` vicino a 1. La reputazione:

- È economica da leggere per le decisioni di routing ("manda i task difficili agli agent con alta reputazione").
- È costosa da falsificare (si accumula nel tempo, legata al DID).
- Può essere ridotta (slashing): i contributi che falliscono la verifica sottraggono.

### LaMAS decentralizzato di AAMAS 2025

La proposta LaMAS (AAMAS 2025) combina: identità DID, attribuzione del credito con valore di Shapley e un semplice meccanismo d'asta. L'affermazione chiave: decentralizzare il passo di attribuzione del credito rende il sistema verificabile e immune a manipolazioni da singolo punto.

### Dove l'economia crolla

- **Manipolazione dell'oracolo dei prezzi.** Se la funzione di credito può essere aggirata, gli agent la aggireranno. Ogni meccanismo richiede un test avversario.
- **Attacchi Sybil.** Un operatore avvia N agent finti per gonfiare il proprio contributo. I DID lo rallentano ma non lo fermano; la mitigazione è il costo di falsificazione della reputazione.
- **Costo di verifica.** L'attribuzione del credito è equa quanto il verificatore. Se la verifica è economica (un LLM piccolo), può essere aggirata; se è costosa (un panel umano), il sistema non scala.
- **Ombra normativa.** Le economie di agent si intrecciano con la regolamentazione finanziaria. Bittensor, Fetch e Gonka operano tutti in zone grigie legali in alcune giurisdizioni al 2026.

### Quando le economie di agent hanno senso

- **Reti aperte con operatori eterogenei.** Nessun singolo team controlla tutti gli agent.
- **Output verificabili.** Senza verifica, l'attribuzione del credito è una congettura.
- **Workflow a lungo orizzonte.** I task one-shot non traggono beneficio dall'accumulo di reputazione.
- **I pagamenti tokenizzati sono legalmente praticabili** nella tua giurisdizione.

Nei sistemi aziendali chiusi, l'economia lascia il posto a un'allocazione più semplice (i manager assegnano il lavoro, le metriche sono interne). La letteratura economica si applica soprattutto alle reti aperte.

```figure
swarm-auction
```

## Costruiscilo

`code/main.py` implementa:

- `shapley(value_fn, agents)`: calcolo esatto di Shapley per enumerazione, per N piccolo.
- `second_price_auction(bids)`: meccanismo truthful; il vincitore paga il secondo prezzo più alto.
- `Reputation`: reputazione legata al DID con decadimento esponenziale e slashing.
- Demo 1: tre agent collaborano, Shapley esatto attribuisce il credito.
- Demo 2: cinque agent fanno offerte per uno slot di task; l'asta a secondo prezzo sceglie vincitore + pagamento.
- Demo 3: 100 round di assegnazione di task ad agent con reputazione eterogenea; il routing pesato per reputazione batte quello casuale.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

Output atteso: i valori di Shapley per ogni agent; il risultato dell'asta che mostra l'equilibrio di offerta truthful; il routing pesato per reputazione che mostra un guadagno di qualità del 10-20% rispetto al casuale dopo il warmup.

## Usalo

`outputs/skill-economy-designer.md` progetta un'economia di agent minimale: scelta del livello di identità, meccanismo di attribuzione del credito, meccanismo di pagamento, regola di reputazione.

## Mettilo in produzione

Gestire un'economia di agent nel 2026:

- **Parti dalla reputazione, non dai token.** La reputazione è economica da implementare e preziosa da sola; i token aggiungono complessità legale ed economica.
- **Verifica prima di ricompensare.** Non distribuire mai credito senza un passo di verifica indipendente. La qualità autodichiarata alimenta i giochi Sybil.
- **Shapley campionato, non Shapley esatto.** Campiona 100-1000 ordinamenti; l'enumerazione esatta non scala.
- **Limita il fattore di decadimento e imposta un floor sulla reputazione.** Un decadimento illimitato cancella i contributori legittimi; un decadimento troppo lento premia agent obsoleti con alta reputazione.
- **Verifica i meccanismi in modo avversario.** Esegui scenari di red team prima di aprire la rete. Ogni meccanismo ha una sua teoria dei giochi; vuoi trovare i buchi, non gli attaccanti.

## Esercizi

1. Esegui `code/main.py`. Conferma che i valori di Shapley sommano al valore totale (assioma di efficienza). Cambia la funzione di valore; le allocazioni di Shapley cambiano nella direzione attesa?
2. Implementa il *campionamento* di Shapley (Monte Carlo su K ordinamenti). Come influisce K sull'accuratezza dell'approssimazione? Confronta con l'esatto per N=4.
3. Implementa un passo di formazione di coalizioni prima dell'asta: gli agent possono unirsi in team e fare offerte come unità. Quali coalizioni si formano? L'esito è migliore in senso di Pareto rispetto alle offerte individuali?
4. Leggi il post di Google Research sul mechanism design. Individua un'ipotesi che, se violata, rompe la truthfulness. Che aspetto ha questa modalità di fallimento in un contesto LLM?
5. Leggi il paper LaMAS decentralizzato di AAMAS 2025. Implementa il loro passo di Shapley su 10 agent con un task sintetico. Quanto impiega il calcolo esatto? Quanto si avvicina il campionamento con 100 estrazioni?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| DePIN | "Infrastruttura fisica decentralizzata" | Calcolo/storage/banda incentivati con token. Bittensor, Akash, Render. |
| DID | "Decentralized identifier" | Specifica W3C per ID portabili. La reputazione dell'agent si lega al DID, non a una piattaforma. |
| ERC-4337 | "Account abstraction" | Account-contratto che possono sponsorizzare il gas, abilitando i pagamenti degli agent. |
| Shapley value | "Attribuzione equa del credito" | Allocazione unica che soddisfa efficienza, simmetria, linearità, null. |
| Second-price auction | "Asta di Vickrey" | Meccanismo truthful: il vincitore paga la seconda offerta più alta. Compatibile con l'aggregazione monotona. |
| Reputation capital | "Punteggio di qualità accumulato" | Punteggio legato al DID dai contributi confermati; decade nel tempo. |
| Agentic DAO | "Agent + umani governano" | DAO con agent votanti di prima classe, potere di voto legato alla reputazione. |
| TAO / FET / GPU credits | "Denominazioni dei token" | Bittensor TAO, Fetch.ai FET, vari token DePIN. |

## Letture consigliate

- [The Agent Economy](https://arxiv.org/abs/2602.14219) — survey del 2026 sullo stack a 5 livelli dell'economia di agent
- [Google Research — Mechanism design for large language models](https://research.google/blog/mechanism-design-for-large-language-models/) — aste di token con aggregazione monotona
- [AAMAS 2025 — decentralized LaMAS](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2896.pdf) — attribuzione del credito con valore di Shapley
- [Bittensor TAO documentation](https://docs.bittensor.com/) — struttura delle subnet e distribuzione delle ricompense
- [Fetch.ai / ASI Alliance](https://fetch.ai/) — LLM ASI-1 Mini e token FET
- [W3C Decentralized Identifiers (DIDs) spec](https://www.w3.org/TR/did-core/) — fondamenta dell'identità
