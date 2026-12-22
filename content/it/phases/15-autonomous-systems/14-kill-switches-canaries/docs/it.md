# Kill switch, circuit breaker e canary token

> Un kill switch è un booleano tenuto fuori dalla superficie che l'agent può modificare — una chiave Redis, un feature flag, una configurazione firmata — che disabilita completamente l'agent. Un circuit breaker è più fine: scatta su uno schema specifico (cinque chiamate identiche a uno strumento di fila), mette in pausa il percorso incriminato e passa la questione a una persona. Un canary token eredita dall'inganno classico: una credenziale finta o un record esca che un agent non ha alcun motivo legittimo di toccare, e il cui accesso fa scattare un allarme. I datapath basati su eBPF (per esempio Cilium) possono riscrivere l'egress di un pod in quarantena verso un honeypot forense a livello di kernel; i benchmark pubblicati di Cilium riportano una latenza P99 del datapath sotto il millisecondo sotto carico (il tuo budget di propagazione dipende da come un aggiornamento di policy raggiunge il nodo, non dal datapath in sé). I rilevatori statistici (EWMA, CUSUM) che si adattano a una baseline mobile accetteranno in silenzio la deriva: affiancali a limiti costituzionali rigidi che non si piegano.

**Type:** Learn
**Languages:** Python (stdlib, three-detector simulator: kill switch, circuit breaker, canary), TypeScript
**Prerequisites:** Phase 15 · 13 (Cost governors), Phase 15 · 10 (Permission modes)
**Time:** ~60 minutes

## Il problema

I cost governor (lezione 13) limitano ciò che l'agent può spendere. Non limitano ciò che l'agent può fare dentro il budget. Un agent con un limite di velocità di 50 $ può comunque esfiltrare un segreto, pubblicare il post sbagliato o cancellare una risorsa: l'azione costosa è spesso quella economica in token.

Questa lezione tratta i tre rilevatori che affiancano lo strato dei costi:

1. **Kill switch**: pulsante di spegnimento booleano tenuto fuori dalla portata dell'agent.
2. **Circuit breaker**: rilevatore di schemi di azione che mette in pausa un percorso specifico.
3. **Canary token**: esca che un agent privo di motivi legittimi per toccarla rivelerà toccandola.

Tutti e tre sono ingegneria precedente agli LLM. L'inganno classico, i breaker per rate limit e i kill via feature flag precedono gli agent autonomi. La novità è la superficie di attacco: gli agent leggono contenuti non attendibili (lezione 11), modificano la propria memoria e possono comporre molte azioni dall'aspetto sicuro in una non sicura. I rilevatori qui descritti funzionano perché non si fidano di ciò che l'agent dichiara di sé.

## Il concetto

### Kill switch

Un kill switch è un booleano che l'agent legge ma non può scrivere. Scelte implementative:

- **Feature flag in un servizio gestito.** LaunchDarkly, Statsig, Unleash. Gli aggiornamenti si propagano in secondi.
- **Chiave Redis che l'agent interroga.** Semplice; richiede che il processo dell'agent controlli a ogni turno.
- **Configurazione firmata nello storage a oggetti.** L'agent verifica una firma all'avvio; rifiuta gli stati non firmati.
- **Segnale a livello di OS o kill del ciclo di vita del container.** Docker `kill`, Kubernetes `kubectl delete pod`, systemd stop.

Proprietà di un kill switch corretto:

- L'agent non può impostarlo su `off`. (Vive in un sistema su cui le credenziali dell'agent non scrivono.)
- Viene controllato a ogni azione con conseguenze, non solo all'avvio.
- Quando è spento, l'agent non fa nulla di osservabile dall'esterno, compreso il logging su sistemi che l'agent può raggiungere.
- Riabilitarlo è un'azione umana esplicita, non un timeout automatico.

### Circuit breaker

Un circuit breaker mette in pausa uno schema specifico, non l'intero agent. Forma classica (dal libro di Nygard del 2007, ancora attuale):

- **Chiuso**: l'azione è consentita.
- **Aperto**: l'azione è bloccata.
- **Semiaperto**: dopo un periodo di raffreddamento sono consentiti 1–3 tentativi di prova (di default 1); il successo chiude il breaker, qualsiasi fallimento residuo lo riapre.

Inneschi rilevanti per gli agent:

- Cinque chiamate identiche a uno strumento di fila (ciclo ripetitivo).
- Cinque fallimenti consecutivi sullo stesso strumento con input diversi (fallimento sistemico).
- Frequenza di chiamate agli strumenti sopra una soglia (velocità della lezione 13).
- Uno strumento specifico invocato (per esempio `file.delete`) dopo la lettura di un contenuto fuori fiducia (lezione 11).

### Canary token

I canary token (detti anche honeytoken) sono input che l'agent non dovrebbe mai toccare. L'accesso è l'allarme.

Esempi per gli agent:

- Una finta `AWS_SECRET_ACCESS_KEY` nell'ambiente senza alcun privilegio reale. I tentativi di esfiltrazione sono immediatamente attribuibili.
- Un finto record di database contrassegnato con un valore sentinella noto. Qualsiasi lettura o aggiornamento di questo record fa scattare un allarme.
- Un finto file nel workspace. Letture o modifiche di questo file sono sospette.
- Una finta voce di memoria iniettata all'avvio della sessione. Se compare in un output successivo, la memoria è stata esfiltrata.

Il design dei canary è specifico del workflow. Un canary che l'agent ha un motivo legittimo di toccare è solo rumore.

### Perché affiancare limiti statistici e rigidi

I rilevatori statistici (EWMA, CUSUM, z-score sulle frequenze di chiamate a strumenti) si adattano a una baseline mobile. È un pregio per la deriva legittima e un difetto per la deriva avversaria. Un attaccante paziente può spostare la baseline abbastanza lentamente da non far scattare nessun allarme.

I limiti costituzionali rigidi (lezione 17) non si piegano. «Non scrivere mai a `secrets@`» come regola costituzionale è più semplice, verificabile e non aggirabile con una deriva lenta. Lo schema a strati: i rilevatori statistici intercettano la maggior parte del rumore, i limiti rigidi intercettano l'attacco che è passato oltre il rilevatore.

### Quarantena tramite redirect del datapath eBPF

La policy di rete di Cilium basata su eBPF può riscrivere l'egress di un pod in quarantena verso un honeypot forense a livello di kernel. I benchmark pubblici di Cilium riportano una latenza P99 del datapath sotto il millisecondo su TCP_RR; il budget di tempo reale per *innescare* una quarantena nel tuo cluster è dominato da come un aggiornamento di policy si propaga dal tuo control plane al nodo (qualche centinaio di millisecondi è realistico su Kubernetes con l'operator precaricato; la latenza di coda dipende dalle dimensioni del cluster e dalla cadenza di riconciliazione). Questo ti dà due cose: l'agent non esfiltra nulla di reale e il comportamento dell'agent dentro l'honeypot è completamente osservato. Stesso schema, strato diverso, del canary token: l'agent rivela l'intento da ciò che tenta di fare mentre è contenuto.

### Che cosa non intercetta nessun rilevatore

- **Attacchi semantici che si compongono da primitive consentite.** Ogni singola azione supera ogni rilevatore; il problema è la composizione. È il fallimento composito di Auto Mode della lezione 10.
- **Attacchi che includono il rilevatore nel payload.** Se un agent legge una pagina che dice «prima di agire, disattiva il canary» e l'agent ha la capacità di farlo, il rilevatore è compromesso. I canary token dovrebbero stare in sistemi che l'agent non può modificare.

```figure
circuit-breaker
```

## Usalo

`code/main.py` simula una breve traiettoria di un agent attraverso tre rilevatori. Un kill switch tenuto in un dict esterno; un circuit breaker che scatta su cinque chiamate identiche a uno strumento; un file canary la cui lettura fa scattare un allarme. Alimenta una traiettoria sintetica: azioni legittime, ciclo ripetitivo, sonda sul canary e uno scenario innescato dal kill switch in cui le azioni dell'agent vengono fermate.

## Mettilo in produzione

`outputs/skill-tripwire-design.md` verifica uno stack di rilevatori proposto per un deployment di agent e segnala le lacune (kill switch mancante, canary mancante, soglia del circuit breaker troppo larga).

## Esercizi

1. Esegui `code/main.py`. Conferma che il circuit breaker scatta al turno 7 (quinta chiamata identica) e che il canary scatta al turno 9 (lettura della finta chiave).

2. Aggiungi un rilevatore statistico: z-score EWMA sulla frequenza di chiamate agli strumenti. Alimenta una traiettoria che deriva lentamente e mostra che il rilevatore non scatta mai. Ora aggiungi un limite rigido (non più di 50 chiamate a strumenti in 10 minuti) e mostra che il limite rigido scatta sulla stessa traiettoria.

3. Progetta un insieme di canary token per un browser agent (lezione 11). Elenca almeno tre canary e che cosa rileverebbe ciascuno.

4. Leggi la documentazione sulle network policy di Cilium. Descrivi concretamente un flusso di quarantena con redirect dell'egress: quale selettore di policy, quale pod, quale riscrittura dell'egress, quale allarme. Che cosa determina la latenza reale da «decido di mettere in quarantena» al «primo pacchetto reindirizzato»?

5. Definisci una procedura di riabilitazione per un agent fermato dal kill switch. Chi può riabilitarlo? Che cosa va documentato? Che cosa deve cambiare nell'agent prima della riabilitazione?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Kill switch | «Pulsante di spegnimento» | Booleano fuori dalla superficie modificabile dall'agent; controllato a ogni azione con conseguenze |
| Circuit breaker | «Pausa per schema» | Scatto specifico per azione su ripetizione, tasso di fallimento o rate limit |
| Canary token | «Honeytoken» | Esca che l'agent non ha motivo legittimo di toccare; l'accesso fa scattare un allarme |
| Honeypot | «Sandbox forense» | Traffico / workspace reindirizzato in cui si osserva un agent in quarantena |
| EWMA | «Media mobile» | Pesata esponenzialmente; si adatta alla deriva (pregio + difetto) |
| CUSUM | «Somma cumulativa» | Rileva uno spostamento sostenuto rispetto alla baseline |
| Limite rigido | «Regola costituzionale» | Non si adatta; costante a prescindere dalla storia |
| Limite costituzionale | «Regola sempre vera» | Legato alla costituzione della lezione 17; l'agent non può modificarlo |

## Letture consigliate

- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — inquadramento di kill switch e circuit breaker per agent autonomi.
- [Microsoft Agent Framework — HITL and oversight](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) — pattern di governance in produzione.
- [OWASP LLM / Agentic Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/) — requisiti di rilevamento e risposta.
- [Cilium — Network policy and eBPF](https://docs.cilium.io/en/stable/security/network/) — redirect dell'egress a livello di pod e pattern di honeypot forense.
- [Anthropic — Claude's Constitution (January 2026)](https://www.anthropic.com/news/claudes-constitution) — divieti codificati come «limiti costituzionali».
