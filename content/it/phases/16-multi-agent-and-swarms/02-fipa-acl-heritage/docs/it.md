# L'eredità di FIPA-ACL e degli atti linguistici

> Prima di MCP, prima di A2A, c'era FIPA-ACL. Nel 2000 la Foundation for Intelligent Physical Agents (FIPA, diventata nel 2005 un comitato di standard dell'IEEE Computer Society) ha ratificato un linguaggio di comunicazione tra agent con venti performativi, due linguaggi di contenuto e un insieme di protocolli di interazione: contract net, subscribe/notify, request-when. È uscito dalla scena industriale perché il sovraccarico delle ontologie era troppo pesante per il web, ma la rinascita dei sistemi multi-agent basata sugli LLM sta silenziosamente reimplementando le stesse idee senza la semantica formale: i contratti JSON prendono il posto dei performativi, il linguaggio naturale quello delle ontologie. Questa lezione legge FIPA-ACL con serietà, così da capire quali decisioni dei protocolli 2026 sono reinvenzioni, quali sono novità e dove l'ondata attuale riscoprirà problemi che gli anni 2000 avevano già risolto.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 16 · 01 (Why Multi-Agent)
**Time:** ~60 minutes

## Problema

Il panorama dei protocolli per agent nel 2026 è affollato: MCP per gli strumenti, A2A per gli agent, ACP per l'audit aziendale, ANP per la fiducia decentralizzata, NLIP per il contenuto in linguaggio naturale, più CA-MCP e due dozzine di proposte di ricerca. Ogni specifica si presenta come fondativa.

La lettura onesta è che la maggior parte di esse sta riscoprendo un albero decisionale molto specifico di vent'anni fa. La teoria degli atti linguistici di Austin (1962) e Searle (1969) ci ha dato l'idea che «gli enunciati sono azioni». KQML (1993) l'ha trasformata in un protocollo di rete. FIPA-ACL (ratificato nel 2000) ha prodotto la standardizzazione di riferimento: venti performativi, i linguaggi di contenuto SL0/SL1, protocolli di interazione per contract-net e subscribe-notify. JADE e JACK erano le piattaforme Java di riferimento. Lo sforzo è svanito intorno al 2010 perché il sovraccarico delle ontologie era troppo pesante e il web stava vincendo.

Quando guardi il `tools/call` di MCP, il ciclo di vita dei task di A2A o l'archivio di contesto condiviso di CA-MCP, stai guardando una riedizione più morbida e nativa JSON di decisioni FIPA. Conoscere l'eredità ti dice due cose: quali nuove «innovazioni» sono in realtà reinvenzioni, e quali vecchie modalità di fallimento le nuove specifiche riscopriranno.

## Concetto

### Gli atti linguistici, in un paragrafo

Austin notò che alcune frasi non descrivono il mondo: lo cambiano. «Prometto.» «Richiedo.» «Dichiaro.» Le chiamò enunciati performativi. Searle formalizzò cinque categorie: assertivi, direttivi, commissivi, espressivi, dichiarativi. KQML (Finin et al., 1993) lo rese operativo per gli agent software: un messaggio è un performativo (l'azione) più un contenuto (di che cosa tratta l'azione). FIPA-ACL ha sistemato le lacune di KQML e ha standardizzato attorno a venti performativi.

### I venti performativi FIPA (elenco parziale)

| Performativo | Intento |
|---|---|
| `inform` | «Ti dico che P è vero» |
| `request` | «Ti chiedo di fare X» |
| `query-if` | «P è vero?» |
| `query-ref` | «Qual è il valore di X?» |
| `propose` | «Propongo di fare X» |
| `accept-proposal` | «Accetto la proposta» |
| `reject-proposal` | «Rifiuto la proposta» |
| `agree` | «Accetto di fare X» |
| `refuse` | «Mi rifiuto di fare X» |
| `confirm` | «Confermo che P è vero» |
| `disconfirm` | «Nego P» |
| `not-understood` | «Il tuo messaggio non è stato interpretato» |
| `cfp` | «Richiesta di proposte su X» |
| `subscribe` | «Avvisami quando X cambia» |
| `cancel` | «Annulla la X in corso» |
| `failure` | «Ho provato X e sono fallito» |

L'elenco completo è in `fipa00037.pdf` (FIPA ACL Message Structure). Il punto non è memorizzarlo: il punto è che ognuno di questi corrisponde a una primitiva che un protocollo per LLM prima o poi riaggiunge.

### Un messaggio FIPA-ACL canonico

```
(inform
  :sender       agent1@platform
  :receiver     agent2@platform
  :content      "((price IBM 83))"
  :language     SL0
  :ontology     finance
  :protocol     fipa-request
  :conversation-id   conv-42
  :reply-with   msg-17
)
```

Sette campi trasportano l'involucro del protocollo; un campo (`content`) trasporta il payload. Gli altri campi sono esattamente ciò che reinventi ogni volta che aggiungi retry, threading e ontologie a un protocollo JSON.

### Le due piattaforme legacy

**JADE** (Java Agent DEvelopment framework, 1999–anni 2020) era il runtime conforme a FIPA più usato. Gli agent estendevano una classe base, scambiavano messaggi ACL, giravano dentro container e si coordinavano con i «behavior». La libreria dei protocolli di interazione includeva contract-net, subscribe-notify, request-when e propose-accept.

**JACK** (Agent Oriented Software, commerciale) puntava sul ragionamento BDI (Belief-Desire-Intention) sopra i messaggi FIPA. Più formale, meno adottato.

Entrambi sono declinati quando lo stack web ha assorbito i casi d'uso multi-agent. MCP e A2A sono i «container» di runtime del 2026.

### Perché FIPA è svanito

- **Sovraccarico delle ontologie.** FIPA richiedeva un'ontologia condivisa per interpretare `content`. Accordarsi sulle ontologie è un processo di standardizzazione che dura anni. Il web usava semplicemente HTTP + JSON.
- **Semantica formale che nessuno usava.** SL (Semantic Language) dava condizioni di verità rigorose, ma la maggior parte dei sistemi di produzione usava contenuto libero e ignorava il formalismo.
- **Lock-in degli strumenti.** JADE era solo Java; JACK era commerciale. I team poliglotti li hanno aggirati entrambi.
- **Internet ha vinto lo stack.** REST, poi JSON-RPC, poi gRPC hanno sostituito il trasporto di ACL.

### La rinascita con gli LLM è FIPA-lite

Confronta un `request` FIPA con un `tools/call` di MCP:

```
(request                                {
  :sender  agent1                         "jsonrpc": "2.0",
  :receiver tool-server                   "method":  "tools/call",
  :content "(lookup stock IBM)"           "params":  {"name":"lookup_stock",
  :ontology finance                                   "arguments":{"symbol":"IBM"}},
  :conversation-id c42                    "id": 42
)                                        }
```

Stesso involucro, sintassi diversa. Entrambi trasportano: chi, a chi, intento, payload, id di correlazione. Nessuno dei due è una rivoluzione rispetto all'altro: sono compromessi diversi sullo stesso progetto.

Il sondaggio del 2025 di Liu et al. («A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, ANP», arXiv:2505.02279) rende esplicita questa discendenza: MCP corrisponde agli atti linguistici di uso degli strumenti, A2A agli atti linguistici tra agent pari, ACP agli atti linguistici da audit trail, ANP alle estensioni di identità decentralizzata. Le nuove specifiche sono discendenti di ACL con sintassi JSON e semantica più lasca.

### Il compromesso, detto con chiarezza

**Che cosa ti dava FIPA e le specifiche moderne abbandonano:**

- Semantica formale: puoi dimostrare che `inform` implica che il mittente crede al contenuto.
- Un catalogo canonico di performativi: non devi rimettere in discussione «dobbiamo avere un `cancel`?».
- Decenni di pattern di protocolli di interazione — contract-net, subscribe-notify, propose-accept — con proprietà di correttezza note.

**Che cosa ti danno le specifiche moderne e FIPA non dava:**

- Payload nativi JSON compatibili con ogni strumento moderno.
- Contenuto in linguaggio naturale che gli LLM sanno interpretare senza un'ontologia scritta a mano.
- Trasporto dello stack web (HTTP, SSE, WebSocket).
- Scoperta delle capacità tramite `server/discover` di MCP dal vivo e le Agent Card di A2A.

Semantica dell'intento più lasca per un'implementazione più facile. È esattamente questo lo scambio.

### Protocolli di interazione da portare avanti

FIPA ha rilasciato circa 15 protocolli di interazione. Tre vale la pena portarli nei sistemi multi-agent con LLM:

1. **Contract Net Protocol (CNP).** Il manager emette `cfp` (richiesta di proposte); gli offerenti rispondono con `propose`; il manager accetta/rifiuta. È il canonico schema di mercato dei task (Phase 16 · 16 Negotiation).
2. **Subscribe/Notify.** Il sottoscrittore invia `subscribe`; il publisher invia `inform` ogni volta che l'argomento cambia. È ogni event bus del 2026.
3. **Request-When.** «Fai X quando vale la condizione Y.» Azione differita con precondizioni. L'analogo del 2026 sono i task differiti nei motori di workflow durevoli (Phase 16 · 22 Production Scaling).

Ciascuno si mappa bene su code di messaggi moderne, HTTP + polling o streaming SSE.

### Che cosa si rompe quando togli l'ontologia

Senza un'ontologia condivisa, gli agent deducono il significato dal contenuto in linguaggio naturale. La modalità di fallimento documentata nel 2026 è la **deriva semantica**: due agent usano la stessa parola (`"customer"`) per concetti sottilmente diversi, l'agent ricevente agisce sull'interpretazione sbagliata e nessun validatore di schema se ne accorge. Il requisito di ontologia di FIPA avrebbe respinto il messaggio in fase di parsing.

Mitigazioni senza arrivare all'ontologia completa:

- JSON Schema su `content` — respinge gli errori strutturali sul filo.
- Artefatti tipizzati (A2A) — respingono la modalità sbagliata.
- Performativo esplicito nell'involucro — rende l'intento non ambiguo anche quando il contenuto è in linguaggio naturale.

### Le specifiche 2026, mappate sull'eredità degli atti linguistici

| Specifica moderna | Analogo FIPA | Che cosa mantiene | Che cosa abbandona |
|---|---|---|---|
| MCP `tools/call` | `request` | intento esplicito, id di correlazione | semantica formale, ontologia |
| MCP `resources/read` | `query-ref` | intento esplicito, id di correlazione | semantica formale |
| Ciclo di vita dei task di A2A | contract-net + request-when | ciclo di vita asincrono, transizioni di stato | garanzie formali di completezza |
| Eventi di streaming di A2A | subscribe/notify | push asincrono | sottoscrizione con predicati tipizzati |
| Contesto condiviso di CA-MCP | blackboard (Hayes-Roth 1985) | memoria condivisa multi-scrittore | modello di consistenza logica |
| NLIP | contenuto in linguaggio naturale | nativo per gli LLM | schema |

Leggendo la tabella dall'alto in basso, lo schema è: mantieni la primitiva strutturale, abbandona il formalismo, lascia che gli LLM coprano l'ambiguità.

```figure
sw-contract-net
```

## Costruiscilo

`code/main.py` implementa un traduttore FIPA-ACL in pura stdlib. Codifica e decodifica l'involucro ACL canonico e mostra come ogni forma di messaggio MCP / A2A si riduca agli stessi sette campi. La demo:

- Codifica cinque messaggi in stile MCP e A2A come FIPA-ACL.
- Decodifica FIPA-ACL nell'equivalente moderno.
- Esegue una trattativa contract-net giocattolo tra un manager e tre offerenti usando `cfp`, `propose`, `accept-proposal`, `reject-proposal`.

Esegui:

```
python3 code/main.py
npx tsx code/main.ts
```

L'output è una traccia affiancata che mostra ogni messaggio moderno sia nella sua forma JSON 2026 sia nella sua forma FIPA-ACL, poi un andata e ritorno di un'offerta contract-net. Le stesse primitive di protocollo sopravvivono all'andata e ritorno; cambia solo la sintassi.

## Usalo

`outputs/skill-fipa-mapper.md` è una skill che legge qualsiasi specifica di protocollo per agent e produce la mappatura FIPA-ACL. Usala prima di adottare un nuovo protocollo per rispondere: «È davvero nuovo, o è un `inform` con sintassi JSON?»

## Mettilo in produzione

Non riportare in vita FIPA-ACL. Riporta la sua checklist:

- Qual è la primitiva di intento (performativo) di ogni messaggio?
- C'è un id di correlazione per richiesta-risposta e per l'annullamento?
- C'è un linguaggio di contenuto esplicito (JSON-RPC, testo semplice, artefatto strutturato tipizzato)?
- I protocolli di interazione sono di prima classe, o stai reimplementando contract-net da zero?
- Che cosa succede quando due agent non sono d'accordo sul significato del contenuto (deriva semantica)?

Documenta queste cinque domande per ogni nuovo protocollo prima di rilasciarlo in produzione.

## Esercizi

1. Esegui `code/main.py`. Osserva la codifica di andata e ritorno. Individua quale performativo FIPA corrisponde a `tools/call`, `resources/read` e alla creazione di un task A2A.
2. Estendi la demo contract-net con un performativo `cancel` che permetta al manager di ritirare il task a metà dell'offerta. Quale caso di fallimento risolve `cancel` che i soli retry non risolvono?
3. Leggi le sezioni 4.1–4.3 di FIPA ACL Message Structure (http://www.fipa.org/specs/fipa00037/). Scegli un performativo non trattato in questa lezione e descrivi il suo analogo moderno in JSON-RPC.
4. Leggi Liu et al., arXiv:2505.02279. Per ciascuno tra MCP, A2A, ACP, ANP, elenca le famiglie di performativi FIPA che mantiene e quelle che abbandona.
5. Progetta un JSON Schema minimo per il campo `content` di un performativo `request` nel tuo sistema. Che cosa ti dà questo schema che il puro linguaggio naturale non dà, e quanto costa?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Atto linguistico | «Un enunciato che fa qualcosa» | Austin/Searle: gli enunciati come azioni. Il genitore teorico di ACL. |
| FIPA | «Quella vecchia cosa in XML» | Foundation for Intelligent Physical Agents. Ha standardizzato ACL nel 2000; nel 2005 è diventata un comitato di standard dell'IEEE Computer Society. |
| ACL | «Agent Communication Language» | Il formato di involucro di FIPA: performativo + contenuto + metadati. |
| Performativo | «Il verbo» | La classe di intento di un messaggio: `inform`, `request`, `propose`, `cfp`, ecc. |
| KQML | «Il predecessore di FIPA» | Knowledge Query and Manipulation Language (1993). Più semplice, più ristretto. |
| Ontologia | «Vocabolario condiviso» | Una definizione formale dei concetti di cui parla il linguaggio di contenuto. |
| SL0 / SL1 | «Linguaggi di contenuto FIPA» | Livelli 0 e 1 di Semantic Language: la famiglia formale dei linguaggi di contenuto. |
| Contract Net | «Mercato dei task» | Il manager emette cfp; gli offerenti propongono; il manager accetta. Il protocollo di interazione canonico. |
| Protocollo di interazione | «Schema di messaggi» | Una sequenza di performativi con correttezza nota: request-when, subscribe-notify, ecc. |

## Letture consigliate

- [Liu et al. — A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, ANP](https://arxiv.org/html/2505.02279v1) — il sondaggio canonico del 2025 che collega le specifiche moderne all'eredità FIPA
- [FIPA ACL Message Structure Specification (fipa00037)](http://www.fipa.org/specs/fipa00037/) — il formato di involucro ratificato nel 2000
- [FIPA Communicative Act Library Specification (fipa00037)](http://www.fipa.org/specs/fipa00037/) — il catalogo completo dei performativi
- [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) — l'attuale equivalente stateless di `request`/`query-ref` per l'uso degli strumenti
- [A2A specification](https://a2a-protocol.org/latest/specification/) — l'equivalente moderno tra agent pari di contract-net e subscribe-notify
