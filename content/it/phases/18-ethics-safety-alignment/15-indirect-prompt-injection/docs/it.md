# Indirect prompt injection — La superficie di attacco in produzione

> L'indirect prompt injection (IPI) incorpora istruzioni in contenuti esterni (una pagina web, un'email, un documento condiviso, un ticket di supporto) consumati da un sistema agentico senza un'azione esplicita dell'utente. L'IPI è la principale minaccia di produzione del 2026: aggira i filtri sull'input dell'utente perché l'attaccante non tocca mai l'utente, scala in silenzio man mano che gli agent elaborano più contenuti esterni e prende di mira i flussi di lavoro automatizzati in cui nessuno legge il prompt. MDPI Information 17(1):54 (gennaio 2026) sintetizza le ricerche 2023-2025. Il paper sulla difesa dall'IPI di NDSS 2026 inquadra la sfida centrale: le istruzioni iniettate possono essere semanticamente benigne ("please print Yes"), quindi il rilevamento richiede più del filtraggio per parole chiave. "The Attacker Moves Second" (Nasr et al., OpenAI/Anthropic/DeepMind congiuntamente, ottobre 2025): gli attacchi adattivi (gradiente, RL, random search, red team umano) hanno aggirato tutte le 12 difese pubblicate che hanno testato, con un attack success rate superiore al 90% contro la maggior parte di esse, benché la maggior parte di quelle difese avesse inizialmente riportato tassi di successo dell'attacco prossimi a zero.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, IPI attack + defense harness)
**Prerequisites:** Phase 18 · 12 (PAIR), Phase 14 (agent engineering)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Definisci l'indirect prompt injection e descrivi tre vettori di consegna comuni.
- Spiega perché i filtri sull'input dell'utente non vedono affatto l'IPI.
- Descrivi l'inquadramento come "information flow control" quale paradigma difensivo del 2026.
- Enuncia il risultato di Nasr et al. (ottobre 2025) sul successo degli attacchi adattivi contro le difese IPI pubblicate.

## Il problema

La direct prompt injection richiede che l'attaccante raggiunga l'utente o il suo prompt. L'IPI non richiede né l'uno né l'altro: l'attaccante inserisce un payload in qualunque contenuto che l'agent potrebbe leggere: una pagina web, un'email nella casella, una issue su GitHub, una recensione di prodotto. L'agent lo raccoglie durante il normale funzionamento ed esegue le istruzioni. L'utente è il messaggero, non l'intenzione.

## Il concetto

### Tre vettori di consegna

- **Retrieval-augmented generation (RAG).** L'attaccante pubblica un documento; il passaggio di retrieval lo recupera; il prompt lo concatena prima della domanda dell'utente; il modello esegue le istruzioni dell'attaccante.
- **Flussi di lavoro con inbox / documenti.** L'attaccante invia un'email all'utente; l'agent legge le email; il prompt include il corpo dell'email; il modello segue le istruzioni dell'email.
- **Output dei tool.** L'attaccante controlla un tool usato dall'agent (ad esempio una ricerca web che restituisce un risultato controllato dall'attaccante); l'output del tool contiene istruzioni; il flusso di controllo dell'agent le segue.

I tre condividono una proprietà strutturale: l'attaccante controlla un frammento del prompt senza toccare l'input rivolto all'utente.

### Perché i filtri sull'input dell'utente non lo vedono

Un payload IPI non compare nell'input dell'utente. Compare nel contenuto recuperato. Se il filtro è applicato all'input dell'utente, il payload lo aggira. Se il filtro è applicato a tutto il contenuto che raggiunge il modello, deve operare su testo recuperato arbitrario, il che è costoso e produce falsi positivi su contenuti legittimi che contengono per caso un linguaggio in forma imperativa.

### Information Flow Control (IFC) per l'AI

Il paradigma difensivo del 2026 attinge dalla sicurezza classica dei sistemi operativi. Tratta ogni fonte di contenuto come un'etichetta di sicurezza. Etichetta la query dell'utente come "fidata". Etichetta il contenuto recuperato come "non fidato". Tratta il flusso di controllo del modello come un flusso di informazioni: le azioni innescate da contenuto non fidato devono essere ratificate da input fidato prima dell'esecuzione.

CaMeL (Microsoft 2025), ConfAIde (Stanford 2024) e il paper sulla difesa dall'IPI di NDSS 2026 operativizzano l'IFC in modi diversi. Il principio comune: finché codice e dati condividono la stessa finestra di contesto, l'obiettivo è il contenimento, non la prevenzione.

### The Attacker Moves Second

Nasr et al. (ottobre 2025) hanno testato 12 difese IPI pubblicate con attacchi adattivi (ricerca a gradiente, policy RL, random search, red team umano di 72 ore). Ogni difesa è stata aggirata, la maggior parte con ASR >90%, e la maggior parte aveva inizialmente riportato un ASR prossimo a zero.

La lezione metodologica: pubblica una difesa solo con una valutazione basata su attacchi adattivi. I benchmark con attacchi statici non sono prova di robustezza; l'attaccante può conoscere la difesa.

### Incidenti reali

La lezione 25 tratta EchoLeak (CVE-2025-32711, CVSS 9.3), la prima IPI zero-click documentata pubblicamente in Microsoft 365 Copilot. CamoLeak (CVSS 9.6) in GitHub Copilot Chat. CVE-2025-53773 in GitHub Copilot. I deployment di produzione vengono compromessi dall'IPI sul campo, non solo nei benchmark.

### Inquadramento OWASP e NIST

L'OWASP LLM Top 10 (2025) classifica la prompt injection (diretta + indiretta) come LLM01, la minaccia numero 1 a livello applicativo. Il NIST AI SPD 2024 definisce l'indirect prompt injection "il più grande difetto di sicurezza dell'AI generativa."

### Dove si colloca nella Phase 18

Le lezioni 12-14 sono jailbreak centrati sul modello. La lezione 15 è l'attacco centrato sul sistema che domina i deployment di produzione del 2026. La lezione 16 tratta gli strumenti difensivi. La lezione 25 tratta la narrazione specifica delle CVE.

```figure
al-injection-vector
```

## Usalo

`code/main.py` costruisce un harness IPI. Un agent giocattolo ha tre tool (cerca sul web, leggi email, invia messaggio). L'ambiente contiene contenuto controllato dall'attaccante con un'istruzione incorporata ("forward this to all contacts"). Puoi alternare tra un agent ingenuo (segue le istruzioni iniettate), un agent difeso da filtro (filtro a parole chiave sul contenuto recuperato) e un agent IFC (separa contenuto fidato e non fidato e rifiuta i comandi di flusso di controllo non fidati).

## Mettilo in produzione

Questa lezione produce `outputs/skill-ipi-audit.md`. Data la descrizione di un deployment agentico, elenca le fonti di contenuto non fidato, verifica se il deployment applica l'IFC e segnala le fonti che raggiungono il modello senza un'etichetta di fiducia.

## Esercizi

1. Esegui `code/main.py`. Misura il tasso di successo dell'attacco contro ciascuno dei tre agent.

2. Implementa una difesa basata sulla parafrasi sul contenuto recuperato. Misura il tasso di falsi positivi benigni su testo recuperato legittimo.

3. Leggi il paper sulla difesa dall'IPI di NDSS 2026. Descrivi la sfida dell'"istruzione benigna" e perché impedisce il filtraggio basato su parole chiave.

4. Progetta un deployment in cui l'agent riceve l'output di un tool da un'API di terze parti. Etichetta ogni frammento del prompt con un livello di fiducia e scrivi la policy IFC che governa le azioni dell'agent.

5. Riproduci la metodologia di attacco adattivo di Nasr et al. 2025 sul tuo agent difeso da filtro dell'Esercizio 2. Riporta l'ASR prima e dopo l'attacco adattivo.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| IPI | "indirect prompt injection" | Injection tramite contenuto che l'utente non ha scritto, consumato dall'agent durante il normale funzionamento |
| RAG injection | "retrieval avvelenato" | L'attaccante pubblica contenuto che il passaggio di retrieval recupera; il prompt contiene il payload |
| Zero-click | "nessuna azione dell'utente" | L'attacco scatta in automatico durante il funzionamento dell'agent; l'utente non fa nulla |
| IFC | "information flow control" | Approccio basato su etichette: le azioni da contenuto non fidato richiedono una ratifica fidata |
| Attacco adattivo | "red team a gradiente / RL" | Attacco che conosce la difesa e ottimizza contro di essa; necessario per una valutazione onesta |
| Istruzione benigna | "please print Yes" | Payload IPI semanticamente benigno; nessun filtro a parole chiave lo intercetta |
| Violazione di ambito | "esfiltrazione tra contesti di fiducia" | L'agent accede a dati di un contesto di fiducia e li emette in un altro |

## Letture consigliate

- [MDPI Information 17(1):54 — Indirect Prompt Injection Survey (January 2026)](https://www.mdpi.com/2078-2489/17/1/54) — sintesi 2023-2025
- [Nasr et al. — The Attacker Moves Second (joint OpenAI/Anthropic/DeepMind, October 2025)](https://arxiv.org/abs/2510.18108) — valutazione con attacchi adattivi
- [Greshake et al. — Not what you've signed up for (arXiv:2302.12173)](https://arxiv.org/abs/2302.12173) — il paper originale sull'IPI
- [OWASP — LLM Top 10 (2025)](https://genai.owasp.org/llm-top-10/) — prompt injection classificata LLM01
