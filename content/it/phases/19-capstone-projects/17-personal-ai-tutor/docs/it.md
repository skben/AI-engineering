# Capstone 17 — Tutor AI personale (adattivo, multimodale, con memoria)

> Khanmigo (Khan Academy), Duolingo Max, Google LearnLM / Gemini for Education, Quizlet Q-Chat e Synthesis Tutor hanno tutti portato su larga scala nel 2026 il tutoraggio adattivo multimodale. La forma comune è una policy socratica (mai limitarsi a dare la risposta), un modello dell'apprendente che si aggiorna dopo ogni interazione (in stile Bayesian knowledge tracing), input vocale + testuale + foto di problemi di matematica, retrieval sul grafo del curriculum, pianificazione a ripetizione spaziata e filtri di sicurezza rigidi per i contenuti adatti all'età. Il capstone consiste nel mettere in produzione un tutor specifico per una materia (algebra K-12 o Python introduttivo), condurre uno studio di efficacia di due settimane con 10 apprendenti e superare un audit di sicurezza dei contenuti.

**Type:** Capstone
**Languages:** Python (backend, learner model), TypeScript (web app, learner model scaffold), SQL (curriculum graph via Postgres + Neo4j)
**Prerequisites:** Phase 5 (NLP), Phase 6 (speech), Phase 11 (LLM engineering), Phase 12 (multimodal), Phase 14 (agents), Phase 17 (infrastructure), Phase 18 (safety)
**Phases exercised:** P5 · P6 · P11 · P12 · P14 · P17 · P18
**Time:** 30 hours

## Problema

Il tutoraggio adattivo era una nicchia della ricerca nell'ed-tech. Nel 2026 è un prodotto di consumo. Khanmigo è in uso nella maggior parte dei distretti scolastici statunitensi. Duolingo Max ha raggiunto decine di milioni di utenti attivi mensili. Google LearnLM / Gemini for Education alimenta il tutoraggio in Google Classroom. Quizlet Q-Chat affianca le flashcard. Synthesis Tutor è diventato virale con un tutor per bambini curiosi. Gli elementi comuni: input multimodale (scrivere, parlare, fotografare le equazioni), pedagogia socratica (prima domandare, poi spiegare), un modello dell'apprendente che si aggiorna a ogni interazione e una sicurezza rigorosa adatta all'età.

Ne costruirai uno per una coorte specifica. La soglia di misurazione è un vero studio di efficacia: punteggi di pre-test e post-test nell'arco di due settimane con 10 apprendenti. Il ciclo vocale deve risultare naturale (sotto-stack del capstone 03). La memoria deve rispettare la privacy. Il filtro di sicurezza deve superare un red team consapevole del COPPA per il K-12.

## Concetto

Quattro componenti. La **policy del tutor** è un ciclo socratico: quando l'apprendente chiede la risposta, la policy pone una domanda guida; quando risponde correttamente, passa al concetto successivo; quando è bloccato, offre un suggerimento a gradini. Il **modello dell'apprendente** è il Bayesian knowledge tracing (o una variante semplice) che aggiorna la probabilità di padronanza per ogni nodo del curriculum dopo ogni interazione. Il **grafo del curriculum** è un Neo4j di concetti con archi di prerequisito; la policy percorre il grafo per scegliere il concetto successivo. La **memoria** è un archivio episodico + semantico (in stile agentmemory) che conserva interazioni passate, errori e preferenze.

La UX è multimodale. Input testuale per le risposte scritte. Input vocale tramite LiveKit + Whisper (riusa il capstone 03). Input fotografico per i problemi di matematica tramite dots.ocr o PaliGemma 2. Output vocale con Cartesia Sonic-2. La sicurezza usa Llama Guard 4 più un filtro adatto all'età (blocca contenuti per adulti, violenza, autolesionismo) e una policy di conservazione della memoria consapevole del COPPA.

Il deliverable è lo studio di efficacia. 10 apprendenti, pre-test e post-test, due settimane. Riporta il delta di apprendimento e l'intervallo di confidenza. Confronta con una baseline non adattiva (gli stessi contenuti erogati in modo lineare, senza la policy del tutor).

## Architettura

```
learner device
  |
  +-- text         -> web app
  +-- voice        -> LiveKit Agents (ASR + TTS)
  +-- photo math   -> dots.ocr / PaliGemma 2
       |
       v
  tutor policy (LangGraph)
       - Socratic decision head
       - next-concept chooser (curriculum graph walk)
       - hint scaffolder
       - mastery update
       |
       v
  learner model (BKT / item-response theory)
       - per-concept mastery probability
       - spaced-repetition scheduler (SM-2 or FSRS)
       |
       v
  memory (agentmemory-style)
       - episodic: every interaction
       - semantic: learned mistakes, preferences
       - retention policy: COPPA / GDPR aware
       |
       v
  curriculum graph (Neo4j)
       - prerequisite edges
       - OER content attached
       |
       v
  safety:
    Llama Guard 4 + age-appropriate filter
    memory access guarded by learner ID scope
```

## Stack

- Scelta della materia: algebra K-12 o Python introduttivo (scegline una per andare in profondità)
- Policy del tutor: LangGraph su Claude Sonnet 4.7 (con prompt caching)
- Modello dell'apprendente: Bayesian knowledge tracing (classico) o FSRS per la ripetizione spaziata
- Grafo del curriculum: Neo4j di concetti + archi di prerequisito + contenuti OER
- Memoria: archivio persistente in stile agentmemory, vettoriale + episodico + semantico
- Voce: LiveKit Agents 1.0 + Cartesia Sonic-2 (riusa il sotto-stack del capstone 03)
- Matematica da foto: dots.ocr o PaliGemma 2 per il riconoscimento delle equazioni
- Sicurezza: Llama Guard 4 + filtro personalizzato adatto all'età
- Valutazione: generazione di domande per livello di Bloom, harness pre/post test, strumenti per lo studio di efficacia

```figure
cf-tutor-loop
```

## Costruiscilo

1. **Grafo del curriculum.** Costruisci un Neo4j di 50-150 nodi di concetto (per esempio l'algebra K-12 dalla "retta dei numeri" alla "formula risolutiva delle equazioni di secondo grado") con archi di prerequisito. Allega a ogni nodo contenuti OER (Open Textbook, OpenStax).

2. **Modello dell'apprendente.** Inizializza il Bayesian knowledge tracing con i prior: guess, slip, learn-rate. Aggiorna la padronanza per concetto dopo ogni interazione. Rendi persistente il dato per ogni apprendente.

3. **Policy del tutor.** LangGraph con i nodi: `read_signal` (la risposta dell'apprendente era corretta / parziale / bloccata?), `select_concept` (percorre il grafo del curriculum scegliendo il concetto a priorità più alta), `scaffold` (prompt socratico), `update_mastery`.

4. **Memoria.** Ogni interazione scrive su un archivio episodico. Errori e preferenze vengono promossi a memoria semantica. Policy di conservazione consapevole del COPPA: cancellazione automatica dopo 1 anno, accessibile ai genitori.

5. **Percorso vocale.** Un worker LiveKit Agents collegato alla policy del tutor. ASR con Whisper-v3-turbo. TTS con Cartesia Sonic-2. Barge-in supportato (riusa i meccanismi del capstone 03).

6. **Percorso matematica da foto.** Carica o scatta un'immagine; esegui dots.ocr o PaliGemma 2 per riconoscere l'equazione; passala al tutor come input strutturato.

7. **Sicurezza.** Ogni output del modello passa da Llama Guard 4 + un filtro adatto all'età (blocca autolesionismo, contenuti per adulti, violenza). Accesso alla memoria limitato per ID dell'apprendente; superficie di accesso per i genitori per la cancellazione.

8. **Studio di efficacia.** 10 apprendenti, pre-test (baseline standardizzata di 30 domande), due settimane di interazione con il tutor (3 sessioni a settimana), post-test. Confronta con una coorte di baseline non adattiva di 10 apprendenti sugli stessi contenuti.

9. **Report settimanali di progresso.** Per ogni apprendente, genera automaticamente un riepilogo in PDF degli argomenti esplorati, delle traiettorie di padronanza e dei prossimi passi consigliati.

## Usalo

```
learner: "I don't understand why 3x + 6 = 12 means x = 2"
[signal]   stuck
[concept]  'isolating variables' (prerequisite: addition-subtraction-equality)
[scaffold] "what number would you subtract from both sides to start?"
learner: "6"
[signal]   correct
[mastery]  addition-subtraction-equality: 0.62 -> 0.77
[concept]  continue 'isolating variables'
[scaffold] "great. now what is 3x / 3 equal to?"
```

## Mettilo in produzione

`outputs/skill-ai-tutor.md` è il deliverable. Un tutor adattivo specifico per una materia, con input multimodale, un modello dell'apprendente, memoria, sicurezza ed efficacia misurata.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Delta di apprendimento | Delta pre/post-test in uno studio di due settimane con 10 apprendenti |
| 20 | Fedeltà socratica | Punteggio da rubrica su campioni di trascrizioni |
| 20 | UX multimodale | Coerenza di voce + foto + testo end to end |
| 20 | Postura su sicurezza + privacy | Tasso di superamento di Llama Guard 4 + conservazione consapevole del COPPA |
| 15 | Ampiezza del curriculum e qualità del grafo | Copertura dei concetti + coerenza del grafo dei prerequisiti |
| **100** | | |

## Esercizi

1. Esegui lo studio di efficacia con e senza il modello dell'apprendente adattivo (ordine dei concetti casuale). Riporta il delta. Aspettati che vinca l'adattivo, ma il numero interessante è l'entità del vantaggio.

2. Aggiungi una sonda multimodale: la stessa domanda su un concetto proposta come testo, voce e foto. Misura se gli apprendenti convergono più in fretta con la modalità che preferiscono.

3. Costruisci una dashboard per i genitori: argomenti esercitati, traiettorie di padronanza, concetti in arrivo, eventi di sicurezza (qualsiasi intervento dei guardrail). In linea con il COPPA.

4. Aggiungi una modalità di cambio lingua: il tutor accetta input in spagnolo e insegna in spagnolo. Misura la copertura di X-Guard.

5. Metti sotto stress la privacy della memoria: verifica che l'apprendente A non possa vedere i dati dell'apprendente B nemmeno con un attacco di re-ingest di una clip vocale. Registra il tentativo di accesso e genera un alert.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Policy socratica | "Chiedi, non rovesciare" | Il tutor pone una domanda guida invece di dare la risposta |
| Bayesian knowledge tracing | "BKT" | Equazioni classiche del modello dell'apprendente per la probabilità di padronanza per concetto |
| FSRS | "Free Spaced Repetition Scheduler" | Scheduler di ripetizione spaziata del 2024, migliore di SM-2 |
| Grafo del curriculum | "DAG dei concetti" | Neo4j di concetti con archi di prerequisito |
| Memoria episodica | "Log per interazione" | Ogni interazione conservata per il recupero successivo |
| Memoria semantica | "Archivio dei pattern appresi" | Errori e preferenze compattati e promossi dalla memoria episodica |
| COPPA | "Legge sulla privacy dei minori" | Legge statunitense che limita la raccolta di dati da minori di 13 anni |

## Letture consigliate

- [Khanmigo (Khan Academy)](https://www.khanmigo.ai) — tutor K-12 di consumo di riferimento
- [Duolingo Max](https://blog.duolingo.com/duolingo-max/) — tutor di riferimento per l'apprendimento delle lingue
- [Google LearnLM / Gemini for Education](https://blog.google/products-and-platforms/products/education/google-learnlm-gemini-generative-ai/) — modello ospitato di riferimento
- [Quizlet Q-Chat](https://quizlet.com) — riferimento alternativo
- [Synthesis Tutor](https://www.synthesis.com) — riferimento da startup
- [Algoritmo FSRS](https://github.com/open-spaced-repetition/fsrs4anki) — scheduler di ripetizione spaziata
- [Bayesian Knowledge Tracing](https://en.wikipedia.org/wiki/Bayesian_knowledge_tracing) — classico del modello dell'apprendente
- [LiveKit Agents](https://github.com/livekit/agents) — stack vocale
