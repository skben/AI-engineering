# Critic Loop

> Un critic che risponde "va bene così" al primo giro è rotto. Un critic che risponde sempre "serve altro lavoro" è rotto. Il critic interessante è quello che converge, e la convergenza va progettata.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 lessons 50-53
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Valutare la bozza di un paper su cinque dimensioni fisse: clarity, novelty, evidence, methodology, related-work.
- Applicare la critica di ogni round come un diff di revisione strutturato, non come una riscrittura libera.
- Rilevare la convergenza confrontando i punteggi tra i round; fermarsi su plateau, obiettivo raggiunto o budget esaurito.
- Limitare i round con un budget di iterazioni massime, così un critic che non converge non gira all'infinito.
- Emettere una trace per ogni round, in modo che la dashboard o lo stadio successivo possano mostrare la traiettoria dei punteggi.

```figure
ch-critic-converge
```

## Perché cinque dimensioni fisse

Un critic libero è un modello che restituisce un paragrafo di suggerimenti. La revisione del round successivo tratta quel paragrafo come contesto ambientale. Non si può verificare se la riscrittura risponde alla critica, perché la critica non ha mai avuto una struttura.

Cinque dimensioni danno all'harness un contratto.

```mermaid
flowchart LR
    Draft[Paper draft] --> Critic[Critic]
    Critic --> Scores
    Scores --> Clar[clarity 0-10]
    Scores --> Nov[novelty 0-10]
    Scores --> Ev[evidence 0-10]
    Scores --> Meth[methodology 0-10]
    Scores --> Rel[related-work 0-10]
    Scores --> Revs[revision suggestions]
```

Il punteggio è un vettore. L'harness osserva ogni dimensione round dopo round. Una revisione che alza clarity ma fa crollare evidence è una regressione su evidence, e il controllo di convergenza la vede. Un critic basato solo sul modello non può offrire questa garanzia.

## La forma della Critique

```mermaid
flowchart TB
    Critique[Critique] --> Scores[scores dict]
    Critique --> Sugg[suggestions list]
    Sugg --> S1[Suggestion: dimension, target, edit]
    Critique --> Round[round int]
    Critique --> Reason[overall reason str]
```

Ogni suggerimento porta con sé la dimensione che migliora, la sezione a cui si riferisce e un'istruzione `edit` che il reviser può applicare. Anche il reviser è un callable. La lezione include un reviser deterministico che interpreta l'istruzione di modifica come un'operazione di append a una sezione. Un reviser guidato da un modello interpreterebbe lo stesso campo come un prompt. Il contratto non cambia.

## Regole di convergenza, in ordine

Il critic loop termina quando scatta una qualsiasi di tre condizioni.

```mermaid
flowchart TB
    Start[Round n complete] --> A{All five dimensions ge target?}
    A -- yes --> Stop1[converged: target]
    A -- no --> B{Plateau detected?}
    B -- yes --> Stop2[converged: plateau]
    B -- no --> C{Round ge max?}
    C -- yes --> Stop3[stopped: budget]
    C -- no --> Next[Run round n plus 1]
```

L'obiettivo è il caso più severo: ognuna delle cinque dimensioni (clarity, novelty, evidence, methodology, related_work) deve raggiungere `>= target_score` (default `8.0`) prima che il loop restituisca successo. Una media alta con una dimensione debole non basta. Il rilevamento del plateau confronta la media del round corrente con quella del round precedente. Se il miglioramento è sotto `plateau_epsilon` (default `0.1`) per due round consecutivi, il loop esce con `plateau`. Il budget è un tetto rigido sui round (default `5`) e fa uscire con `budget`.

L'ordine conta. Target vince su plateau, che vince su budget. Se il round tre raggiunge l'obiettivo nella stessa iterazione che farebbe scattare anche un plateau, il risultato è `target`, non `plateau`.

## Perché il rilevamento del plateau lavora su due round

Un plateau di un solo round è rumore. Un critic reale restituisce un punteggio leggermente diverso a ogni iterazione anche su una bozza fissa, perché anche un punteggio deterministico dipende da quali suggerimenti sono stati applicati e in che ordine. Richiedere due round di plateau consecutivi filtra quel rumore. Se l'harness segnala un plateau, la bozza ha davvero smesso di migliorare.

## Il critic deterministico di questa lezione

La lezione non chiama nessun modello. Il critic fornito è un callable che valuta una bozza in base a tre segnali: la lunghezza media del corpo delle sezioni (clarity), il numero di figure e di citazioni (evidence) e un campo `originality_tag` nei metadati del paper (novelty). Il reviser sa come spingere ogni punteggio verso l'alto.

```text
clarity      grows when the average section body length increases
novelty      grows when originality_tag is set to "high"
evidence     grows when a section's figure_refs is non-empty
methodology  grows when a section titled "Method" exists with body
related-work grows when a section titled "Related Work" exists with body
```

Il reviser interpreta ogni suggerimento come un append mirato. Dopo il round uno, l'harness può osservare che il punteggio sale. I test usano questa proprietà per verificare che il loop riduca il divario.

## Il contratto completo del loop

```mermaid
sequenceDiagram
    autonumber
    participant H as Harness
    participant C as Critic
    participant R as Reviser
    H->>C: critique(draft, round=1)
    C-->>H: Critique{scores, suggestions}
    H->>R: revise(draft, suggestions)
    R-->>H: revised draft
    H->>H: convergence check
    alt converged
        H-->>H: stop with reason
    else continue
        H->>C: critique(draft, round=2)
    end
```

L'harness possiede il contatore dei round, la trace e il controllo di convergenza. Il critic possiede il punteggio. Il reviser possiede il diff. Nessuno dei tre tocca lo stato degli altri.

## L'output della Trace

Ogni round emette un evento di trace con il numero del round, il vettore dei punteggi, il numero di suggerimenti e il verdetto di convergenza. La trace completa viene restituita insieme alla bozza finale. Una dashboard a valle può mostrare il grafico dei punteggi per round. La lezione successiva, l'iteration scheduler, legge la trace per decidere se vale la pena tenere il ramo.

## Budget che proteggono dai critic difettosi

Un critic che produce suggerimenti che non migliorano mai il punteggio blocca il loop sul tetto di iterazioni massime. La trace lo rende visibile: cinque round, punteggi piatti, verdetto `budget`. L'utente lo legge come un bug del critic, non della bozza. L'alternativa, mostrare solo la bozza finale, nasconde la diagnosi. Un design basato sulla trace la fa emergere.

## Come leggere il codice

`code/main.py` definisce `Critique`, `Suggestion`, il protocollo `Critic`, il protocollo `Reviser`, `CriticLoop` e una factory `make_deterministic_critic_pair` che restituisce il critic deterministico e un reviser corrispondente. È inclusa una forma minimale di `Paper`, così la lezione sta in piedi da sola.

`code/tests/test_critic_loop.py` copre: miglioramento monotono dopo il round uno, convergenza sull'obiettivo con una bozza ben calibrata, rilevamento del plateau dopo due round piatti, esaurimento del budget quando nessun suggerimento migliora, applicazione dei suggerimenti da parte del reviser e forma della trace.

## Per andare oltre

Due estensioni che un'implementazione reale vorrà. Primo, i pesi delle dimensioni: un paper per un workshop pesa novelty più di methodology; una rivista pesa l'inverso. Il controllo di convergenza diventa una media pesata. Secondo, i critic in coppia: un critic assegna i punteggi, un secondo critic giudica i suggerimenti prima che il reviser li veda. Entrambe aggiungono valore, entrambe si compongono sulla stessa forma `Critique`.

La scommessa è il vettore dei punteggi. Una volta che la critica è strutturata, ogni altro miglioramento (regole di convergenza, dashboard, critic in coppia) si innesta senza cambiare il loop.
