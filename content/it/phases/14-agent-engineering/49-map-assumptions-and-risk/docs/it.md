# Mappa le assunzioni e risolvi per prima la più rischiosa

> Una roadmap nasconde l'incertezza dentro le funzionalità. Una mappa delle assunzioni mette in luce che cosa deve essere vero prima che quelle funzionalità meritino di esistere.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lesson 48
**Time:** ~65 minutes

## Obiettivi di apprendimento

- Convertire il lavoro proposto in assunzioni esplicite.
- Valutare separatamente impatto, incertezza e irreversibilità.
- Scegliere il prossimo esperimento in base al rischio, non all'entusiasmo.
- Sostituire le assunzioni verificate con evidenze e decisioni.

## Ogni build contiene delle scommesse

Uno strumento per la gestione degli incidenti può dipendere dal fatto che tutte queste condizioni siano vere:

- il contesto dell'alert contiene informazioni sufficienti per identificare un servizio;
- gli ingegneri si fidano di una raccomandazione che non hanno ricavato da soli;
- il tempo di risposta desiderato conta a livello operativo;
- i dati necessari sono accessibili senza concedere autorità non sicure;
- il workflow ricorre abbastanza spesso da giustificare la manutenzione.

Non sono attività di implementazione. Sono le condizioni perché la build sia preziosa, usabile, fattibile e sicura.

## Classi di assunzioni

| Classe | Domanda |
|---|---|
| Valore | Il risultato conterà abbastanza? |
| Usabilità | L'utente può capirlo e agire di conseguenza? |
| Fattibilità | Il sistema può produrlo con i dati e i vincoli disponibili? |
| Sostenibilità | L'organizzazione può sostenere costi, responsabilità e operatività? |
| Sicurezza | Può fallire senza conseguenze inaccettabili? |

Scrivi le assunzioni come affermazioni falsificabili. «La funzionalità è utile» non si può testare. «Otto ingegneri di reperibilità su dieci identificano il servizio corretto più in fretta con il risultato in sola lettura» sì.

## Il rischio non è un solo numero

Il laboratorio usa tre dimensioni, da uno a cinque:

- **Impatto:** il danno se l'assunzione è falsa.
- **Incertezza:** la debolezza delle evidenze attuali.
- **Irreversibilità:** il costo di imparare dopo essersi impegnati.

Il punteggio dell'esempio moltiplica impatto e incertezza, poi somma l'irreversibilità. La formula non è universale. Il suo scopo è obbligare il team a dichiarare perché un'incognita va risolta prima di un'altra.

```mermaid
flowchart LR
  A[Assumptions] --> S[Score risk]
  S --> H[Highest open risk]
  H --> X[Cheapest decisive experiment]
  X --> E{Evidence}
  E -->|Supports| B[Bounded build]
  E -->|Rejects| R[Reframe or stop]
```

## Progetta un esperimento, non un rituale di conferma

Un test utile ha:

- un'affermazione che potrebbe essere falsa;
- una popolazione o un campione realistico;
- un risultato osservabile;
- una soglia decisa prima del risultato;
- una decisione successiva per evidenze favorevoli, sfavorevoli e ambigue.

Evita i test che dimostrano soltanto che il team è in grado di costruire l'idea.

## La reversibilità cambia l'ordine

Le scelte irreversibili e di grande conseguenza richiedono evidenze prima delle altre. Un replay in sola lettura può precedere un'integrazione in produzione. Un adattatore temporaneo può precedere una migrazione dei dati. Una raccomandazione approvata da una persona può precedere l'azione automatica.

La forma della build dovrebbe seguire la forma dell'incertezza.

## Costruiscilo

Il laboratorio ordina le assunzioni per rischio, distingue le affermazioni verificate da quelle ancora aperte, seleziona il rischio aperto più alto e scrive `outputs/assumption-map.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Cambia l'evidenza sull'assunzione a più alto rischio e osserva come cambia il prossimo esperimento.

## Esercizi

1. Scrivi cinque assunzioni per una funzionalità che vuoi costruire.
2. Aggiungi un'assunzione di sicurezza che il tuo elenco di funzionalità aveva omesso.
3. Definisci una soglia che ti porterebbe a fermare la build.
4. Sostituisci un esperimento grande con un test decisivo più economico.
5. Confronta la classifica dei rischi con la priorità della roadmap e spiega la differenza.

## Letture consigliate

- [Barry Boehm, A Spiral Model of Software Development and Enhancement](https://dl.acm.org/doi/10.1145/12944.12948), per un ciclo di sviluppo guidato dal rischio che risolve l'incertezza prima di impegnarsi più a fondo.
- [Dardenne, van Lamsweerde, and Fickas, Goal-Directed Requirements Acquisition](https://doi.org/10.1016/0167-6423(93)90021-G), per raffinare gli obiettivi facendo emergere ostacoli e vincoli.

## Cosa conservi

Conserva `outputs/assumption-map.json`. La prossima lezione lo usa per scegliere la fetta più piccola in grado di produrre un'evidenza decisiva.
