# Scegliere con criterio tra prototipo, pilot e produzione

> Sono ambienti di apprendimento diversi, non livelli di rifinitura. Scegli la fase che risponde all'incognita attuale con la minor conseguenza superflua.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lessons 50 to 52
**Time:** ~70 minutes

## Obiettivi di apprendimento

- Scegliere una fase di build in base a incognita, pubblico, dati, conseguenze e prontezza.
- Definire controlli e criteri di uscita specifici per ogni fase.
- Impedire che i prototipi diventino di nascosto sistemi di produzione.
- Rimandare l'autorità reale finché evidenze e operatività non la giustificano.

## Tre domande diverse

| Fase | Domanda principale |
|---|---|
| Prototipo | Questo meccanismo può produrre l'evidenza che cerchiamo? |
| Pilot | Funziona in sicurezza con un pubblico reale circoscritto e in condizioni reali? |
| Produzione | Possiamo gestirlo in modo continuativo, con l'affidabilità e il livello di rischio promessi? |

Un prototipo può essere tecnicamente completo ed essere comunque usa e getta. Un pilot può usare dati di produzione restando limitato per pubblico e autorità. La produzione inizia quando l'organizzazione accetta una responsabilità continuativa.

## Prototipo

Usa un prototipo quando l'incognita non richiede utenti o dati reali. Mantienilo:

- scartabile;
- isolato;
- ristretto nel comportamento;
- esplicito sulla domanda di apprendimento;
- privo di false garanzie operative.

Non ottimizzare l'architettura prima che il meccanismo si guadagni un'altra fase.

## Pilot

Usa un pilot quando l'incognita richiede comportamento reale, dati realistici o un workflow reale, ma conseguenze o prontezza non sono ancora compatibili con un rilascio ampio.

Un pilot richiede:

- un pubblico definito;
- un responsabile umano;
- durata e autorità limitate;
- audit e rollback;
- soglie per risultato e guardrail;
- criteri di uscita per espandere, rivedere o fermarsi.

## Produzione

La produzione richiede più del deployment:

- service level objective;
- reperibilità (on-call) e responsabilità sugli incidenti;
- revisione di sicurezza e privacy;
- controlli su costi e capacità;
- rollback e ripristino;
- monitoraggio continuo;
- un percorso di dismissione.

```mermaid
flowchart LR
  U[Unknown] --> R{Needs real users or data?}
  R -->|No| P[Prototype]
  R -->|Yes| C{Consequence bounded and operations ready?}
  C -->|No| L[Pilot]
  C -->|Yes| D[Production]
```

## Deriva di fase

Il codice di un prototipo diventa pericoloso quando acquisisce utenti, dati o autorità senza acquisire un responsabile. Segna i confini tra prototipo e pilot nella configurazione, nel controllo degli accessi, nella telemetria e nella documentazione. Un banner di avviso non basta.

La fase deve essere osservabile dal sistema stesso.

## Costruiscilo

Il laboratorio sceglie una fase dal contesto decisionale, restituisce i controlli richiesti e scrive `outputs/stage-decisions.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Cambia l'esempio del pilot in uno a bassa conseguenza con prontezza operativa. Spiega quale evidenza aggiuntiva giustificherebbe la produzione.

## Esercizi

1. Classifica tre progetti attuali per fase di apprendimento, non per stato di deployment.
2. Scrivi criteri di uscita del pilot che includano una decisione di stop.
3. Aggiungi un controllo tecnico che impedisca a un prototipo di raggiungere i dati di produzione.
4. Individua la prima responsabilità operativa che rende la build di produzione.
5. Progetta una ricevuta di rollback per il pilot circoscritto.

## Letture consigliate

- [Barry Boehm, A Spiral Model of Software Development and Enhancement](https://dl.acm.org/doi/10.1145/12944.12948), per far corrispondere l'impegno di ogni iterazione al rischio risolto.
- [Fagerholm et al., Building Blocks for Continuous Experimentation](https://doi.org/10.1145/2601248.2601276), per le condizioni organizzative e tecniche necessarie a condurre esperimenti in modo continuativo.

## Cosa conservi

Conserva `outputs/stage-decisions.json`. Registra perché ogni fase è giustificata e quali controlli devono esistere prima della successiva.
