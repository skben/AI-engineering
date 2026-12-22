# Scegli la fetta più piccola in grado di cambiare la decisione

> Essere piccoli è utile solo se si dimostra qualcosa di importante. Una build minuscola che non può cambiare la prossima decisione è semplicemente incompleta.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lesson 49
**Time:** ~65 minutes

## Obiettivi di apprendimento

- Definire una fetta in base alle assunzioni che dimostra.
- Bilanciare valore del risultato, riduzione dell'incertezza, sforzo e conseguenze.
- Preferire evidenze reversibili a un impegno prematuro in produzione.
- Scartare le fette che omettono la parte rischiosa del workflow.

## Verticale significa evidenza da un capo all'altro

Una fetta utile attraversa il workflow reale minimo necessario per osservare un risultato. Può essere ristretta quanto a utenti, dati, durata e capacità. Non dovrebbe essere ristretta eliminando proprio l'incertezza che devi mettere alla prova.

Esempi:

- Un replay in sola lettura su dieci incidenti reali verifica l'identificazione del servizio e la fiducia degli operatori.
- Una dashboard rifinita su dati sintetici può verificare la comprensione, ma non la fattibilità dei dati.
- Un auto-remediator in produzione mette alla prova tutto in una volta, con conseguenze inaccettabili.

## Definisci prima la prova richiesta

Prendi le assunzioni aperte a più alto rischio e trasformale in un insieme di prove richieste. Una fetta candidata è ammissibile solo se copre quell'insieme.

Poi confronta le fette ammissibili su queste dimensioni:

| Dimensione | Direzione |
|---|---|
| Valore del risultato | Più è alto, meglio è |
| Incertezza ridotta | Più è alta, meglio è |
| Sforzo | Meno è, meglio è |
| Conseguenze | Meno sono, meglio è |
| Reversibilità | Più è alta, meglio è |

Il punteggio del laboratorio è volutamente semplice. Il filtro di ammissibilità conta più dell'aritmetica.

```mermaid
flowchart TD
  R[Required proof] --> C1[Candidate slice 1]
  R --> C2[Candidate slice 2]
  R --> C3[Candidate slice 3]
  C1 --> G{Covers all proof?}
  C2 --> G
  C3 --> G
  G -->|No| X[Reject]
  G -->|Yes| S[Compare each candidate slice: evidence gained per unit of effort and risk]
  S --> B[Build one slice]
```

## Falsi minimi comuni

- **Il minimo solo-UI:** elimina l'incertezza sui dati e sull'operatività.
- **Il minimo solo-infrastruttura:** dimostra la possibilità tecnica senza valore per l'utente.
- **Il minimo da percorso felice:** omette l'eccezione che genera la maggior parte del rischio.
- **Il minimo da demo:** produce un artefatto convincente ma nessuna misura ripetibile.
- **Il minimo da piattaforma:** costruisce macchinari riutilizzabili prima che un workflow se li sia guadagnati.

## Aggiungi una regola di arresto

Prima dell'implementazione, scrivi che cosa succede se la fetta fallisce:

- abbandonare il risultato;
- cambiare l'utente o la situazione di riferimento;
- testare un meccanismo diverso;
- raccogliere evidenze migliori;
- restringere ulteriormente l'autorità.

Se ogni esito porta a «continua a costruire», la fetta non è un esperimento.

## Costruiscilo

Il laboratorio filtra i candidati in base alla prova richiesta, assegna un punteggio alle fette ammissibili e scrive `outputs/slice-decision.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Aggiungi un candidato più economico che dimostra una sola assunzione richiesta. Deve restare non ammissibile anche se il suo punteggio numerico è alto.

## Esercizi

1. Progetta tre fette per lo stesso risultato, con diversi livelli di conseguenze.
2. Indica l'insieme delle prove richieste prima di assegnare i punteggi.
3. Rimuovi una capacità preservando l'evidenza decisiva.
4. Aggiungi una regola di arresto per un pilota fallito.
5. Individua un componente di piattaforma riutilizzabile che dovrebbe aspettare fino a dopo la fetta.

## Letture consigliate

- [Barry Boehm, A Spiral Model of Software Development and Enhancement](https://dl.acm.org/doi/10.1145/12944.12948), per far corrispondere ogni ciclo di sviluppo ai rischi che deve risolvere.
- [Lenarduzzi and Taibi, MVP Explained: A Systematic Mapping Study on the Definitions of Minimal Viable Product](https://arxiv.org/abs/1609.07592), per l'ambiguità che circonda «minimo» e «vitale» nella pratica del prodotto software.

## Cosa conservi

Conserva `outputs/slice-decision.json`. Registra perché questa fetta è la più piccola in grado di cambiare la decisione.
