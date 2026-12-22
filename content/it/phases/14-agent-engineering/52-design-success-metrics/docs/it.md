# Progettare le metriche di successo prima che esista il risultato

> La misurazione deve rispondere a una decisione, non decorare una dashboard. Parti dall'obiettivo, ricava le domande, poi scegli le metriche più piccole che rispondono a quelle domande.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lessons 47 and 51
**Time:** ~70 minutes

## Obiettivi di apprendimento

- Ricavare domande e metriche da un obiettivo di risultato.
- Definire soglie, finestre, fonti e direzioni prima di osservare i risultati.
- Affiancare alle metriche di risultato guardrail e contro-metriche.
- Far corrispondere le prove di valutazione alla decisione che la build deve supportare.

## Obiettivo, domanda, metrica

Parti da un obiettivo:

> Ridurre il tempo per identificare il servizio coinvolto senza aumentare le azioni non sicure.

Ricava le domande:

- Quanto velocemente viene identificato il servizio corretto?
- Con che frequenza il servizio identificato è quello giusto?
- La diagnosi resta in sola lettura?
- Il workflow aumenta lo scarto degli alert o il carico di lavoro degli operatori?

Poi scegli le metriche che rendono operative quelle domande.

```mermaid
flowchart LR
  G[Goal] --> Q1[Question about outcome]
  G --> Q2[Question about risk]
  Q1 --> M1[Outcome metric]
  Q2 --> M2[Guardrail metric]
  M1 --> D[Decision rule]
  M2 --> D
```

## Una metrica ha bisogno di un contratto

Ogni metrica ha bisogno di:

| Campo | Esempio |
|---|---|
| Nome | `median_identification_seconds` |
| Direzione | al massimo |
| Soglia | 120 |
| Finestra | dieci replay di incidenti |
| Fonte | log degli eventi del replay |
| Popolazione | ingegneri di reperibilità nel pilot |
| Tipo | risultato o guardrail |

Senza fonte e finestra, un numero non si può riprodurre. Senza soglia, non può guidare una decisione.

## Metrica di risultato, guardrail e contro-metrica

- **Metrica di risultato:** lo stato desiderato è migliorato?
- **Guardrail:** un vincolo fisso è rimasto vero?
- **Contro-metrica:** il miglioramento locale ha spostato costi o danni altrove?

Per un workflow di gestione degli incidenti la velocità non basta. Correttezza, scritture in produzione, carico degli operatori e alert mancati proteggono da un risultato veloce ma non sicuro.

## Prove offline e online

Il replay offline è utile per la ripetibilità e la copertura dei casi limite. Un pilot circoscritto è utile per il comportamento reale, la fiducia e gli effetti sul workflow. Nessuno dei due sostituisce l'altro.

Usa la prova più economica che possa rispondere alla decisione corrente. Non esporre utenti reali solo perché l'implementazione è pronta.

## Decidi prima di misurare

Scrivi i percorsi di successo, fallimento e ambiguità prima di vedere i risultati. Altrimenti il team sposterà la soglia per proteggere la build.

Esempio:

- successo: tasso di servizio corretto di almeno 0.9 e tempo mediano di al massimo 120 secondi;
- fallimento: qualsiasi scrittura in produzione o tasso di correttezza sotto 0.75;
- ambiguo: piccolo miglioramento con ampia varianza, che richiede un set di replay più grande.

## Costruiscilo

Il laboratorio convalida un piano di misurazione, valuta soglie inclusive, registra i valori mancanti e scrive `outputs/measurement-report.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Rimuovi la metrica guardrail e osserva perché il piano diventa non valido anche quando le metriche di risultato restano.

## Esercizi

1. Ricava tre domande da un unico obiettivo di risultato.
2. Aggiungi una contro-metrica che intercetti i costi spostati su un altro ruolo.
3. Definisci fonte, popolazione e finestra per ogni metrica.
4. Scrivi le decisioni di successo, fallimento e ambiguità prima di generare i valori.
5. Individua una metrica facile da raccogliere ma che non può cambiare la decisione. Rimuovila.

## Letture consigliate

- [Basili, Software Modeling and Measurement: The Goal/Question/Metric Paradigm](https://drum.lib.umd.edu/items/8119803a-362b-42ec-b6ce-2311713e7236), per ricavare misurazioni operative da obiettivi espliciti.
- [Basili, Caldiera, and Rombach, The Goal Question Metric Approach](https://www.cs.toronto.edu/~sme/CSC444F/handouts/GQM-paper.pdf), per applicare il metodo come sistema di feedback e miglioramento.

## Cosa conservi

Conserva `outputs/measurement-report.json`. Definisce il gate di evidenza per la fase di prototipo, pilot o produzione.
