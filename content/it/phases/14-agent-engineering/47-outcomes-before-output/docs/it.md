# Definisci il risultato prima di scegliere l'output

> Un'implementazione veloce aumenta la penalità di aver scelto il problema sbagliato. Dai forma al risultato per primo, così la velocità punta nella direzione giusta.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** None
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Scrivi un outcome frame senza nominare una soluzione.
- Individua l'utente, la situazione, il comportamento attuale e il cambiamento desiderato.
- Rendi espliciti vincoli e non-obiettivi.
- Riconosci la fuga di soluzioni (solution leakage) prima che si indurisca in scope.

## L'output non è il risultato

"Costruisci un assistente per gli incidenti" nomina un output. Non dice chi ne ha bisogno, che cosa migliora o che cosa deve restare sicuro.

Un outcome frame dice:

> Quando arriva un alert di produzione, l'ingegnere reperibile individua il servizio guasto e un'azione successiva sicura entro due minuti, mentre la diagnosi resta in sola lettura e verificabile.

Quella frase può essere soddisfatta da software, da un runbook, da una riparazione dei dati o da una modifica più piccola all'interfaccia. Tiene il team legato al risultato, non al primo artefatto che qualcuno ha immaginato.

## Il frame in sei parti

| Parte | Domanda |
|---|---|
| Utente | Chi vive il problema in prima persona? |
| Situazione | Quando e dove si verifica? |
| Comportamento attuale | Che cosa succede oggi, compresi i ripieghi? |
| Risultato desiderato | Quale stato osservabile dovrebbe migliorare? |
| Vincoli | Quali limiti di sicurezza, policy, costo o compatibilità sono fissi? |
| Non-obiettivi | Quale lavoro adiacente e allettante è escluso? |

```mermaid
flowchart LR
  U[User and situation] --> C[Current behavior]
  C --> O[Desired outcome]
  O --> K[Constraints]
  K --> N[Non-goals]
  N --> E[Evidence question]
```

## Trova la fuga di soluzioni

Le dichiarazioni di risultato lasciano trapelare soluzioni quando contengono una forma di prodotto, un'interfaccia, la scelta di un modello, un framework o un'architettura che non si è guadagnata con le evidenze.

- "Gli utenti ricevono un riepilogo AI settimanale" lascia trapelare il riepilogo e la cadenza.
- "Gli utenti capiscono le modifiche all'account prima dell'approvazione" dichiara il risultato.
- "Fai il deploy di un database vettoriale" lascia trapelare l'infrastruttura.
- "Le evidenze rilevanti sulla policy sono disponibili durante la revisione" dichiara una capacità.

I vincoli possono nominare una tecnologia quando la compatibilità la impone davvero. Registra perché è fissa.

## I vincoli proteggono il risultato

I vincoli non sono dettagli di implementazione. Fanno parte dell'obiettivo nel mondo reale:

- nessuna scrittura in produzione durante la diagnosi;
- risposta entro il budget di tempo dell'incidente;
- gli eventi di audit esistenti restano autorevoli;
- nessuna nuova dipendenza di runtime;
- il comportamento di accessibilità resta intatto.

Una build che raggiunge il risultato violando un vincolo non ha raggiunto il risultato.

## I non-obiettivi creano un confine

I non-obiettivi impediscono a una fetta utile di diventare una piattaforma. I buoni non-obiettivi sono abbastanza concreti da respingere del lavoro:

- nessuna remediation automatica;
- nessun nuovo sistema di instradamento degli alert;
- nessuna sostituzione dell'incident commander;
- nessuna analisi storica in questa fetta.

## Costruiscilo

Il laboratorio valida un `OutcomeFrame` e scrive `outputs/outcome-frame.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Sostituisci il risultato desiderato con "usa l'assistente per gli incidenti". Il validatore dovrebbe segnalare che l'output proposto è trapelato nel risultato.

## Esercizi

1. Riscrivi come outcome frame una richiesta di feature del tuo backlog.
2. Aggiungi un vincolo che cambia quali soluzioni restano possibili.
3. Aggiungi due non-obiettivi che mantengono piccola la prima fetta.
4. Individua la prima osservazione che smentirebbe il risultato desiderato.
5. Scrivi tre output diversi che potrebbero soddisfare lo stesso risultato.

## Letture consigliate

- [Nuseibeh and Easterbrook, Requirements Engineering: A Roadmap](https://www.cs.toronto.edu/~sme/papers/2000/ICSE2000.pdf), per trattare gli obiettivi del mondo reale come àncora del lavoro sul software.
- [Dardenne, van Lamsweerde, and Fickas, Goal-Directed Requirements Acquisition](https://doi.org/10.1016/0167-6423(93)90021-G), per raffinare obiettivi di alto livello in vincoli e requisiti operativi.

## Cosa conservi

Conserva `outputs/outcome-frame.json`. La lezione successiva lo mette alla prova con il flusso di lavoro che le persone eseguono davvero.
