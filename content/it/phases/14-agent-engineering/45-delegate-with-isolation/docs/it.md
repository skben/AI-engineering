# Delega il lavoro agli agent con isolamento e contratti di merge

> Gli agent in parallelo fanno risparmiare tempo reale solo quando il lavoro è indipendente. Altrimenti trasformano un task chiaro in un problema di coordinamento, con un tasso di fallimento più rapido.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lessons 39 and 44
**Time:** ~70 minutes

## Obiettivi di apprendimento

- Decidi se la delega è giustificata da una reale indipendenza.
- Dai a ogni worker la proprietà esclusiva dei file e una prova esplicita.
- Calcola le ondate di esecuzione a partire dalle dipendenze.
- Progetta un contratto di merge per combinare in sicurezza il lavoro degli agent.

## Il test del parallelismo

Non delegare solo perché ci sono più agent disponibili. Delega quando almeno una di queste condizioni è vera:

- due indagini possono rispondere a incognite diverse in modo indipendente;
- due implementazioni possiedono file e contratti disgiunti;
- un revisore può ispezionare un artefatto completato senza modificarlo;
- un controllo esterno lento può girare mentre il lavoro locale continua.

Tieni il lavoro seriale quando gli agent hanno bisogno degli stessi file, della stessa decisione irrisolta o dello stesso ambiente mutabile.

## Un'unità di lavoro è un contratto

Ogni unità delegata richiede:

| Campo | Significato |
|---|---|
| Obiettivo | Un unico risultato osservabile |
| Responsabile | Un solo worker che ne risponde |
| Percorsi | Proprietà esclusiva in scrittura |
| Dipendenze | Unità completate richieste prima di iniziare |
| Prova | Evidenza esatta restituita all'integratore |
| Passaggio di consegne | File modificati, decisioni prese, rischio residuo |

"Occupati del backend" non è un'unità di lavoro. "Implementa il controllo dei duplicati in `app/accounts.py` e dimostralo con il test mirato sugli account" lo è.

## L'isolamento ha tre livelli

1. **Isolamento del filesystem:** worktree o sandbox separati evitano modifiche condivise accidentali.
2. **Isolamento della proprietà:** i contratti impediscono a due worker di modificare di proposito lo stesso percorso.
3. **Isolamento dello stato:** log e output separati impediscono a un worker di sovrascrivere le evidenze di un altro.

L'isolamento del filesystem non risolve la proprietà. Due worktree puliti possono comunque produrre progetti in conflitto. Il contratto di merge deve risolvere le interfacce condivise prima che il lavoro cominci.

```mermaid
flowchart TD
  P[Approved plan] --> A[API work unit]
  P --> D[Docs work unit]
  A --> H1[Proof and handoff]
  D --> H2[Proof and handoff]
  H1 --> R[Read-only integration review]
  H2 --> R
  R --> G[Full verification gate]
```

## L'integratore non rifà il lavoro

L'integratore dovrebbe:

1. confermare che ogni passaggio di consegne corrisponda al suo scope assegnato;
2. leggere l'output della prova, non solo il riepilogo del worker;
3. combinare le modifiche nell'ordine delle dipendenze;
4. eseguire il gate completo tra le unità;
5. respingere l'espansione nascosta dello scope;
6. registrare i conflitti come nuove decisioni, non come modifiche silenziose.

Se l'integrazione richiede di riscrivere la maggior parte del risultato di un worker, la scomposizione originale era sbagliata.

## Ruoli umani e ruoli degli agent

La delega non elimina il giudizio umano. L'essere umano resta responsabile delle scelte che cambiano il comportamento pubblico, il rischio, l'autorità o un costo irreversibile. Gli agent possono occuparsi di indagine, implementazione, verifica e revisione circoscritte.

È autonomia calibrata: il sistema concede libertà dove evidenze e rollback sono solidi, e impone un checkpoint dove la conseguenza è alta.

## Costruiscilo

Il laboratorio controlla la sovrapposizione dei percorsi, valida le dipendenze, calcola ondate di esecuzione sicure e scrive `outputs/delegation-plan.json`.

Esegui:

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Cambia l'unità della documentazione in modo che possieda `app/`. Il piano dovrebbe bloccarsi, perché quel percorso genitore si sovrappone all'unità dell'API.

## Esercizi

1. Scomponi una modifica reale in due unità di lavoro indipendenti e un integratore.
2. Trova una divisione parallela proposta che sembra indipendente ma non lo è. Indica la decisione condivisa.
3. Aggiungi un worker di ricerca in sola lettura, il cui output è una tabella di fatti.
4. Aggiungi un gate di merge che confronta l'insieme finale dei file modificati con tutti i contratti delle unità.
5. Definisci una regola di cancellazione per un worker la cui dipendenza diventa non valida.

## Letture consigliate

- [Reid Smith, The Contract Net Protocol](https://doi.org/10.1109/TC.1980.1675516), per un primo trattamento formale dell'allocazione distribuita dei task e della restituzione dei risultati.
- [Eric Horvitz, Principles of Mixed-Initiative User Interfaces](https://dl.acm.org/doi/10.1145/302979.303030), per decidere quando l'automazione deve agire e quando deve restituire il controllo a una persona.

## Cosa conservi

Conserva `outputs/delegation-plan.json`. Registra perché la divisione è sicura, chi possiede ogni percorso e quale prova deve ricevere l'integrazione.
