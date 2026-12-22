# Scrivi specifiche che preservino il giudizio

> Una buona specifica fissa invarianti ed evidenze e lascia aperte le scelte implementative reversibili. È un confine decisionale, non una sceneggiatura.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lesson 50
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Separare risultato, invarianti, esempi, non-obiettivi e prova.
- Classificare le decisioni come bloccate, delimitate o delegate.
- Preservare il giudizio dell'agent dove le scelte sono economiche e reversibili.
- Richiedere checkpoint umani dove cambiano le conseguenze o il comportamento pubblico.

## Due pessimi estremi

Un task sottospecificato chiede a un agent di indovinare il sistema. Un task sovraspecificato gli chiede di trascrivere un design che potrebbe essere già sbagliato.

Il giusto mezzo è un contratto eseguibile:

| Superficie | Scopo |
|---|---|
| Risultato | L'esito osservabile |
| Invarianti | Condizioni che devono restare sempre vere |
| Esempi | Casi concreti che rivelano l'intento |
| Non-obiettivi | Comportamenti adiacenti esclusi di proposito |
| Politica decisionale | Quali scelte sono bloccate, delimitate o delegate |
| Prova | Evidenza richiesta prima del completamento |

## Tre modalità decisionali

- **Bloccata:** l'agent non deve scegliere. Si usa per compatibilità pubblica, autorità, sicurezza, costi irreversibili o un impegno di prodotto.
- **Delimitata:** l'agent può scegliere entro limiti espliciti. Si usa per budget di ricerca, numero di retry, dipendenze ammesse o una famiglia nota di interfacce.
- **Delegata:** l'agent possiede la scelta e deve spiegarla. Si usa per la struttura locale, i nomi, i refactoring reversibili e i dettagli implementativi.

```mermaid
flowchart LR
  D[Decision] --> C{Consequence and reversibility}
  C -->|High consequence| L[Locked]
  C -->|Known safe range| B[Bounded]
  C -->|Cheap and reversible| A[Delegated]
  L --> H[Human checkpoint]
  B --> P[Agent proposes within limits]
  A --> I[Agent implements and proves]
```

## Specifica il comportamento con gli esempi

Gli esempi comprimono l'intento meglio degli aggettivi. «Utile», «robusto» e «pronto per la produzione» non sono eseguibili. Un piccolo insieme di esempi normali, limite, di fallimento e vietati dà a chi costruisce e a chi verifica qualcosa di concreto.

Gli esempi non sostituiscono le invarianti. Un solo caso che passa non può dimostrare una regola di sicurezza universale.

## La prova deve corrispondere all'affermazione

- Un unit test dimostra il contratto di una funzione locale.
- Un wire test dimostra il comportamento di serializzazione e trasporto.
- Un percorso nel browser dimostra un tragitto dell'interfaccia.
- Un insieme di replay dimostra il comportamento su casi rappresentativi.
- Un audit log dimostra che i confini di autorità hanno tenuto.

Non accettare un livello inferiore come prova di un'affermazione di livello superiore.

## Preserva le incognite di proposito

Una specifica può dire: «l'implementazione può scegliere qualsiasi fonte in sola lettura che risponda entro il budget di tempo». Non è vaghezza. È una decisione delegata voluta, con un confine e una prova.

Le specifiche dovrebbero evolvere quando cambiano le evidenze. Conserva il motivo delle scelte bloccate e delimitate, così i team successivi potranno rivederle senza dover fare archeologia.

## Costruiscilo

Il laboratorio valida ogni superficie del contratto, controlla le modalità decisionali e scrive `outputs/executable-specification.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Sposta la decisione sulla scrittura in produzione da bloccata a delegata. Spiega perché lo schema accetta il valore ma il rischio di prodotto no.

## Esercizi

1. Converti un ticket del backlog nelle sei superfici della specifica.
2. Sostituisci tre istruzioni implementative con un'invariante e due esempi.
3. Classifica ogni decisione e giustifica ogni scelta bloccata o delimitata.
4. Aggiungi una ricevuta di prova per ogni invariante.
5. Rimuovi un vincolo privo di evidenza o di motivazione legata al rischio.

## Letture consigliate

- [Nuseibeh and Easterbrook, Requirements Engineering: A Roadmap](https://www.cs.toronto.edu/~sme/papers/2000/ICSE2000.pdf), per il rapporto tra obiettivi, specifiche precise, validazione, accordo ed evoluzione.
- [Zave and Jackson, Four Dark Corners of Requirements Engineering](https://doi.org/10.1145/237432.237434), per separare assunzioni ambientali, requisiti e specifiche.
- [Gotel and Finkelstein, An Analysis of the Requirements Traceability Problem](https://doi.org/10.1109/ICRE.1994.292398), per preservare il motivo per cui esiste un requisito e la sua origine.

## Cosa conservi

Conserva `outputs/executable-specification.json`. Diventa il contratto condiviso da coding agent e revisori umani.
