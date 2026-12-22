# Trasforma ogni correzione all'agent in un miglioramento del sistema

> Una correzione che vive solo in chat sistema una sola esecuzione. Una correzione promossa a test, confine, esempio o strumento migliora tutte le esecuzioni successive.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lessons 37 to 41
**Time:** ~65 minutes

## Obiettivi di apprendimento

- Converti le correzioni all'agent in controlli duraturi.
- Colloca ogni controllo nel livello più precoce in grado di impedire che il problema si ripeta.
- Deduplica le lezioni ripetute con impronte stabili.
- Ritira i controlli che non proteggono più da un rischio reale.

## Le correzioni sono evidenze

Quando dici a un agent "non modificare quel file", hai capito che il confine dello scope non era eseguibile. Quando dici "questa forma dell'output è sbagliata", hai capito che mancava un esempio o un test. Quando il setup fallisce di nuovo, hai capito che la conoscenza dell'ambiente va messa in automazione.

Tratta la correzione come un'osservazione sul sistema di lavoro, non come un fallimento nella scrittura del prompt.

## Promuovi al livello efficace più precoce

Usa questo ordine:

| Fallimento ricorrente | Destinazione duratura |
|---|---|
| Risultato errato o regressione | Test o valutazione |
| Azione fuori scope o non sicura | Policy di scope o di permessi |
| Errore ripetuto di setup o di comando | Automazione o strumento |
| Errore ripetuto nel formato dell'output | Esempio canonico più validatore |
| Convenzione locale ambigua | Istruzione con un controllo di scenario |
| Disaccordo di prodotto | Registro di decisione umana |

I controlli più precoci costano meno. Un tipo che impedisce uno stato non valido è più forte di un commento di revisione che lo coglie più tardi. Un test mirato è più forte di un paragrafo che chiede all'agent di ricordare.

```mermaid
flowchart LR
  O[Observed correction] --> C[Find root cause]
  C --> T{Earliest owner}
  T --> E[Example or type]
  T --> V[Test or evaluation]
  T --> S[Scope or policy]
  T --> A[Automation]
  T --> H[Human decision]
  E --> N[Next run starts stronger]
  V --> N
  S --> N
  A --> N
  H --> N
```

## Il registro del cricchetto

Registra:

- sintomo;
- causa radice;
- conseguenza;
- numero di ricorrenze;
- controllo scelto;
- verifica del controllo;
- responsabile;
- data in cui rivederlo o ritirarlo.

Non promuovere ogni preferenza occasionale. Promuovi una correzione quando la ricorrenza o la conseguenza giustificano una complessità permanente.

## Separa la causa dal sintomo

"L'agent ha modificato il README" è un sintomo. Tra le possibili cause:

- il task consentiva la radice del repository;
- la documentazione era considerata implicitamente sicura;
- il piano accorpava implementazione e documentazione;
- due worker avevano proprietà sovrapposte.

Ogni causa richiede un controllo diverso. Una regola che si limita a ripetere il sintomo fallirà nel caso successivo, appena un po' diverso.

## Anche i controlli decadono

I vecchi controlli possono entrare in conflitto, appesantire il contesto e codificare un sistema che non esiste più. Ogni regola promossa ha bisogno di un controllo di ritiro. Rimuovila o riscrivila quando:

- l'architettura sottostante è cambiata;
- un controllo eseguibile più forte l'ha sostituita;
- il fallimento non si è ripresentato in una finestra di tempo significativa;
- il controllo crea più attrito del rischio che previene.

L'obiettivo non è il file di istruzioni più lungo. È il sistema più piccolo che preservi il giudizio conquistato con fatica.

## Costruiscilo

Il laboratorio classifica le correzioni, le promuove a controlli, calcola le impronte dei duplicati e scrive `outputs/feedback-ratchet.json`.

Esegui:

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Aggiungi due correzioni formulate in modo diverso ma con la stessa causa. Migliora la normalizzazione finché non collassano in un unico controllo, senza far collassare fallimenti non correlati.

## Esercizi

1. Prendi cinque correzioni da una recente sessione di coding e classifica i loro veri responsabili.
2. Sostituisci una regola in prosa con un test eseguibile.
3. Aggiungi una ponderazione per la conseguenza, così che una prima occorrenza grave possa essere promossa subito.
4. Aggiungi un responsabile e una data di ritiro all'output del laboratorio.
5. Rivedi un'istruzione esistente per l'agent e cancellala solo dopo aver dimostrato che esiste un controllo più forte.

## Letture consigliate

- [Basili, Caldiera, and Rombach, The Goal Question Metric Approach](https://www.cs.toronto.edu/~sme/CSC444F/handouts/GQM-paper.pdf), per trasformare gli obiettivi in domande e misure operative.
- [Shinn et al., Reflexion](https://arxiv.org/abs/2303.11366), per usare le tracce di feedback e migliorare le decisioni successive senza cambiare i pesi del modello.
- [Madaan et al., Self-Refine](https://arxiv.org/abs/2303.17651), per feedback iterativo e revisione dentro il ciclo di un task.

## Cosa conservi

Conserva `outputs/feedback-ratchet.json`. È il capo duraturo del percorso di Agent-Assisted Engineering e l'input per le future modifiche al workbench.
