# Costruisci un piano di esecuzione sostenuto da evidenze

> Un piano non è una to-do list più bella. È un grafo di dipendenze in cui ogni modifica ha una ragione e ogni nodo terminale ha una prova.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lesson 43
**Time:** ~65 minutes

## Obiettivi di apprendimento

- Converti un task frame in elementi di lavoro con evidenze e prove.
- Modella l'ordine come dipendenze, non come sequenza in prosa.
- Individua fatti mancanti, dipendenze sconosciute e cicli prima di modificare.
- Separa i passi che possono procedere insieme da quelli che devono attendere.

## Perché i piani degli agent falliscono

I piani deboli ripetono la richiesta al futuro:

1. Aggiorna l'API.
2. Aggiungi i test.
3. Aggiorna la documentazione.

Niente in quell'elenco dice che cosa è stato trovato, perché quei file sono quelli giusti, quale contratto cambia per primo o che cosa può avvenire in parallelo. Un agent può seguire ogni passo e creare comunque lavoro da rifare.

Un piano solido assume cinque impegni per ogni elemento di lavoro:

| Impegno | Scopo |
|---|---|
| Identificatore | Riferimento stabile per dipendenze e passaggi di consegne |
| Modifica | La più piccola modifica di comportamento o di contratto |
| Evidenza | Fatti del repository che giustificano la modifica |
| Dipendenze | Il lavoro che deve essere vero per primo |
| Prova | Il controllo esatto che chiude l'elemento |

## Pianifica il contratto prima delle sue implementazioni

Quando più superfici dipendono dallo stesso comportamento, definisci prima il comportamento. Test, implementazione, documentazione e integrazione possono allora condividere un solo contratto, invece di inventarne quattro versioni.

```mermaid
flowchart LR
  C[Contract] --> I[Implementation]
  C --> D[Documentation]
  I --> G[Integration gate]
  D --> G
```

Il grafo mette in luce la concorrenza sicura. Implementazione e documentazione possono procedere insieme, una volta fissato il contratto. L'integrazione attende entrambe.

## Le evidenze cambiano il piano

Le evidenze del repository non sono una decorazione. Devono poter cambiare il lavoro:

- Un helper esistente elimina una nuova astrazione pianificata.
- Un test di compatibilità impone un passo di migrazione.
- Un vincolo di deploy sposta una modifica dello schema in un altro task.
- Un tipo di risposta pubblico cambia l'ordine tra implementazione e documentazione.

Se l'evidenza non può cambiare il piano, probabilmente non è un'evidenza per quella decisione.

## Progetta per l'interruzione

Le sessioni dei coding agent finiscono in modo inatteso. Un piano riprendibile ha elementi di lavoro abbastanza piccoli da permettere a un'altra sessione di stabilire:

- quale elemento è completo;
- quale prova è stata eseguita;
- quali artefatti sono cambiati;
- quali dipendenze ora sono sbloccate;
- qual è il prossimo elemento sicuro.

Non codificare lo stato solo in caselle spuntate dentro una chat. Conserva il piano accanto al lavoro.

## Validazione del piano

Rifiuta il piano prima dell'esecuzione quando:

- un identificatore è duplicato;
- un elemento di lavoro non ha evidenze;
- un elemento di lavoro non ha prove;
- una dipendenza nomina un elemento sconosciuto;
- il grafo contiene un ciclo;
- la prima azione irreversibile avviene prima che sia risolta l'incertezza rilevante.

I primi cinque controlli sono meccanici. L'ultimo richiede giudizio e va segnalato in modo esplicito.

## Costruiscilo

`code/main.py` modella gli elementi di lavoro, ne valida le ricevute, calcola le ondate di esecuzione con un ordinamento topologico e scrive `outputs/evidence-plan.json`.

Esegui:

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

L'esempio produce tre ondate. La definizione del contratto va per prima. Implementazione e documentazione procedono insieme. Il gate di integrazione chiude per ultimo.

## Usalo con un coding agent

Chiedi all'agent di produrre il piano prima di modificare i file. Controlla il piano su tre punti:

1. Ogni affermazione su percorsi e comportamenti ha una ricevuta del repository.
2. Ogni elemento ha un'unica prova di completamento chiara.
3. Il grafo rimanda il lavoro costoso o irreversibile finché non si risolve l'incertezza da cui dipende.

Approva il piano, non una vaga promessa di fare attenzione.

## Esercizi

1. Aggiungi un elemento di migrazione che richiede un'approvazione umana esplicita.
2. Crea un ciclo e spiega il disaccordo di prodotto nascosto dietro di esso.
3. Dividi un elemento che ha due comandi di prova.
4. Aggiungi un elemento di lavoro che può girare nella seconda ondata senza toccare nessuno dei due rami esistenti.
5. Rendi il piano come Markdown, mantenendo JSON come fonte di verità.

## Letture consigliate

- [Nuseibeh and Easterbrook, Requirements Engineering: A Roadmap](https://www.cs.toronto.edu/~sme/papers/2000/ICSE2000.pdf), per il rapporto iterativo tra obiettivi, specifiche, accordo ed evoluzione.
- [Barry Boehm, A Spiral Model of Software Development and Enhancement](https://dl.acm.org/doi/10.1145/12944.12948), per ordinare lo sviluppo intorno alla risoluzione del rischio invece che a una sequenza lineare fissa.

## Cosa conservi

Conserva `outputs/evidence-plan.json`. Nella lezione successiva diventa il contratto di delega.
