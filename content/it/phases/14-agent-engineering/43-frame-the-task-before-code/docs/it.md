# Inquadra il task prima che l'agent scriva codice

> Un coding agent può implementare in fretta un task chiaro. Può anche implementare in fretta un task poco chiaro. La velocità è la stessa. Il costo no.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lessons 31 and 36
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Trasforma una richiesta in un task frame circoscritto prima di modificare qualsiasi cosa.
- Separa i fatti del repository dalle ipotesi e dalle domande aperte.
- Definisci i percorsi consentiti, i percorsi vietati e le evidenze di accettazione.
- Decidi quando la ricognizione basta per cominciare a lavorare.

## Il fallimento costoso

"Aggiungi la protezione contro le email duplicate" sembra una richiesta precisa, ma non lo è. L'unicità spetta all'API, al servizio di dominio o al database? Il confronto distingue maiuscole e minuscole? Quale forma dell'errore è già pubblica? È consentita una migrazione? Quale test dimostra il comportamento?

Un agent capace colmerà questi vuoti con scelte plausibili. È il caso pericoloso, perché l'implementazione può essere pulita, testata e comunque incompatibile con il sistema.

La prima unità di lavoro di un coding agent non è quindi una modifica. È un task frame sostenuto da evidenze del repository.

## Il task frame

Un frame utile ha sei campi:

| Campo | Domanda |
|---|---|
| Obiettivo | Quale comportamento osservabile deve cambiare? |
| Fatti del repository | Che cosa hai verificato nel codice, nei test, nella configurazione o nella cronologia? |
| Percorsi consentiti | Dove può atterrare la modifica? |
| Percorsi vietati | Che cosa deve restare intatto? |
| Evidenze di accettazione | Quali comandi o osservazioni provano l'obiettivo? |
| Incognite | Quali decisioni richiedono ancora evidenze o un giudizio umano? |

I fatti hanno bisogno di ricevute. "L'API usa 409 per i duplicati" non è un fatto finché non puoi indicare il test o l'handler esistente. Bastano un percorso di file e una riga. Un risultato di comando è meglio quando conta il comportamento.

```mermaid
flowchart LR
  R[Request] --> I[Inspect repository]
  I --> F[Facts with evidence]
  F --> B[Bounded task frame]
  B --> D{Unknown blocks design?}
  D -->|Yes| Q[Ask or investigate]
  D -->|No| P[Plan the change]
```

## La ricognizione è una ricerca di vincoli

Non leggere l'intero repository. Cerca le superfici che vincolano la modifica:

1. Il comportamento attuale e il suo chiamante.
2. Il test esistente più vicino.
3. Il contratto pubblico o la forma serializzata.
4. Le istruzioni di progetto che governano quel percorso.
5. I comandi di build e di verifica.
6. Modifiche simili già completate, che rivelano i pattern locali.

Fermati quando ogni decisione pianificata è sostenuta da evidenze, delegata in modo esplicito o elencata come incognita. Dopo quel punto, leggere ancora è spesso solo un modo di evitare il lavoro.

## Le incognite non sono fallimenti

Un'incognita è un vuoto sotto controllo. Un'ipotesi è una risposta fuori controllo a quel vuoto.

Classifica ogni incognita:

- **Scopribile:** può rispondere il repository o il sistema in esecuzione.
- **Decidibile:** il contratto del task dà all'agent l'autorità di scegliere.
- **Umana:** la scelta cambia il comportamento del prodotto, il costo, il rischio o la compatibilità pubblica.
- **Rinviata:** la scelta è fuori da questa fetta di lavoro e va tra i non-obiettivi.

L'agent dovrebbe proseguire sulle incognite scopribili e delegate. Dovrebbe fermarsi su quelle umane, prima che la scelta resti sepolta nel codice.

## Accettazione prima dell'implementazione

Scrivi la prova prima della patch. La prova può essere:

- un comando di test unitario o di integrazione mirato;
- un percorso nel browser con un viewport indicato e uno stato atteso;
- una richiesta sul wire e il contratto esatto della risposta;
- una misura di prestazioni con una soglia;
- un controllo di scope che conferma che nessun file estraneo è cambiato.

"I test passano" non è un piano di prova. Indica il test autorevole e l'affermazione che sostiene.

## Costruiscilo

Il laboratorio crea un `TaskFrame`, ne valida i confini e le evidenze e scrive `outputs/task-frame.md`.

Esegui dalla directory di questa lezione:

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Rompi l'esempio in quattro modi: togli l'obiettivo, togli la ricevuta di un fatto, fai sovrapporre un percorso consentito e uno vietato, togli il comando di accettazione. Il validatore dovrebbe rifiutare ogni frame per un motivo diverso.

## Usalo in un repository reale

Prima di chiedere a un agent di modificare:

1. Scrivi l'obiettivo come comportamento, non come modifica a un file.
2. Registra due o tre fatti con evidenze esatte.
3. Indica l'insieme più piccolo di percorsi consentiti.
4. Indica in modo esplicito lo spazio negativo.
5. Scrivi il comando o l'osservazione che chiude il task.
6. Elenca le decisioni che non ti sei ancora guadagnato.

Il frame dovrebbe stare in una schermata. Se non ci sta, il task potrebbe contenere più modifiche verificabili in modo indipendente.

## Esercizi

1. Inquadra un bug reale di uno dei tuoi repository senza proporre una soluzione.
2. Trova nel frame un'affermazione che in realtà è un'ipotesi. Sostituiscila con un'evidenza.
3. Aggiungi un'incognita umana la cui risposta cambierebbe il contratto pubblico.
4. Riduci un percorso consentito troppo ampio all'insieme sicuro più piccolo.
5. Aggiungi una ricevuta di scope alle evidenze di accettazione.

## Letture consigliate

- [Nuseibeh and Easterbrook, Requirements Engineering: A Roadmap](https://www.cs.toronto.edu/~sme/papers/2000/ICSE2000.pdf), per ancorare l'implementazione a obiettivi del mondo reale e a vincoli in evoluzione.
- [Yang et al., SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793), per le prove che l'interfaccia intorno a un coding agent ne cambia l'efficacia.

## Cosa conservi

Conserva `outputs/task-frame.md`. È l'input della lezione successiva, in cui il frame diventa un piano di esecuzione sostenuto da evidenze.
