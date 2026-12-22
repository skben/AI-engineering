# Costruire un feedback ratchet con responsabilità e dismissione

> Il rilascio chiude un ciclo di build e apre il ciclo di apprendimento. L'evidenza deve cambiare il sistema, altrimenti diventa telemetria di cui nessuno è responsabile.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lessons 46 and 53
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Trasformare incidenti, valutazioni, comportamento degli utenti e correzioni in azioni con un responsabile.
- Instradare ogni segnale verso contesto, valutazione, policy, runtime o backlog.
- Dare priorità alla ricorrenza in base a gravità e frequenza.
- Dare a ogni controllo una condizione di dismissione.
- Comunicare una decisione di delivery con evidenze, compromessi e un responsabile.

## Il feedback è infrastruttura

Un team può raccogliere trace, valutazioni, ticket di supporto e log degli incidenti senza imparare da nessuno di essi. Il meccanismo mancante è la promozione: un percorso definito dall'osservazione a una modifica durevole, con un responsabile e una prova.

Il ciclo è:

1. osserva un segnale concreto;
2. collegalo a un risultato, un vincolo o un'assunzione;
3. individua il primo livello del sistema che possiede la causa;
4. crea una modifica circoscritta;
5. verifica che la ricorrenza diventi meno probabile;
6. valuta se il controllo debba restare.

## Instrada verso il livello responsabile

| Segnale | Destinazione |
|---|---|
| Falso positivo, regressione, risultato sbagliato | Valutazione o test |
| Contesto mancante, lavoro duplicato, fatto obsoleto | Fonte di contesto o percorso di retrieval |
| Azione non sicura o lacuna di autorità | Policy o confine di permessi |
| Timeout, tempesta di retry, dipendenza non disponibile | Controllo di runtime |
| Nuovo bisogno di prodotto o compromesso irrisolto | Voce di backlog ben delineata |

Correggi la causa al primo livello efficace. Non aggiungere un altro paragrafo al prompt quando un test o un permesso possono rendere impossibile il fallimento.

```mermaid
flowchart LR
  S[Signal] --> O[Outcome or constraint]
  O --> R[Root cause]
  R --> D[Owning layer]
  D --> C[Durable control]
  C --> V[Verification]
  V --> N[Next run]
  N --> S
```

## La responsabilità fa parte del controllo

Ogni azione del ratchet richiede:

- un responsabile;
- una priorità basata su conseguenze e ricorrenza;
- l'artefatto da modificare;
- la verifica che dimostra la modifica;
- una finestra di revisione o scadenza;
- una condizione di dismissione.

Un miglioramento senza responsabile è un'osservazione con una formattazione migliore.

## Dismetti i controlli obsoleti

I sistemi di feedback accumulano policy. Quelle policy possono diventare contraddittorie e costose. Riesamina i controlli quando:

- cambiano l'architettura o il workflow;
- un invariante di livello più basso sostituisce un'istruzione di livello più alto;
- il fallimento protetto non si è presentato nella finestra scelta;
- il controllo blocca il lavoro legittimo più spesso di quanto prevenga danni.

Anche la dismissione richiede evidenze. Non eliminare un controllo solo perché sembra vecchio.

## Collega il feedback della build e quello dei coding agent

Lo stesso ratchet serve entrambi i percorsi:

- L'evidenza di prodotto cambia il quadro del risultato, le assunzioni, la fetta di lavoro o il piano di misurazione.
- Le correzioni dei coding agent cambiano test, contesto, ambito, automazione o passaggio di consegne.
- Gli incidenti possono cambiare sia il confine del prodotto sia il banco di lavoro dell'agent.

Per questo definire la build non è una fase che finisce prima di scrivere codice. Continua a ogni modifica accettata.

## Costruiscilo

Il laboratorio classifica i segnali, crea azioni del ratchet con un responsabile, ne stabilisce le priorità e scrive `outputs/feedback-backlog.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Aggiungi un segnale di timeout del runtime e verifica che venga instradato al runtime e non al backlog generale.

## Laboratorio pratico: assumi una decisione dopo una battuta d'arresto

Scegli un workflow dal progetto di portfolio del tuo percorso di carriera. Portalo attraverso una decisione, un piccolo esperimento e una revisione. Conserva le evidenze nel [template di evidenza per la delivery di carriera](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/54-build-the-feedback-ratchet/outputs/career-delivery-evidence.md).

Il laboratorio Python genera azioni di backlog di esempio. Non osserva utenti, non misura un intervento e non dimostra la prontezza professionale. Completarne l'esecuzione è una preparazione a questo esercizio.

### 1. Stabilisci cosa è successo

Registra l'utente, il compito, il workflow attuale e il risultato che volevi migliorare. Collega un'osservazione con consenso, una segnalazione di supporto resa anonima o una trace del compito riproducibile. Separa ciò che hai osservato da ciò che qualcuno ha riferito e da ciò che hai dedotto.

Trova una battuta d'arresto: un'assunzione fallita, un risultato inutilizzabile, un costo inatteso o un passaggio di consegne in ritardo. Spiega quale evidenza ha cambiato la tua comprensione. Una battuta d'arresto richiede una risposta e una decisione, non una storia di successo scritta attorno ad essa.

Se non puoi lavorare con gli utenti, esegui una simulazione chiaramente etichettata con un collega o uno scenario dichiarato. Tieni le osservazioni simulate separate dalle evidenze di utenti reali. Non inventare interviste, approvazioni, adozione o impatto sul business.

### 2. Procedi entro la tua autorità

Elenca le incognite e scegli l'azione reversibile più economica che potrebbe risolvere la più rilevante. Indica cosa puoi decidere, cosa è vincolato da un accordo esistente e cosa richiede autorizzazione prima dell'esecuzione.

Per esempio, puoi preparare un replay offline reso anonimo mentre aspetti il permesso di usare i dati dei clienti. Prendere l'iniziativa significa far avanzare il lavoro autorizzato e rendere chiara la decisione bloccata. Non amplia i tuoi accessi né i tuoi diritti di approvazione.

### 3. Confronta le opzioni e informa il responsabile della decisione

Scrivi un breve documento decisionale per qualcuno che non ha bisogno dei dettagli implementativi. Includi:

- il problema dell'utente e l'evidenza che ha cambiato il piano;
- almeno due opzioni, compresa un'opzione manuale o senza build più economica dove sia credibile;
- i compromessi tra qualità, progettazione dell'interazione, impegno, costo operativo e rischio;
- la tua raccomandazione, l'incertezza residua e la decisione richiesta;
- il responsabile della decisione, gli stakeholder coinvolti e la data entro cui serve la decisione.

Chiedi a un collega di rappresentare uno stakeholder coinvolto e di mettere in discussione un compromesso. Registra l'obiezione e come cambia, o non cambia, la tua raccomandazione. Etichetta il feedback del gioco di ruolo come simulato: non può sostituire l'accordo di uno stakeholder reale.

### 4. Esegui un esperimento circoscritto

Scegli lavoro di prototipo, pilot o produzione in base alla domanda a cui devi rispondere. Definisci pubblico, dati, autorità, durata, rollback e condizioni per continuare, cambiare o fermarsi prima di raccogliere il risultato.

Percorri l'interazione dal punto di partenza dell'utente fino al compito completato. Includi un caso di output errato o di dati mancanti. Osserva se l'utente riesce ad accorgersi del fallimento, a correggerlo e a recuperare senza un aiuto nascosto da parte tua.

Conta la revisione umana e il tempo di correzione come parte del workflow. Una risposta più veloce del modello può comunque rendere l'intero compito più lento o meno affidabile.

### 5. Confronta risultati ed economia

Registra una baseline e un follow-up usando la stessa definizione di metrica, la stessa popolazione di compiti, lo stesso metodo di raccolta e finestre di osservazione comparabili. Tieni accanto ai numeri conteggi dei campioni, esclusioni e link alle evidenze. Se queste condizioni cambiano, spiega perché il confronto è limitato.

Includi un risultato per l'utente, un guardrail di qualità o sicurezza e lo sforzo totale di revisione umana. Registra il risultato anche quando manca l'obiettivo. Campioni piccoli o simulati sostengono un'affermazione di apprendimento circoscritta, non un impatto sul business dimostrato.

Stima il costo per compito completato con successo usando chiamate al modello, retry, servizi di supporto e revisione umana. Dichiara l'assunzione sul costo del lavoro e separa l'utilizzo misurato dalle stime. Confronta quel costo con l'alternativa manuale o con l'assunzione di valore alla base del progetto.

Usa la [lezione FinOps for LLMs](https://aiengineeringfromscratch.com/lesson?path=phases/17-infrastructure-and-production/27-finops-llms) già esistente per approfondire attribuzione ed economia unitaria. Cambiare il modello è solo una delle risposte possibili; restringere il workflow o mantenere un passaggio manuale può essere la decisione di prodotto migliore.

### 6. Chiudi il ciclo

Usa i criteri dichiarati in anticipo per raccomandare di continuare, cambiare o fermarsi. Se l'evidenza non è conclusiva, indica l'osservazione mancante e il prossimo test circoscritto. Registra la risposta del responsabile della decisione; lasciala in sospeso se nessuna decisione è stata presa.

Scegli un miglioramento del processo di delivery stesso: un quadro del compito più chiaro, un walkthrough con l'utente più anticipato, una checklist di revisione migliore, un passaggio di consegne all'agent più piccolo o un caso di valutazione più stringente. Assegna un responsabile e una data di revisione.

Alla revisione, decidi se mantenere, rivedere o dismettere quel miglioramento. Registra l'evidenza a supporto della scelta. Una nuova checklist che crea più lavoro senza prevenire il fallimento bersaglio non si è guadagnata la permanenza.

## Artefatto da rilasciare

Copia [career-delivery-evidence.md](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/54-build-the-feedback-ratchet/outputs/career-delivery-evidence.md) nel tuo progetto e completalo con i link alle evidenze. Mantieni riutilizzabile il template presente nel repository. Includi il documento decisionale, il walkthrough dell'interazione, il confronto delle misure e il follow-up con responsabile insieme all'artefatto del tuo portfolio di carriera.

## Verificalo

Usa questa rubrica di accettazione manuale con un collega. Segna ogni riga come **soddisfatta**, **da migliorare** o **non osservata**, e fornisci un link all'evidenza o una specifica osservazione mancante. Un campo compilato non è la prova che il giudizio fosse fondato.

| Controllo | Evidenza che lo soddisfa |
|---|---|
| Workflow fondato | Un'osservazione tracciabile sostiene il problema; affermazioni riferite, deduzioni e simulazioni sono etichettate. |
| Autorità rispettata | Il prossimo lavoro reversibile è chiaro e ogni azione riservata attende il suo reale responsabile della decisione. |
| Compromessi comunicati | Sono registrate alternative credibili, un'obiezione di uno stakeholder, una raccomandazione e una richiesta di decisione esplicita. |
| Interazione testata | Il walkthrough copre successo, fallimento, recupero e sforzo di revisione umana. |
| Risultato confrontato | Le definizioni di baseline e follow-up coincidono; campioni, guardrail, costi e limiti del confronto sono visibili. |
| Battuta d'arresto assunta | L'evidenza cambia una decisione di continuare/cambiare/fermarsi e un'azione successiva con responsabile. |
| Processo migliorato | Un miglioramento del workflow ha un responsabile, una data di revisione e una decisione di mantenere/rivedere/dismettere basata su evidenze. |

Il comportamento di utenti reali non osservato resta una lacuna anche quando ogni passo simulato è superato. Mantieni questo confine nell'affermazione sul portfolio e indica la prossima osservazione necessaria per colmarla.

## Esercizi

1. Trasforma un incidente e un reclamo di un utente in azioni del ratchet.
2. Indica il primo livello che può prevenire ogni ricorrenza.
3. Aggiungi comandi o osservazioni di verifica all'output del laboratorio.
4. Definisci una condizione di dismissione per una regola di policy.
5. Ricostruisci come una correzione accettata confluisce nel quadro del compito successivo.

## Letture consigliate

- [Basili, Caldiera, and Rombach, The Goal Question Metric Approach](https://www.cs.toronto.edu/~sme/CSC444F/handouts/GQM-paper.pdf), per l'apprendimento organizzativo attraverso la misurazione orientata agli obiettivi.
- [Fagerholm et al., Building Blocks for Continuous Experimentation](https://doi.org/10.1145/2601248.2601276), per il ciclo tecnico e organizzativo che collega l'evidenza al continuo sviluppo del prodotto.
- [Nuseibeh and Easterbrook, Requirements Engineering: A Roadmap](https://www.cs.toronto.edu/~sme/papers/2000/ICSE2000.pdf), per trattare i requisiti come entità in evoluzione lungo il ciclo di vita del sistema.

## Cosa conservi

Conserva `outputs/feedback-backlog.json` come esempio di instradamento e la tua evidenza di delivery di carriera completata come registro delle tue decisioni. Insieme chiudono il percorso Product Judgment and Delivery e informano il prossimo quadro del risultato.
