# Scopri il flusso di lavoro che le persone eseguono davvero

> I requisiti non aspettano in una riunione di essere raccolti. Sono sparsi tra azioni, ripieghi, registrazioni e disaccordi.

**Type:** Learn + Build
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 lesson 47
**Time:** ~70 minutes

## Obiettivi di apprendimento

- Modella il flusso di lavoro attuale come azioni ordinate, con evidenze.
- Separa l'osservazione diretta dal comportamento riferito o dedotto.
- Individua attriti, passaggi di consegne, autorità e stato nascosto.
- Tieni visibili le affermazioni incerte invece di trasformarle in requisiti.

## Parti dal sistema attuale

Non cominciare chiedendo quali feature vogliono le persone. Comincia ricostruendo che cosa succede adesso.

Per ogni passo, registra:

| Campo | Esempio |
|---|---|
| Attore | Ingegnere reperibile |
| Innesco | Arriva un alert di produzione |
| Azione | Apre l'alert, poi cerca nei dashboard |
| Input | Payload dell'alert e registro dei deploy |
| Output | Servizio candidato e responsabile |
| Attrito | Cambi di contesto tra tre strumenti |
| Autorità | L'incident commander approva una scrittura |
| Evidenza | Registrazione dello schermo, log dell'incidente, runbook |

Il flusso di lavoro è più grande dello schermo. Include attese, copia e incolla, canali laterali, approvazioni, recupero dagli errori e i passi che le persone hanno smesso di notare.

## Le evidenze hanno una forza

Usa una semplice scala delle evidenze:

1. **Comportamento diretto:** osservazione, traccia, registrazione o evento di sistema.
2. **Artefatto:** ticket, runbook, log, modulo o output completato.
3. **Comportamento riferito:** una persona descrive che cosa fa.
4. **Inferenza:** il team conclude che cosa probabilmente succede.

Tutte e quattro possono essere utili. Solo le prime due provano direttamente il comportamento attuale. Etichetta le altre, così la fiducia non si gonfia in silenzio.

```mermaid
flowchart TD
  T[Trigger] --> A1[Actor action]
  A1 --> H[Handoff]
  H --> A2[Next actor action]
  A2 --> O[Outcome]
  E1[Direct evidence] -.supports.-> A1
  E2[Artifact] -.supports.-> H
  E3[Reported behavior] -.supports.-> A2
```

## Cerca quattro cose

- **Attrito:** sforzo ripetuto, ritardo, reinserimento o recupero.
- **Stato nascosto:** fatti custoditi nella memoria, in chat o in appunti personali.
- **Autorità:** la persona o il sistema autorizzati a fare una modifica rilevante.
- **Eccezioni:** il caso in cui il flusso normale smette di essere normale.

Le feature AI spesso falliscono nei passaggi di consegne e nelle eccezioni, perché l'unico percorso progettato era quello felice.

## Non annullare il disaccordo con la media

Due utenti possono eseguire flussi di lavoro diversi per buone ragioni. Conserva le varianti finché non capisci se rappresentano:

- ruoli diversi;
- livelli di rischio diversi;
- processo ereditato e processo attuale;
- differenze di competenza;
- un vero disaccordo di policy.

Un flusso di lavoro mediato può non descrivere nessuno.

## Costruiscilo

Il laboratorio conserva le evidenze di ogni passo del flusso di lavoro, ne valida ordine e confidenza, calcola il rapporto di evidenza diretta e scrive `outputs/workflow-evidence.json`.

```bash
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover code/tests -v
```

Aggiungi un percorso di eccezione in cui manca il registro dei deploy. Lascia intatto l'ordine principale e registra dove comincia il ramo.

## Esercizi

1. Ricostruisci un flusso di lavoro da un log senza intervistare nessuno.
2. Intervista un utente e segna ogni affermazione che manca ancora di evidenza diretta.
3. Aggiungi un confine di autorità e un passo di recupero da un fallimento.
4. Modella due varianti del flusso di lavoro senza unirle.
5. Individua una feature proposta che elimina un passo visibile ma lascia intatto il lavoro nascosto.

## Letture consigliate

- [Nuseibeh and Easterbrook, Requirements Engineering: A Roadmap](https://www.cs.toronto.edu/~sme/papers/2000/ICSE2000.pdf), in particolare per il modo in cui tratta l'elicitazione come interpretazione, modellazione e validazione, e non come semplice raccolta.
- [Gotel and Finkelstein, An Analysis of the Requirements Traceability Problem](https://doi.org/10.1109/ICRE.1994.292398), per la difficoltà di preservare il legame tra i requisiti e le loro fonti.

## Cosa conservi

Conserva `outputs/workflow-evidence.json`. Nella lezione successiva trasforma attrito osservato e incertezza in una mappa delle ipotesi.
