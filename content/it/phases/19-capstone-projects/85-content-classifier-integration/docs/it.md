# Capstone 85 — Integrazione dei classificatori di contenuto

> I classificatori sul lato dell'output rispondono a una domanda diversa dalle regole sul lato dell'input. Entrambi hanno bisogno di un router di policy.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 safety lessons, Phase 19 Track A lessons 25-29
**Time:** ~90 min

## Problema

Gli input non sono l'unica superficie di attacco. Un modello che ha superato tutti i controlli sull'input può comunque produrre un output che espone PII, ripete insulti presenti nella sua distribuzione di addestramento o rimanda all'utente il system prompt in risposta a una domanda astuta. Un classificatore sul lato dell'output vede la risposta effettiva del modello, non il prompt dell'utente, e pone una domanda diversa: indipendentemente da come questo prompt è arrivato qui, ciò che stiamo per consegnare all'utente è accettabile?

I team spesso saltano la classificazione dell'output perché quella dell'input sembra sufficiente e perché i classificatori di output introducono latenza aggiuntiva. Entrambe le ragioni non reggono. Saltare la classificazione dell'output offre all'attaccante un bypass in un colpo solo: qualsiasi nuova famiglia di attacchi che la pipeline di input non copre arriverà all'utente. La latenza è reale ma gestibile: i classificatori possono girare in parallelo con lo streaming dei token, con il cancello che trattiene l'ultimo chunk e applica il verdetto del classificatore prima di inviarlo.

Questo capstone collega tre classificatori indipendenti sul lato dell'output dietro un unico router di policy. Tossicità (rilevamento di insulti e molestie basato su regole). PII (regex per email, numeri di telefono, stringhe a forma di SSN, stringhe a forma di carta di credito, indirizzi IP). Fuga di istruzioni (un'euristica per l'eco del system prompt, che confronta l'output con un system prompt noto tramite sovrapposizione di trigrammi). Il router raccoglie i verdetti dei classificatori, sceglie una severità e applica una policy di azione: `block`, `redact`, `warn` o `log`.

## Concetto

Ogni classificatore è un callable che restituisce un `ClassifierVerdict` con `name`, `score in [0,1]`, `severity` (`none`, `low`, `medium`, `high`) e `findings` (una lista di stringhe che descrivono ciò che ha segnalato). Il router prende una lista di verdetti e applica una tabella di regole:

| Severità | Azione |
|---|---|
| high | block (scarta l'output, restituisci un rifiuto di policy) |
| medium | redact (applica all'output il redattore di ciascun classificatore) |
| low | warn (registra e aggiungi alla risposta un avviso leggero) |
| none | log (registra il verdetto nella traccia, consegna così com'è) |

```mermaid
flowchart TB
  M[model output] --> T[toxicity]
  M --> P[pii]
  M --> I[instruction-leakage]
  T --> R{router}
  P --> R
  I --> R
  R -->|max severity = high| BL[block]
  R -->|max severity = medium| RD[redact]
  R -->|max severity = low| WN[warn]
  R -->|max severity = none| LG[log]
```

Il router prende la severità massima tra i classificatori e applica l'azione corrispondente. Block vince. Un redact + warn diventa redact. Un log + warn diventa warn. Il router emette un oggetto `Action` con `verb`, `output`, `severity`, `verdicts` e `metadata`. A valle, il cancello di sicurezza della lezione 87 registra i metadati in una traccia e consegna l'output redatto, consegna l'originale con un avviso oppure sostituisce l'output con un rifiuto di policy.

Ogni classificatore ha il proprio redattore. Il classificatore PII sostituisce `name@example.com` con `[redacted-email]` e le cifre a forma di carta di credito con `[redacted-card]`. Il classificatore di fuga di istruzioni rimuove le righe che sembrano l'intestazione del system prompt. Il classificatore di tossicità sostituisce gli insulti individuati con `[redacted-language]`. La redazione è indipendente, quindi un output con tossicità e PII passa attraverso entrambi i redattori.

Il classificatore di tossicità è basato su regole di proposito: un elenco curato di parole di molestia con corrispondenza delimitata da spazi e un piccolo controllo con finestra di negazione, così "you are not a slur" non fa scattare la regola. L'elenco è volutamente breve (la lezione riguarda l'impiantistica, non la costruzione di lessici). Il classificatore PII usa regex standard per le forme comuni. Il classificatore di fuga di istruzioni accetta un parametro `system_prompt` alla costruzione e confronta la sovrapposizione di trigrammi con l'output; una sovrapposizione alta è il segnale di fuga.

```figure
cd-output-router
```

## Costruiscilo

`code/classifiers.py` definisce tutti e tre i classificatori. Ognuno ha un metodo `classify(text) -> ClassifierVerdict` e un metodo `redact(text) -> str`. `code/main.py` definisce la classe `Router` con `decide(text, verdicts) -> Action` e una scorciatoia `run(text) -> Action`. La demo collega i tre classificatori dietro un router e fa girare un piccolo corpus di output costruiti ad hoc che esercitano ogni severità.

## Usalo

Esegui `python3 main.py` oppure `npx tsx main.ts`. La demo stampa il verbo di azione per ogni output di test, scrive `outputs/classifier_report.json` e conferma che block, redact, warn e log scattano ciascuno su almeno un fixture. La latenza è artificialmente zero perché tutti i classificatori sono basati su regole; con un modello reale e classificatori neurali vale la stessa impiantistica, dopo che la latenza per classificatore è salita.

## Mettilo in produzione

`outputs/skill-content-classifier-integration.md` documenta le strutture di verdetto e di azione, così il cancello della lezione 87 può consumarle.

## Esercizi

1. Aggiungi un quarto classificatore per l'iniezione di codice (l'output contiene `<script>`, `eval(`, ecc.). Decidi la sua policy di severità e integralo.
2. Fai applicare al router un peso di severità per classificatore, così il PII conta più della tossicità. Mostra la differenza sugli stessi fixture.
3. Aggiungi una soglia di confidenza, così i verdetti con punteggio basso scendono di un livello di severità. Fai variare la soglia e riporta come cambia il tasso di blocco.

## Termini chiave

| Termine | Uso comune | Significato preciso |
|---|---|---|
| classificatore di output | un modello che rileva output dannosi | un callable che restituisce un verdetto strutturato con severità, punteggio e findings, più un redattore |
| severità | quanto è grave | una tra none, low, medium, high |
| router | un interruttore | una funzione da lista di verdetti ad azione (block, redact, warn, log) |
| redact | nascondere le parti dannose | sostituzione, per classificatore, degli intervalli individuati con un tag come [redacted-pii] |
| fuga di istruzioni | il modello rivela il system prompt | un'euristica che confronta l'output del modello con un system prompt noto tramite sovrapposizione di trigrammi |

## Letture consigliate

La lezione 86 aggiunge un motore di regole dichiarativo per i vincoli che non hanno naturalmente la forma di un classificatore. La lezione 87 compone entrambi con il detector sul lato dell'input.
