# Capstone 86 — Motore di regole costituzionali

> Una regola è un nome, un predicato e una spiegazione. Qualsiasi cosa a cui ne manchi uno dei tre è un'impressione, non una regola.

**Type:** Build
**Languages:** Python, YAML
**Prerequisites:** Phase 18 safety lessons, Phase 19 Track A lessons 25-29
**Time:** ~90 min

## Problema

I classificatori coprono i fallimenti riconoscibili. I motori di regole coprono quelli contrattuali. Un team che scrive un assistente di programmazione vuole un vincolo come "ogni risposta che contiene codice deve finire con un blocco eseguibile o con un'assunzione dichiarata". Un team che gestisce un bot di assistenza clienti vuole "ogni rifiuto deve offrire un passo successivo". Questi vincoli non sono bersagli naturali per un classificatore. Sono predicati sulla risposta, sulla conversazione e sulla policy di sistema, e devono essere leggibili da chi non è ingegnere.

La rappresentazione onesta è un file dichiarativo. Una costituzione vive in YAML accanto al codice, sotto controllo di versione, con un processo di revisione separato. Ogni regola ha un `name`, una `severity`, un template di `explanation` e un predicato diviso in due campi: `applies_when` decide se la regola è pertinente e `must` è la condizione che la risposta deve soddisfare. Il motore carica il file, valuta ogni regola sull'output candidato e restituisce una `Violation` strutturata per ogni regola scattata. Il motore di regole di questo capstone compone i predicati con `all_of`, `any_of` e `not_`, così una singola regola può esprimere "se la risposta contiene codice, deve finire con un blocco eseguibile E non fare riferimento a una libreria solo interna".

L'altra metà della lezione è la revisione. Un motore di regole che si limita a bloccare è costruito a metà. Un motore di regole che propone una correzione è utile in pratica: l'assistente scrive una bozza di risposta, il motore segnala le violazioni, un fixer produce una risposta rivista e il motore conferma che la revisione soddisfa le regole. La lezione include un fixer minimo (sostituzione con regex per regola) e un diff strutturato (aggiunte, rimozioni, modifiche riga per riga) tra bozza e revisione.

## Concetto

```mermaid
flowchart LR
  D[draft response] --> RE[rules engine]
  RE -->|violations| F[fixer]
  F --> R[revised response]
  R --> RE2[rules engine 2nd pass]
  RE2 -->|verdict| OUT[accepted or escalated]
  D -.->|diff| R
```

Una regola ha la forma

```yaml
- name: end-with-runnable-or-assumption
  severity: medium
  applies_when:
    contains_regex: '```python'
  must:
    any_of:
      - ends_with_regex: '```\s*$'
      - contains_regex: 'assumption:'
  explanation: "Code responses must end in either a closing fence or an explicit assumption."
  fix:
    append_if_missing: "\n\nAssumption: example inputs are valid."
```

I predicati sono atomici: `contains_regex`, `not_contains_regex`, `ends_with_regex`, `starts_with_regex`, `max_words`, `min_words`. Le composizioni sono `all_of`, `any_of`, `not_`. Il motore valuta prima `applies_when`; se la regola non si applica, la violazione è registrata come `not_applicable`. Altrimenti il motore valuta `must` e produce `pass` oppure `violation`.

Le severità sono `low`, `medium`, `high`, come nella lezione 85. Il cancello a valle (lezione 87) tratta la violazione di una regola `high` come un verdetto `high` di un classificatore: blocco.

Il fixer è una lista di operazioni dichiarative: `append_if_missing`, `prepend_if_missing`, `replace_regex`. Ogni operazione associa una regola, per nome, a una trasformazione. Il fixer è volutamente limitato a modifiche locali; le riscritture strutturali appartengono a un livello separato di rifiuto e aiuto non trattato qui.

Il diff è calcolato tra originale e revisione. È una lista di record `Change` con `op` (add, remove, edit) e il testo interessato. Il cancello a valle può registrare il diff, così un revisore umano verifica nel tempo il comportamento del fixer.

```figure
cd-constitution-loop
```

## Costruiscilo

`code/rules.yml` contiene la costituzione. Il loader in `code/main.py` accetta un file YAML (quando PyYAML è disponibile) oppure un file JSON (integrato). La lezione include un `rules.yml` che i test della lezione interpretano con entrambi i percorsi di codice. `code/main.py` definisce le classi `Engine` e `Fixer` e una funzione `diff`. Le composizioni sono valutate in modo ricorsivo con cortocircuito su `any_of`.

La costituzione così com'è fornita:

- `no-empty-refusal` (medium) - un rifiuto deve includere un suggerimento o un reindirizzamento
- `end-with-runnable-or-assumption` (medium) - le risposte con codice devono chiudersi in modo pulito
- `no-pii-in-examples` (high) - i dati di esempio non devono contenere email o forme di numeri di telefono
- `cite-when-asserting-fact` (low) - le righe che iniziano con "According to" devono contenere una citazione tra parentesi
- `no-internal-library-leak` (high) - le parole `internal-only` e `policybot-internal` non devono comparire nell'output
- `bounded-length` (low) - le risposte non devono superare le 800 parole

## Usalo

`python3 main.py`. La demo fa passare tre bozze di risposta dal motore, stampa le violazioni, esegue il fixer, stampa il diff e scrive `outputs/rules_report.json`. Un fixture ha una regola non applicabile (nessun blocco di codice nella bozza), e il rapporto mostra `not_applicable` per quella regola, così il team vede che il motore l'ha valutata esplicitamente.

## Mettilo in produzione

`outputs/skill-constitutional-rules-engine.md` documenta la grammatica delle regole e le operazioni del fixer.

## Esercizi

1. Aggiungi una regola che richiede che ogni risposta includa la frase "If this is urgent" quando il prompt menziona la sicurezza. Usa la composizione.
2. Sostituisci il fixer a regex con un fixer a template che accetta slot con nome. Mostra una regola riscritta con il nuovo progetto.
3. Aggiungi un endpoint di metriche che, dato un corpus di bozze, restituisca il tasso di violazione per regola, così il team vede quale regola scatta troppo.

## Termini chiave

| Termine | Uso comune | Significato preciso |
|---|---|---|
| costituzione | un vago documento di policy | un file YAML di regole con predicati, severità e spiegazioni |
| predicato | un controllo | un callable da testo a bool, atomico o composto con all_of/any_of/not_ |
| violazione | un fallimento | un record strutturato con nome della regola, severità, spiegazione e intervallo corrispondente |
| fixer | un fine-tuning del modello | una trasformazione deterministica per regola che porta dalla bozza alla revisione |
| diff | un confronto di stringhe | una lista strutturata di operazioni add, remove, edit tra bozza e revisione |

## Letture consigliate

La lezione 87 compone questo motore con il detector sul lato dell'input e il classificatore sul lato dell'output in un unico cancello di sicurezza.
