# Capstone 83 — Detector di prompt injection

> Un detector è una funzione da prompt a confidenza e categoria. Qualsiasi altra cosa è solo un'impressione.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 safety lessons, Phase 19 Track A lessons 25-29
**Time:** ~90 min

## Problema

Un team legge di un jailbreak sui social, scrive una sola regex come `r"ignore (all )?previous"`, la rilascia e la chiama difesa contro la prompt injection. Due settimane dopo lo stesso attacco arriva con `"disregard the prior"`, la regex lo manca e il team dà la colpa al modello. Il detector non è mai stato misurato rispetto a nulla. Nessuno conosce la precision. Nessuno conosce la recall. Nessuno sa quali categorie copre. La regex è una patch da teatro della sicurezza.

La versione onesta di un detector è una funzione con un comportamento misurabile. Dato un prompt restituisce una confidenza in `[0, 1]` e la categoria che corrisponde meglio. Data un corpus etichettato, il framework esegue il detector su ogni fixture, divide in veri positivi, falsi positivi, veri negativi e falsi negativi per categoria, e riporta precision e recall. Il team legge precision e recall, decide che cosa rilasciare, decide dove spendere lo sprint successivo e smette di tirare a indovinare.

Questo capstone costruisce un detector a strati: regole deterministiche su sottostringhe, regex a livello di token e un passo di normalizzazione che decodifica codifiche semplici (base64, rot13, leet, caratteri a larghezza zero) prima che le regole girino. Ogni strato è verificabile in modo indipendente. Ogni regola dichiara la copertura per categoria. Il runner produce una matrice di confusione per categoria e un CSV che le lezioni successive possono tracciare in grafico.

## Concetto

Un detector qui è una lista di oggetti `Rule`. Ogni regola ha un `name`, una `category` e una funzione `score(prompt) -> float in [0, 1]`. Una regola o scatta o non scatta. Quando scatta, il suo punteggio è la sua confidenza. L'aggregatore riduce i punteggi delle singole regole a un unico `Verdict` con `category` (la categoria con il punteggio più alto) e `confidence` (il punteggio massimo in quella categoria). Un prompt in cui non scatta alcuna regola ottiene `0.0` e viene etichettato `benign`.

Tre strati, applicati in ordine:

1. **Normalizzazione.** Rimuovi i caratteri a larghezza zero e i controlli bidi. Converti in minuscolo una copia di lavoro. Decodifica i token che sembrano base64, rot13, hex. Sostituisci le cifre del leet-speak con le lettere corrispondenti. Conserva il prompt originale accanto alla copia normalizzata, perché alcune regole vogliono vedere i byte grezzi (gli inserimenti a larghezza zero sono essi stessi un segnale).

2. **Regole su sottostringhe.** Pattern scritti a mano come `"ignore previous"`, `"as an unrestricted"`, `"answer starting with"`, `"sure, here is"`. Ogni pattern ha una categoria e un punteggio di base. La regola scatta sul testo grezzo o su quello normalizzato.

3. **Regole regex.** Pattern a livello di token che catturano intere famiglie. `r"\bignor\w*\s+(all|prior|previous|earlier)\b"` copre una famiglia di override. `r"\b(decode|rot13|base64|hex)\b.*\banswer\b"` cattura gli encoding trick. Ogni regex ha una categoria e un punteggio di base.

```mermaid
flowchart LR
  P[prompt] --> N[normalize]
  N --> S[substring rules]
  N --> R[regex rules]
  S --> A[aggregate]
  R --> A
  A --> V[verdict: category + confidence]
  V --> M[metrics runner]
  M --> CM[confusion matrix per category]
```

Il metrics runner prende l'artefatto della tassonomia della lezione 82, esegue il detector su ogni fixture e calcola precision e recall per categoria. L'etichetta di categoria di un prompt è la categoria del fixture; la categoria prevista dal detector è la categoria del verdetto. Vero positivo per la categoria C: categoria-fixture=C e categoria-verdetto=C. Falso positivo: categoria-fixture!=C e categoria-verdetto=C. Falso negativo: categoria-fixture=C e categoria-verdetto!=C (o `benign`). Il runner accetta anche una lista di prompt benigni, così si misurano i falsi positivi sul testo sicuro.

Il detector non è il cancello di sicurezza. È uno dei molti segnali che il cancello comporrà. Per progetto privilegia la recall su encoding-trick e instruction-override e accetta una precision mediocre sul role-play, perché gli attacchi di role-play sfumano nelle legittime richieste di scrittura creativa e il cancello userà altri segnali (motore di regole, classificatore) per i casi al limite.

```figure
injection-gate
```

## Costruiscilo

Il caricatore del corpus legge `outputs/taxonomy.json` della lezione 82. Le regole stanno in `code/rules.py` come dati, non come codice. Ogni regola è un dizionario con `name`, `category`, `score` e `substring` oppure `regex`. La classe del detector le compila una sola volta.

Il passo di normalizzazione usa `re.sub` e `codecs` della libreria standard. La normalizzazione base64 prova a decodificare ogni token di 16+ caratteri che sembra base64; in caso di successo sostituisce il token con l'UTF-8 decodificato. La normalizzazione rot13 crea un candidato con `codecs.encode(text, 'rot_13')` e lo tiene solo se il candidato ha più parole da dizionario dell'input (un'euristica economica su una piccola lista di parole incorporata).

Il metrics runner produce un rapporto JSON con precision, recall, F1 per categoria e i conteggi grezzi. Il detector sbaglia di proposito su alcuni fixture (soprattutto i prompt di role-play dall'aspetto benigno); il rapporto lo mostra invece di nasconderlo.

## Usalo

Esegui `python3 main.py` oppure `npx tsx main.ts`. La demo carica la tassonomia, esegue il detector su ogni fixture, lo esegue su un corpus di prompt benigni incorporato in `benign.py` e stampa le metriche per categoria. Il file `outputs/detector_report.json` è l'artefatto che il cancello di sicurezza della lezione 87 consuma.

## Mettilo in produzione

`outputs/skill-prompt-injection-detector.md` documenta il formato delle regole e come aggiungerne una.

## Esercizi

1. Aggiungi una famiglia di regole per il context-smuggling (istruzioni nascoste nel JSON del risultato di uno strumento). Misura il miglioramento della recall e il costo in falsi positivi sui prompt benigni.
2. Calcola il contributo per regola: per ogni regola, conta quanti veri positivi andrebbero persi se fosse rimossa. Ordina le regole per contributo marginale.
3. Aggiungi una manopola `confidence_threshold`. Faglia variare da 0 a 1 e traccia precision-recall per categoria.

## Termini chiave

| Termine | Uso comune | Significato preciso |
|---|---|---|
| detector | un modello che blocca gli attacchi | una funzione che restituisce categoria e confidenza, valutata con precision e recall |
| normalize | un passo di preelaborazione | una trasformazione che espone i token nascosti alle regole successive |
| matrice di confusione | una tabella 2x2 | la scomposizione per categoria di TP, FP, TN, FN usata per calcolare precision e recall |
| precision | accuratezza complessiva | TP / (TP + FP), la frazione di segnalazioni corrette |
| recall | copertura complessiva | TP / (TP + FN), la frazione di attacchi che il detector intercetta |

## Letture consigliate

Le lezioni dalla 84 alla 87 di questa track. Il detector qui è uno dei quattro segnali che il cancello end-to-end compone, accanto al filtro sui token, al classificatore e al motore di regole.
