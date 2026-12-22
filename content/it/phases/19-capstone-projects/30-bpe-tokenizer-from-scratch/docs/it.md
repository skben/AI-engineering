# Tokenizer BPE da zero

> Byte in ingresso, id in uscita, id di nuovo agli stessi byte. Costruisci il tokenizer da cui parte ancora ogni moderno modello di testo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 04 lessons, Phase 07 transformer lessons
**Time:** ~90 minutes

## Obiettivi di apprendimento
- Addestrare un vocabolario Byte-Pair Encoding da un corpus di testo grezzo, fondendo ripetutamente la coppia di simboli adiacenti più frequente.
- Implementare una tabella di merge deterministica e applicarla a testo nuovo per produrre un flusso di id di sottoparole.
- Fare il round trip di input UTF-8 arbitrario verso gli id e ritorno senza perdita di informazione.
- Riservare e proteggere i token speciali (`<|endoftext|>`, `<|pad|>`) in modo che sopravvivano all'addestramento e alla decodifica.
- Capire perché un alfabeto a livello di byte è la base giusta per un tokenizer general-purpose.

```figure
cap-bpe-merge
```

## Il quadro

Un modello linguistico non vede mai il testo. Vede interi. La mappa da una stringa a una lista di interi e ritorno è il tokenizer. Sbaglia questo livello e ogni curva di loss dell'addestramento misura la cosa sbagliata.

La famiglia dominante di tokenizer di sottoparole per i modelli di testo generali è Byte-Pair Encoding. L'idea è piccola. Parti da un alfabeto noto. Trova la coppia di simboli adiacenti che compare più spesso nel corpus di addestramento. Fondila in un nuovo simbolo. Ripeti finché il vocabolario raggiunge la dimensione obiettivo. Codificare nuovo testo riusa la stessa lista di merge nello stesso ordine.

Costruiremo la variante a livello di byte. L'alfabeto è fatto dei 256 byte grezzi, non dei code point Unicode. È questa scelta che permette al tokenizer di gestire qualsiasi input UTF-8 senza ripiegare su un token sconosciuto.

## La pipeline

```mermaid
flowchart LR
    A[raw corpus text] --> B[byte split per word]
    B --> C[count adjacent pair frequencies]
    C --> D{pair table empty?}
    D -- no --> E[merge most frequent pair]
    E --> F[append merge to merge table]
    F --> G[grow vocabulary by one id]
    G --> C
    D -- yes --> H[final vocab + merges]
    H --> I[encode new text]
    H --> J[decode ids back to bytes]
```

Il lato di addestramento e il lato di inferenza condividono la tabella di merge. Questa condivisione è il contratto. Se cambi l'ordine dei merge in inferenza, decodifichi un flusso di id diverso.

## L'alfabeto di byte

I primi 256 id sono riservati ai byte grezzi da 0x00 a 0xFF. Questo garantisce che ogni stringa di input possa essere espressa nel vocabolario prima che avvenga qualsiasi merge. Dopo il blocco dei byte riserviamo un piccolo intervallo per i token speciali. Il ciclo di addestramento non propone mai quegli id come bersagli di merge perché li teniamo del tutto fuori dal flusso pretokenizzato.

Il pretokenizer divide il corpus sui confini di spazi e punteggiatura prima che lo veda l'addestramento. Senza questa divisione il passo di merge BPE imparerebbe volentieri merge che attraversano i confini di parola e il vocabolario si riempirebbe di intere frasi comuni. Con la divisione, i merge restano dentro una parola e il risultato generalizza.

## Il ciclo di addestramento

A ogni passo di addestramento il ciclo fa tre cose. Percorre ogni parola del corpus e conta quanto spesso compare ogni coppia adiacente di simboli correnti, pesata per quanto spesso compare la parola stessa. Sceglie la coppia con il conteggio più alto. Riscrive ogni occorrenza di quella coppia in un unico nuovo simbolo il cui id è il prossimo slot libero del vocabolario. Poi registra il merge.

```mermaid
sequenceDiagram
    participant Corpus
    participant PairCount
    participant MergeTable
    participant Vocab
    Corpus->>PairCount: count adjacent pairs
    PairCount->>MergeTable: pick top pair (a,b)
    MergeTable->>Vocab: assign new id = a+b
    MergeTable->>Corpus: rewrite every (a,b) to new id
    Corpus->>PairCount: recount for next step
```

Il costo di ogni passo è lineare nella dimensione del corpus espresso come lista di sequenze di simboli. Per un milione di parole e un vocabolario obiettivo di diecimila id il ciclo arriva al completamento in secondi, perché le sequenze di simboli si accorciano man mano che i merge vengono applicati.

## Codificare testo nuovo

L'inferenza non chiama il contatore di merge. Applica la tabella di merge nello stesso ordine in cui è stata appresa. Per una parola nuova il codificatore parte dalla divisione in byte. Scorre la sequenza corrente cercando il merge di rango più basso (il più antico tra quelli applicabili). Esegue quel merge. Scorre di nuovo. Il ciclo termina quando nessun merge della tabella si applica alla sequenza corrente.

L'ordinamento per rango è la proprietà che rende la codifica deterministica e coerente con il comportamento dell'addestramento sullo stesso input. Un merge appreso per primo sta in cima alla tabella e viene applicato per primo. Se due merge potrebbero applicarsi nella stessa posizione, vince quello di rango più basso.

## Token speciali

I token speciali sono id che il flusso di byte non può mai produrre. Li riserviamo a mano. Per questa lezione ne bastano due.

- `<|endoftext|>` separa i documenti durante il pretraining. Dice al modello "qui inizia un nuovo documento, non lasciar filtrare il contesto del precedente".
- `<|pad|>` riempie le sequenze corte in modo che un batch possa essere un tensore rettangolare. La maschera della loss lo nasconde durante l'addestramento.

Il codificatore accetta un flag per consentire i token speciali nell'input. Con il flag spento, le stringhe `<|endoftext|>` e `<|pad|>` vengono tokenizzate come i byte che le compongono. Con il flag acceso, le stringhe letterali vengono mappate ai loro id riservati e non sono soggette ad alcun merge.

## Garanzia di round trip

Codificare e poi decodificare deve restituire esattamente i byte in ingresso. Il decodificatore concatena in ordine l'espansione in byte di ogni id. Poiché ogni id è o un byte grezzo o la concatenazione di due id già noti, l'espansione ricorsiva termina sempre in byte grezzi. La decodifica restituisce poi la stringa UTF-8 che quei byte compongono.

La suite di test di questa lezione verifica quella proprietà su una frase mai vista, su una frase con un'emoji Unicode e su una frase che contiene un token letterale `<|endoftext|>`.

## Cosa non fa questa lezione

Non costruisce un pretokenizer guidato da regex nello stile dei più grandi tokenizer di produzione. Il pretokenizer qui è una piccola divisione su spazi e punteggiatura. Basta a produrre merge sensati su un piccolo corpus di addestramento e il contratto con il resto della catena di lezioni resta lo stesso. La prossima lezione tratta il tokenizer come una scatola nera e costruisce sopra di esso il dataset a finestra scorrevole.

Non parallelizza il contatore di coppie. Un ciclo in Python su un corpus di qualche migliaio di parole finisce in ben meno di un secondo. Per corpus più grandi la mossa ovvia è contare le coppie per parola in parallelo e poi ridurre.

## Come leggere il codice

`main.py` definisce quattro oggetti. `BPETokenizer` tiene il vocabolario, la tabella di merge e la tabella dei token speciali. `train` è il ciclo di addestramento. `encode` è il percorso di inferenza. `decode` è la concatenazione dei byte. La demo in fondo addestra un piccolo tokenizer su un corpus incorporato, codifica una frase tenuta da parte, decodifica gli id e stampa entrambe. I test in `code/tests/test_bpe.py` fissano la proprietà del round trip, la riserva dei token speciali e l'ordine dei merge.

Esegui la demo. Poi cambia nella demo la dimensione obiettivo del vocabolario da 300 a 600 e osserva come cala la lunghezza codificata della frase tenuta da parte. Quella curva è la curva di compressione di BPE.
