# Python per l'AI engineering

> Quasi tutto il codice di questo corso usa lo stesso piccolo insieme di idiomi Python. Imparalo qui, prima che le lezioni di matematica e sui modelli lo diano per scontato.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Dev Environment, Python Environments
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Leggere e scrivere gli idiomi usati dalla maggior parte del codice del corso, dall'unpacking e dalle f-string fino alle dataclass e alle comprehension.
- Individuare tre errori Python che producono risultati sbagliati senza alcun messaggio di errore: liste condivise, default mutabili e generatori esauriti.
- Costruire, con la sola libreria standard, un loader per CSV e JSON, uno split con seed e un generatore di mini-batch.
- Scrivere prodotto scalare, media e deviazione standard in Python puro, e misurarne velocità e uso di memoria.
- Spiegare perché un ciclo in Python puro su dei numeri è lento, e come il broadcasting di NumPy sposta il ciclo nel codice compilato.

## Il problema

Le lezioni successive a questa fase usano Python semplice per la matematica e per i modelli. Dei 541 file Python delle lezioni, 276 importano `dataclasses`. Inoltre, 187 file chiamano `random.seed` o creano un generatore `random.Random`. Se questi idiomi ti sono nuovi, finisci per leggere la sintassi quando vorresti leggere la matematica.

Python ha anche comportamenti che producono risultati sbagliati senza alcun messaggio di errore. Due nomi possono riferirsi alla stessa lista, quindi una modifica fatta attraverso un nome cambia anche l'altro. Un argomento di default conserva il suo valore da una chiamata all'altra. Un generatore è vuoto dopo un passaggio, quindi una seconda epoch di addestramento non riceve dati e la loss non cambia.

L'ultimo problema è la velocità. Sul nostro portatile di test, un ciclo in Python puro su un milione di float ha richiesto circa 30 millisecondi. NumPy ha calcolato lo stesso prodotto scalare in meno di un millisecondo. Devi conoscerne il motivo, per poter scegliere tra un ciclo chiaro e un'operazione su array.

## Il concetto

### Che cosa usa il codice del corso

Abbiamo analizzato tutti i 541 file Python in `phases/*/*/code/` con il modulo `ast`. La tabella conta i file che usano ciascun costrutto almeno una volta. I conteggi si riferiscono al giorno in cui abbiamo scritto questa lezione e cambiano man mano che si aggiungono lezioni.

| Costrutto | File | Quota |
|-----------|-------|-------|
| Definizioni di funzione | 541 | 100% |
| `if __name__ == "__main__":` | 529 | 98% |
| f-string | 517 | 96% |
| Unpacking di tuple | 448 | 83% |
| Classi | 379 | 70% |
| List comprehension | 375 | 69% |
| Type hint sulle funzioni | 342 | 63% |
| Generator expression | 326 | 60% |
| Slice | 314 | 58% |
| `lambda` | 175 | 32% |
| `try` ed `except` | 120 | 22% |
| Istruzioni `with` | 96 | 18% |
| Dict comprehension | 93 | 17% |
| Funzioni generatrici con `yield` | 14 | 3% |

Gli import mostrano quali moduli standard contano. Dei 541 file, 340 iniziano con `from __future__ import annotations` e 276 importano `dataclasses`. I moduli `math`, `random` e `json` compaiono rispettivamente in 187, 175 e 126 file. Il modulo `collections` compare in 70 file, mentre `itertools` compare solo in 4.

Nessuna lezione chiama `map()` o `filter()`. Quel lavoro lo fanno le comprehension. Le chiamate a `sorted`, `min`, `max` o `.sort` con una funzione `key=` compaiono in più di 140 file. Questa lezione dedica più tempo agli idiomi in cima a queste liste.

### I nomi si riferiscono a oggetti

In Python una variabile è un nome che si riferisce a un oggetto. L'assegnazione lega un nome a un oggetto. Non copia l'oggetto. Quando due nomi si riferiscono alla stessa lista, una modifica fatta attraverso uno dei due nomi è visibile attraverso entrambi. Numeri, stringhe e tuple non possono cambiare, quindi per loro questa regola non crea problemi. Liste, dict e set possono cambiare, quindi fai una copia quando ti serve una versione indipendente.

### Una lista contiene puntatori, un array contiene numeri

Una lista Python non memorizza direttamente i numeri. Memorizza puntatori, e ogni puntatore si riferisce a un oggetto Python completo. In una build a 64 bit di CPython, ogni puntatore occupa 8 byte e ogni oggetto `float` occupa 24 byte. Un array NumPy `float64` memorizza i valori grezzi da 8 byte uno accanto all'altro, in un unico blocco di memoria.

```mermaid
graph LR
    subgraph PY["Python list of 3 floats"]
        L["list object<br/>3 pointers, 8 bytes each"] --> F1["float object<br/>24 bytes"]
        L --> F2["float object<br/>24 bytes"]
        L --> F3["float object<br/>24 bytes"]
    end
    subgraph NP["NumPy float64 array of 3 values"]
        A["one data block<br/>3 values, 8 bytes each"]
    end
```

Un ciclo su una lista fa molto lavoro per ogni elemento. L'interprete esegue un'istruzione di bytecode alla volta. Per ogni elemento segue un puntatore e controlla il tipo di ciascun operando. Poi chiama il codice di moltiplicazione dei float e crea un oggetto float Python per contenere il risultato.

NumPy esegue la stessa aritmetica in un ciclo di codice compilato sui valori grezzi. Controlla il tipo di dato una sola volta per tutto l'array e non crea alcun oggetto Python per ciascun elemento. Il codice vettorizzato descrive una sola operazione su un intero array, come `(x - mean) / std`, e il ciclo lo esegue una libreria. Le funzioni vettoriali di questa lezione seguono questa regola. Ciascuna esegue una sola operazione su array, così più avanti puoi sostituirla con una sola chiamata NumPy.

### Una lista contiene tutti gli elementi, un generatore uno solo

Una list comprehension costruisce tutti gli elementi prima che venga eseguita la riga successiva. Un generatore costruisce un elemento ogni volta che il chiamante chiede il successivo. La memoria di una lista cresce con il numero di elementi. La memoria di un generatore resta più o meno la stessa per qualunque numero di elementi.

Un generatore può essere eseguito una sola volta. Dopo l'ultimo elemento solleva `StopIteration` a ogni richiesta, quindi un secondo ciclo `for` su di esso non riceve alcun elemento. Il codice di addestramento legge il dataset una volta per epoch, quindi deve creare un nuovo generatore per ogni epoch.

Le funzioni generatrici sono rare nel codice delle lezioni. I data loader usati dalle lezioni di deep learning sono iterabili di batch, quindi l'idea è presente in ogni ciclo di addestramento. La figura mostra i due approcci sulle stesse otto righe.

```figure
s0-list-vs-generator
```

## Gli idiomi che ti servono

Ogni blocco di questa sezione funziona da solo. Salvalo in un file ed eseguilo con `python3`. I blocchi richiedono Python 3.11 o successivo, la versione che abbiamo installato nella lezione sull'ambiente di sviluppo.

### 1. Valori, collezioni e unpacking

Python ha quattro collezioni predefinite. Impara quando usare ciascuna.

| Tipo | Esempio | Ordinata | Modificabile | Uso tipico nel corso |
|------|---------|---------|------------|---------------------------|
| `list` | `[0.5, 1.2]` | Sì | Sì | Campioni, loss, pesi |
| `tuple` | `(32, 784)` | Sì | No | Shape, record fissi, chiavi di dict |
| `dict` | `{"lr": 0.01}` | Ordine di inserimento | Sì | Configurazioni, vocabolari, righe JSON |
| `set` | `{"cat", "dog"}` | No | Sì | Token unici, controlli di sovrapposizione |

Questo blocco mostra che l'assegnazione non copia una lista.

```python
weights = [0.5, -1.2, 3.0]
alias = weights
alias[0] = 99.0
print(weights)

independent = list(weights)
independent[1] = 0.0
print(weights, independent)

grid = [[0] * 3] * 2
grid[0][0] = 1
print(grid)

grid = [[0] * 3 for _ in range(2)]
grid[0][0] = 1
print(grid)
```

```text
[99.0, -1.2, 3.0]
[99.0, -1.2, 3.0] [99.0, 0.0, 3.0]
[[1, 0, 0], [1, 0, 0]]
[[1, 0, 0], [0, 0, 0]]
```

L'espressione `[[0] * 3] * 2` crea una lista esterna con due riferimenti alla stessa lista interna. La comprehension crea una nuova lista interna per ogni riga. La fase di matematica costruisce matrici a partire da liste, quindi usa la forma con la comprehension.

L'unpacking assegna gli elementi di una sequenza a più nomi in una sola riga. Un nome con l'asterisco raccoglie gli elementi rimanenti. Una f-string inserisce in una stringa il valore di un'espressione, con un formato opzionale dopo i due punti.

```python
shape = (32, 784)
batch_size, n_features = shape
first, *middle, last = [1, 2, 3, 4, 5]
x, y = 1.0, 3.0
x, y = y, x

config = {"lr": 0.01, "epochs": 5}
config["seed"] = 7
tokens = ["the", "cat", "sat", "on", "the", "mat"]
vocab = set(tokens)

print(batch_size, n_features, first, middle, last, x, y)
print(config.get("momentum", 0.9), "cat" in vocab, len(vocab))
print(f"lr={config['lr']:.0e} loss={0.123456:.3f} n={60_000:,} {batch_size=}")
```

```text
32 784 1 [2, 3, 4] 5 3.0 1.0
0.9 True 5
lr=1e-02 loss=0.123 n=60,000 batch_size=32
```

`dict.get` restituisce un valore di default quando la chiave manca. Il test `in` su un set richiede più o meno lo stesso tempo per qualunque dimensione del set. La forma `{batch_size=}` stampa il nome e il valore, cosa utile durante il debug.

Una slice `a[start:stop:step]` include `start` ed esclude `stop`. Gli indici negativi contano dalla fine. Una slice di una lista è una nuova lista, quindi una slice di una lista grande copia tutti i suoi puntatori.

```python
tokens = ["<s>", "the", "cat", "sat", "on", "the", "mat", "</s>"]
print(tokens[1:-1])
print(tokens[:3], tokens[-3:])
print(tokens[::2])
print(tokens[::-1][:2])
windows = [tokens[i:i + 3] for i in range(len(tokens) - 2)]
print(len(windows), windows[0])
```

```text
['the', 'cat', 'sat', 'on', 'the', 'mat']
['<s>', 'the', 'cat'] ['the', 'mat', '</s>']
['<s>', 'cat', 'on', 'mat']
['</s>', 'mat']
6 ['<s>', 'the', 'cat']
```

### 2. Comprehension

Una comprehension costruisce una lista, un dict o un set a partire da un iterabile in una sola espressione. Si legge come la matematica che descrive.

```python
scores = [0.91, 0.42, 0.77, 0.15, 0.66]
labels = [1 if s >= 0.5 else 0 for s in scores]
high = [s for s in scores if s > 0.6]
squares = {i: i * i for i in range(4)}
lengths = {len(word) for word in ["a", "bb", "cc", "ddd"]}
sum_sq = sum(s * s for s in scores)

matrix = [[1, 2, 3], [4, 5, 6]]
transposed = [list(column) for column in zip(*matrix)]
flat = [v for row in matrix for v in row]

print(labels, high, squares, lengths, round(sum_sq, 4))
print(transposed, flat)
```

```text
[1, 0, 1, 0, 1] [0.91, 0.77, 0.66] {0: 0, 1: 1, 2: 4, 3: 9} {1, 2, 3} 2.0555
[[1, 4], [2, 5], [3, 6]] [1, 2, 3, 4, 5, 6]
```

Un `if` finale tiene solo alcuni elementi. L'espressione prima di `for` può essere un'espressione condizionale, `a if condition else b`. Due clausole `for` vengono eseguite nello stesso ordine di due cicli annidati.

Le parentesi tonde creano una generator expression. In `sum(s * s for s in scores)`, `sum` legge un quadrato alla volta e Python non costruisce alcuna lista. In `zip(*matrix)`, l'asterisco passa ogni riga come argomento separato e `zip` accoppia gli elementi che si trovano nella stessa posizione.

### 3. Funzioni, argomenti e closure

Un valore di default rende un argomento opzionale. Un argomento keyword nomina il parametro al momento della chiamata. Un `*` da solo nella lista dei parametri rende keyword-only i parametri che seguono.

```python
def clip(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def train(data, *, lr=0.01, epochs=3):
    return f"{len(data)} samples, lr={lr}, epochs={epochs}"


def make_scaler(factor):
    def scale(values):
        return [v * factor for v in values]
    return scale


print(clip(1.7), clip(-3.0, low=-1.0), clip(0.4, high=0.3))
print(train([1, 2, 3], lr=0.1))
to_percent = make_scaler(100)
print(to_percent([0.25, 0.5]))
```

```text
1.0 -1.0 0.3
3 samples, lr=0.1, epochs=3
[25.0, 50.0]
```

Con gli argomenti keyword-only, una chiamata come `train(data, 0.1, 3)` solleva `TypeError`. Il chiamante deve scrivere `lr=0.1`, quindi due numeri non possono scambiarsi di posto per sbaglio.

La funzione interna `scale` usa `factor` dalla funzione che l'ha creata. Python conserva `factor` per tutto il tempo in cui `scale` esiste. Una funzione che conserva variabili della funzione che l'ha creata è una closure. Lo standardizzatore in Costruiscilo usa una closure per conservare le statistiche di addestramento.

Una `lambda` è una funzione senza nome composta da una sola espressione. Il codice del corso la usa soprattutto come funzione `key=`, come mostra la parte 8.

Python valuta un valore di default una sola volta, quando esegue l'istruzione `def`. Ogni chiamata che usa il default riceve lo stesso oggetto.

```python
def add_bad(item, bucket=[]):
    bucket.append(item)
    return bucket


def add_good(item, bucket=None):
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket


add_bad("a")
print(add_bad("b"))
add_good("a")
print(add_good("b"))
```

```text
['a', 'b']
['b']
```

Usa `None` come default per una lista, un dict o un set. Crea il nuovo oggetto dentro la funzione.

### 4. Classi e dataclass

Il decoratore `@dataclass` scrive `__init__`, `__repr__` e `__eq__` a partire dai campi annotati. Con `frozen=True` l'oggetto non può cambiare dopo la creazione, e puoi usarlo come chiave di un dict o inserirlo in un set.

```python
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Example:
    features: tuple[float, ...]
    label: int


@dataclass
class TrainConfig:
    lr: float = 0.01
    epochs: int = 5
    hidden: list[int] = field(default_factory=lambda: [64, 32])

    def describe(self):
        return f"lr={self.lr} epochs={self.epochs} hidden={self.hidden}"


ex = Example((1.5, 2.0), 1)
print(ex)
print(ex == Example((1.5, 2.0), 1), len({ex, Example((1.5, 2.0), 1)}))
print(TrainConfig(epochs=10).describe())
try:
    ex.label = 0
except AttributeError as err:
    print(type(err).__name__)
```

```text
Example(features=(1.5, 2.0), label=1)
True 1
lr=0.01 epochs=10 hidden=[64, 32]
FrozenInstanceError
```

`field(default_factory=...)` dà a ogni istanza una nuova lista. Risolve dentro una dataclass il problema del default condiviso visto nella parte 3.

I metodi speciali collegano una classe alla sintassi di Python. `len(ds)` chiama `__len__`, e `ds[2]` chiama `__getitem__`.

```python
class SquaresDataset:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if not 0 <= index < self.n:
            raise IndexError(index)
        return index, index * index


ds = SquaresDataset(4)
print(len(ds), ds[2])
print(list(ds))
```

```text
4 (2, 4)
[(0, 0), (1, 1), (2, 4), (3, 9)]
```

Il ciclo `for` dentro `list(ds)` funziona senza un metodo `__iter__`. Python chiama `__getitem__` con 0, 1, 2 e così via finché non riceve `IndexError`. I dataset map-style di PyTorch usano gli stessi due metodi, `__len__` e `__getitem__`.

### 5. Iteratori e generatori

Un iterabile è qualunque oggetto accettato da un ciclo `for`. `iter()` ne ottiene un iteratore, e `next()` chiede all'iteratore un elemento. Quando l'iteratore non ha più elementi, solleva `StopIteration`. Un ciclo `for` chiama `next()` al posto tuo e si ferma a `StopIteration`.

```python
numbers = [10, 20, 30]
it = iter(numbers)
print(next(it), next(it), next(it))
try:
    next(it)
except StopIteration:
    print("no more items")


def countdown(n):
    while n > 0:
        yield n
        n -= 1


gen = countdown(3)
print(type(gen).__name__)
print(list(gen))
print(list(gen))
```

```text
10 20 30
no more items
generator
[3, 2, 1]
[]
```

Una funzione con `yield` nel corpo è una funzione generatrice. Chiamarla non esegue nulla del suo codice e restituisce un oggetto generatore. Ogni `next()` esegue il corpo fino al `yield` successivo e si ferma lì. Il secondo `list(gen)` è vuoto perché il primo ha esaurito il generatore.

Un generatore può leggere un file una riga alla volta.

```python
import os
import tempfile


def read_rows(path):
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split(",")
        for line in fh:
            yield dict(zip(header, line.rstrip("\n").split(",")))


with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "rows.csv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("x,label\n")
        fh.writelines(f"{i * 0.5},{i % 2}\n" for i in range(5))
    rows = read_rows(path)
    print(next(rows))
    print(sum(1 for _ in rows))
```

```text
{'x': '0.0', 'label': '0'}
4
```

`read_rows` tiene in memoria una sola riga del file alla volta. È il `read_rows` della figura. Divide sulle virgole per tenere breve l'esempio. I file CSV reali possono contenere virgole dentro campi tra virgolette, quindi Costruiscilo usa il modulo `csv`.

```python
import sys

as_list = [i * i for i in range(1_000_000)]
as_generator = (i * i for i in range(1_000_000))
print(sys.getsizeof(as_list), sys.getsizeof(as_generator))
print(sum(as_list) == sum(as_generator))
```

Su CPython a 64 bit, la lista riporta circa 8 MB e il generatore circa 200 byte. `sys.getsizeof` conta solo i puntatori della lista, e gli oggetti interi usano altra memoria. Costruiscilo misura il picco reale con `tracemalloc`, che abbiamo usato nella lezione su debugging e profiling.

### 6. Context manager ed eccezioni

Un'istruzione `with` esegue il codice di preparazione, poi il suo corpo e infine il codice di pulizia. La pulizia viene eseguita anche quando il corpo solleva un'eccezione. L'oggetto file restituito da `open()` è un context manager che chiude il file.

Nella lezione su debugging e profiling abbiamo scritto una classe `Timer` con `__enter__` e `__exit__`. Il decoratore `contextlib.contextmanager` crea lo stesso tipo di oggetto a partire da un generatore. Il codice prima di `yield` è la preparazione, e il blocco `finally` è la pulizia.

```python
import time
from contextlib import contextmanager


@contextmanager
def timer(label):
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"{label}: {(time.perf_counter() - start) * 1000:.1f} ms")


def parse_label(text):
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"label must be an integer, got {text!r}") from None


with timer("sum of squares"):
    total = sum(i * i for i in range(200_000))

print(parse_label("3"))
try:
    parse_label("cat")
except ValueError as err:
    print("rejected:", err)
```

```text
sum of squares: 9.4 ms
3
rejected: label must be an integer, got 'cat'
```

Il tempo sulla tua macchina sarà diverso. Nella clausola `except` indica l'eccezione esatta che ti aspetti, come `ValueError` o `KeyError`. Una clausola `except:` senza tipo di eccezione gestisce anche `KeyboardInterrupt`, quindi Ctrl+C può non riuscire a fermare un ciclo che la contiene. Solleva un'eccezione con un messaggio chiaro quando l'input è sbagliato. Aggiungi `from None` quando il tuo messaggio sostituisce il traceback originale.

### 7. Type hint, moduli e la guardia main

I type hint dicono a chi legge che cosa riceve e che cosa restituisce una funzione. Python non li controlla durante l'esecuzione. Un type checker, come mypy, li legge prima che il codice venga eseguito.

```python
from __future__ import annotations

from collections.abc import Iterable, Sequence


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean() needs at least one value")
    return sum(values) / len(values)


def count_tokens(docs: Iterable[str]) -> int:
    return sum(len(doc.split()) for doc in docs)


def main() -> None:
    print(mean([1.0, 2.0, 4.0]))
    print(count_tokens(["the cat sat", "on the mat"]))
    print(mean.__annotations__)


if __name__ == "__main__":
    main()
```

```text
2.3333333333333335
6
{'values': 'Sequence[float]', 'return': 'float'}
```

Con `from __future__ import annotations`, Python memorizza ogni hint come stringa, come mostra l'ultima riga. `Sequence` indica qualunque oggetto con `len()` e indici, come una lista o una tupla. `Iterable` indica qualunque oggetto accettato da un ciclo `for`. Molti file del corso importano gli stessi nomi da `typing`, e funziona allo stesso modo.

Ogni file `.py` è un modulo. Quando esegui un file con `python3 file.py`, Python imposta il suo `__name__` a `"__main__"`. Quando un altro file lo importa, `__name__` è il nome del modulo. La guardia chiama `main()` solo nel primo caso. Grazie alla guardia, i test in `code/tests/` possono importare `main.py` senza avviare la demo.

### 8. File, JSON, CSV e ordinamento

`pathlib.Path` unisce i percorsi con `/` e può leggere o scrivere un intero file con una sola chiamata. Specifica sempre `encoding="utf-8"`, perché la codifica di default dipende dal sistema operativo.

```python
import csv
import json
import tempfile
from pathlib import Path

rows = [
    {"text": "great movie", "label": 1, "score": 0.93},
    {"text": "boring plot", "label": 0, "score": 0.12},
    {"text": "fine acting", "label": 1, "score": 0.58},
]

with tempfile.TemporaryDirectory() as tmp:
    json_path = Path(tmp) / "reviews.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    from_json = json.loads(json_path.read_text(encoding="utf-8"))

    csv_path = Path(tmp) / "reviews.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["text", "label", "score"])
        writer.writeheader()
        writer.writerows(rows)
    with csv_path.open(newline="", encoding="utf-8") as fh:
        from_csv = list(csv.DictReader(fh))

print(from_json == rows)
print(from_csv[0])

by_score = sorted(rows, key=lambda r: r["score"], reverse=True)
print([r["text"] for r in by_score])
print(max(rows, key=lambda r: r["score"])["text"])
print([r["text"] for r in sorted(rows, key=lambda r: (-r["label"], r["text"]))])
```

```text
True
{'text': 'great movie', 'label': '1', 'score': '0.93'}
['great movie', 'fine acting', 'boring plot']
great movie
['fine acting', 'great movie', 'boring plot']
```

JSON mantiene i numeri come numeri. CSV restituisce ogni campo come stringa, quindi devi convertire ciascun campo. Apri i file CSV con `newline=""`, come indica la documentazione di `csv`.

Una funzione `key=` restituisce il valore che Python confronta per ciascun elemento. `sorted`, `min` e `max` la accettano tutte. Una chiave tupla ordina per il primo valore e usa il secondo solo in caso di parità. Il segno meno mette prima l'etichetta più grande. L'ordinamento di Python è stabile, quindi gli elementi con chiavi uguali mantengono il loro ordine originale.

### 9. Conteggi, raggruppamenti e strumenti per iteratori

Questi due moduli contengono le strutture dati e gli strumenti per iteratori che liste e dict semplici non ti danno.

```python
from collections import Counter, defaultdict, deque
from itertools import chain, islice, product

labels = ["cat", "dog", "cat", "bird", "cat", "dog"]
counts = Counter(labels)
print(counts.most_common(2))

positions = defaultdict(list)
for i, label in enumerate(labels):
    positions[label].append(i)
print(dict(positions))

recent = deque(maxlen=3)
for loss in [2.0, 1.5, 1.2, 1.1, 0.9]:
    recent.append(loss)
print(list(recent), round(sum(recent) / len(recent), 3))

print(list(product([0.1, 0.01], [16, 32])))
print(list(chain([1, 2], [3], [4, 5])))
print(list(islice(range(100), 5, 10)))
```

```text
[('cat', 3), ('dog', 2)]
{'cat': [0, 2, 4], 'dog': [1, 5], 'bird': [3]}
[1.2, 1.1, 0.9] 1.067
[(0.1, 16), (0.1, 32), (0.01, 16), (0.01, 32)]
[1, 2, 3, 4, 5]
[5, 6, 7, 8, 9]
```

`Counter` conta elementi hashable, come etichette o token. `defaultdict(list)` crea una lista vuota la prima volta che usi una nuova chiave, quindi un ciclo di raggruppamento non ha bisogno di controllare la chiave. `deque(maxlen=3)` rimuove l'elemento più vecchio quando ne aggiungi un quarto, il che ti dà una finestra mobile sulle loss recenti. `enumerate` restituisce ogni elemento con il suo indice.

`product` restituisce ogni combinazione dei suoi input, cioè una griglia di iperparametri. `chain` concatena iterabili uno dopo l'altro. `islice` prende una slice di qualunque iteratore, generatori compresi. Il generatore di mini-batch in Costruiscilo usa `islice`.

### 10. Perché i cicli sui numeri sono lenti

Il modulo `dis` stampa le istruzioni di bytecode che l'interprete esegue per una funzione.

```python
import dis


def dot(a, b):
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


dis.dis(dot)
```

Le istruzioni da `FOR_ITER` fino al salto che torna lì vengono eseguite una volta per ogni elemento. Sono circa dieci istruzioni per ogni moltiplicazione e somma. I nomi esatti delle istruzioni cambiano tra le versioni di Python.

Un ciclo diventa più veloce quando meno passi vengono eseguiti come bytecode. Le funzioni predefinite come `sum`, `map` e `zip` sono scritte in C. Costruiscilo misura questo effetto in Python puro, e Usalo sposta l'intero ciclo in NumPy.

## Costruiscilo

Ora costruisci i pezzi che serviranno alle lezioni successive. La versione completa è `code/main.py`, e `code/tests/test_main.py` la testa. Ogni blocco qui sotto funziona da solo.

### Passo 1: un tipo record e un loader di dataset

Il loader legge un file CSV o un file JSON in un'unica forma: una tupla di feature float e un'etichetta intera.

```python
import csv
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    features: tuple[float, ...]
    label: int


def row_to_record(row, names, label_field="label"):
    if label_field not in row:
        raise ValueError(f"row has no {label_field!r} field: {row}")
    if set(row) != {*names, label_field}:
        raise ValueError(f"row fields {list(row)} do not match {[*names, label_field]}")
    return Record(tuple(float(row[name]) for name in names), int(row[label_field]))


def load_records(path, label_field="label"):
    path = Path(path)
    if path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    else:
        raise ValueError(f"unsupported file type: {path.suffix!r}")
    if not rows:
        return []
    names = [key for key in rows[0] if key != label_field]
    return [row_to_record(row, names, label_field) for row in rows]


with tempfile.TemporaryDirectory() as tmp:
    csv_path = Path(tmp) / "data.csv"
    csv_path.write_text("x1,x2,label\n1.5,60,1\n1.8,82.5,0\n", encoding="utf-8")
    json_path = Path(tmp) / "data.json"
    json_path.write_text('[{"x1": 1.5, "x2": 60, "label": 1}]', encoding="utf-8")
    print(load_records(csv_path))
    print(load_records(json_path))
```

```text
[Record(features=(1.5, 60.0), label=1), Record(features=(1.8, 82.5), label=0)]
[Record(features=(1.5, 60.0), label=1)]
```

La prima riga stabilisce i nomi delle feature e il loro ordine. `DictReader` e `json.loads` mantengono le chiavi nell'ordine del file, e un dict mantiene l'ordine in cui le chiavi sono state aggiunte. Lo standard JSON non definisce un ordine per le chiavi di un oggetto, quindi `row_to_record` legge ogni riga per nome, nell'ordine della prima riga. Un'etichetta mancante, una feature mancante o in più, oppure un tipo di file sconosciuto sollevano `ValueError` con un messaggio, così un file difettoso blocca l'esecuzione fin dall'inizio. `main.py` contiene anche `save_records`, che scrive gli stessi due formati.

### Passo 2: uno split train/test con seed

```python
import random


def train_test_split(items, test_fraction=0.2, seed=0):
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction}")
    if len(items) < 2:
        raise ValueError(f"need at least 2 items to split, got {len(items)}")
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    n_test = min(max(1, round(len(items) * test_fraction)), len(items) - 1)
    test = [items[i] for i in order[:n_test]]
    train = [items[i] for i in order[n_test:]]
    return train, test


items = list(range(10))
print(train_test_split(items, seed=1))
print(train_test_split(items, seed=1) == train_test_split(items, seed=1))
print(train_test_split(items, seed=2)[1])
print(items)
```

```text
([9, 7, 5, 3, 0, 4, 1, 2], [6, 8])
True
[5, 9]
[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

`random.Random(seed)` crea un generatore di numeri casuali privato. `random.seed(seed)` reimposta l'unico generatore globale condiviso da tutti i moduli, quindi una chiamata in un'altra libreria può cambiare la tua sequenza. Nel corso, 100 file di lezione chiamano `random.seed` e 96 creano `random.Random`. Nel codice nuovo usa il generatore privato.

La funzione mescola una lista di indici, quindi la lista in input resta invariata. Lo stesso seed dà sempre lo stesso split. Ogni parte tiene almeno un elemento, quindi una lista con meno di 2 elementi solleva `ValueError`. Dividi i dati prima di qualunque passo che impari da essi, come la standardizzazione. Nella lezione su debugging e profiling abbiamo visto che la sovrapposizione tra dati di train e di test produce score di test troppo alti.

### Passo 3: un generatore di mini-batch

```python
from itertools import islice


def batches(items, batch_size, drop_last=False):
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    return _batch_iter(iter(items), batch_size, drop_last)


def _batch_iter(iterator, batch_size, drop_last):
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch or (drop_last and len(batch) < batch_size):
            return
        yield batch


print(list(batches(range(10), 4)))
print(list(batches(range(10), 4, drop_last=True)))
squares = (i * i for i in range(7))
print([len(b) for b in batches(squares, 3)])

for epoch in range(2):
    sizes = [len(b) for b in batches(range(10), 4)]
    print(f"epoch {epoch}: {sizes}")
```

```text
[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
[[0, 1, 2, 3], [4, 5, 6, 7]]
[3, 3, 1]
epoch 0: [4, 4, 2]
epoch 1: [4, 4, 2]
```

`islice` prende fino a `batch_size` elementi dall'iteratore. `batches` ha bisogno solo di `iter()`, quindi accetta liste, file e altri generatori. L'ultimo batch è più piccolo quando la lunghezza non è un multiplo della dimensione del batch. `drop_last=True` elimina quel batch, per un modello che richiede una shape del batch fissa.

Il lavoro è diviso in due funzioni perché una funzione generatrice non esegue codice fino al primo `next()`. Con il controllo dentro il generatore, `batches(data, 0)` ritornerebbe senza errori. L'errore arriverebbe più tardi, dall'interno del ciclo di addestramento. La funzione esterna è una funzione normale, quindi controlla subito l'argomento. Il ciclo sulle epoch chiama di nuovo `batches()` a ogni epoch, perché un generatore restituisce i suoi elementi una sola volta.

### Passo 4: matematica vettoriale e uno standardizzatore

```python
import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mean(values):
    if not values:
        raise ValueError("mean() needs at least one value")
    return sum(values) / len(values)


def std(values):
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def make_standardizer(rows):
    columns = list(zip(*rows))
    means = [mean(c) for c in columns]
    scales = [s if s > 0 else 1.0 for s in (std(c) for c in columns)]

    def standardize(row):
        return [(v - m) / s for v, m, s in zip(row, means, scales, strict=True)]

    return standardize


print(dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
print(mean(values), std(values))

train_rows = [(1.0, 100.0), (2.0, 300.0), (3.0, 500.0)]
standardize = make_standardizer(train_rows)
print([[round(v, 3) for v in standardize(r)] for r in train_rows])
print([round(v, 3) for v in standardize((4.0, 700.0))])
```

```text
32.0
5.0 2.0
[[-1.225, -1.225], [0.0, 0.0], [1.225, 1.225]]
[2.449, 2.449]
```

Con `strict=True`, `zip` solleva `ValueError` quando i due vettori hanno lunghezze diverse. Senza, `zip` si ferma alla fine dell'input più corto e restituisce una risposta sbagliata senza alcun errore. L'argomento `strict` richiede Python 3.10 o successivo.

`std` divide per `n`, quindi dà la deviazione standard della popolazione, come fa `statistics.pstdev`. Dividi per `n - 1` quando stimi la dispersione di una popolazione più ampia a partire da un campione.

`make_standardizer` è una closure. Calcola una sola volta medie e deviazioni standard dalle righe di addestramento, e `standardize` le conserva. Applichi la stessa funzione alle righe di test, così i dati di test non influiscono sulle statistiche. Una colonna costante ha deviazione standard 0, quindi per essa lo standardizzatore usa una scala pari a 1.

### Passo 5: un'esecuzione completa

`code/main.py` collega i pezzi. Crea 400 record da due cluster, li salva come CSV e JSON e ricarica entrambi i file. Poi divide i record, adatta lo standardizzatore sullo split di addestramento e calcola i centroidi delle classi a partire da batch di 48.

Un classificatore nearest-centroid memorizza il vettore medio delle feature di ciascuna classe. Predice la classe la cui media è più vicina all'input. `fit_centroids` somma le righe un batch alla volta, quindi non ha mai bisogno di tenere in memoria l'intero training set. `predict` usa `min()` con una funzione `key=` per trovare il centroide più vicino.

```bash
python3 phases/00-setup-and-tooling/13-python-for-ai-engineering/code/main.py
npx tsx phases/00-setup-and-tooling/13-python-for-ai-engineering/code/main.ts
```

```text
Python for AI engineering: a standard-library toolkit
data     400 records, CSV and JSON load back unchanged: True
split    320 train, 80 test, records in both: 0
batches  size 48: [48, 48, 48, 48, 48, 48, 32]
scale    train feature means after standardizing: [0.0, 0.0]
model    nearest-centroid test accuracy: raw 0.86, standardized 0.89
speed    dot product of 200,000 floats, best of 5:
           index loop         6.60 ms
           zip generator      5.93 ms
           map + mul          2.89 ms
memory   peak bytes to sum 100,000 squares:
           list              4,000,616
           generator               472
```

Le due feature hanno scale molto diverse. La seconda feature ha una dispersione dieci volte maggiore della prima, quindi domina le distanze grezze, e l'accuratezza sui dati grezzi è più bassa. I tuoi valori di velocità e memoria saranno diversi da questi.

### Passo 6: misurare velocità e memoria

```python
import operator
import random
import time
import tracemalloc


def dot_index_loop(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def dot_zip(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def dot_map(a, b):
    return sum(map(operator.mul, a, b))


def best_time(fn, *args, repeat=5):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return min(times)


def peak_bytes(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


rng = random.Random(0)
a = [rng.random() for _ in range(1_000_000)]
b = [rng.random() for _ in range(1_000_000)]
for fn in (dot_index_loop, dot_zip, dot_map):
    print(f"{fn.__name__:15} {best_time(fn, a, b) * 1000:7.2f} ms")

print(peak_bytes(lambda: sum([i * i for i in range(100_000)])))
print(peak_bytes(lambda: sum(i * i for i in range(100_000))))
```

`best_time` riporta la più veloce di diverse esecuzioni. Gli altri programmi sulla macchina possono solo aggiungere tempo, quindi il minimo è il valore più vicino al costo reale. La documentazione del modulo `timeit` dà lo stesso consiglio.

Sul nostro portatile di test con Python 3.11, il ciclo con indici ha richiesto circa 33 ms. La versione con zip circa 30 ms, e la versione con `map` circa 14 ms. Tutte e tre eseguono la stessa aritmetica. La versione con `map` è più veloce perché `map` e `operator.mul` sono scritti in C, quindi per ogni elemento vengono eseguite meno istruzioni di bytecode. I valori di memoria confermano la figura: circa 4 MB per la lista e meno di 1 KB per il generatore.

## Usalo

### Le versioni della libreria standard

La libreria standard ha una versione testata della maggior parte dei pezzi che hai costruito.

| Hai costruito | Libreria standard | Nota |
|-----------|------------------|------|
| `mean`, `std` | `statistics.fmean`, `statistics.pstdev` | I test confrontano con queste |
| `dot` | `math.sumprod` | Python 3.12 o successivo |
| `batches` | `itertools.batched` | Python 3.12 o successivo, restituisce tuple |
| `best_time` | `timeit.repeat` | Disattiva anche il garbage collector durante le esecuzioni |
| `peak_bytes` | `tracemalloc` | Lo stesso modulo, con snapshot e statistiche per riga |

```python
import statistics
import sys

values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
print(statistics.fmean(values), statistics.pstdev(values))

if sys.version_info >= (3, 12):
    import math
    from itertools import batched

    print(math.sumprod([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
    print(list(batched(range(10), 4)))
```

```text
5.0 2.0
32.0
[(0, 1, 2, 3), (4, 5, 6, 7), (8, 9)]
```

Il corso supporta Python 3.11, quindi `main.py` usa i propri `dot` e `batches`. Su Python 3.11 il blocco stampa solo la prima riga.

### La stessa matematica con array compilati

Installa NumPy nell'ambiente virtuale della lezione sugli ambienti Python, per esempio con `uv pip install numpy`. Il codice e i test della lezione non ne hanno bisogno.

```python
import time

import numpy as np

n = 1_000_000
rng = np.random.default_rng(0)
a = rng.random(n)
b = rng.random(n)
a_list, b_list = a.tolist(), b.tolist()

start = time.perf_counter()
slow = sum(x * y for x, y in zip(a_list, b_list))
python_ms = (time.perf_counter() - start) * 1000

start = time.perf_counter()
fast = float(a @ b)
numpy_ms = (time.perf_counter() - start) * 1000

print(f"pure Python {python_ms:8.2f} ms")
print(f"NumPy       {numpy_ms:8.2f} ms")
print(f"difference  {abs(slow - fast):.1e}")
print(a.dtype, a.itemsize, a.nbytes)
```

Sul nostro portatile di test, NumPy ha richiesto meno di 1 ms e la versione in Python puro circa 30 ms. I due risultati differiscono nelle ultime cifre, perché le due versioni sommano i prodotti in un ordine diverso. La somma in virgola mobile dà risultati leggermente diversi se cambia l'ordine.

NumPy è più veloce per tre motivi:

- L'array memorizza valori `float64` grezzi, da 8 byte ciascuno, in un unico blocco di memoria. Una lista di float richiede un puntatore da 8 byte e un oggetto float da 24 byte per ogni valore.
- Il ciclo viene eseguito in codice compilato. NumPy controlla il tipo di dato una sola volta per tutto l'array e non crea alcun oggetto Python per ciascun elemento.
- I valori contigui in memoria permettono a NumPy di usare istruzioni SIMD, che elaborano più valori con una sola istruzione.

Per array molto piccoli, il costo fisso di una chiamata NumPy può superare quello di un breve ciclo Python. L'esercizio 4 trova la dimensione oltre la quale NumPy diventa più veloce sulla tua macchina.

### Broadcasting

Il broadcasting permette a NumPy di combinare array di shape diverse senza un ciclo nel tuo codice. Questo blocco fa lo stesso lavoro di `make_standardizer` del passo 4.

```python
import numpy as np

X = np.array([[1.0, 100.0], [2.0, 300.0], [3.0, 500.0]])
mu = X.mean(axis=0)
sigma = X.std(axis=0)
Z = (X - mu) / sigma
print(X.shape, mu.shape, Z.shape)
print(Z.round(3))

norms = np.sqrt((X ** 2).sum(axis=1, keepdims=True))
print(norms.shape, (X / norms).shape)
```

```text
(3, 2) (2,) (3, 2)
[[-1.225 -1.225]
 [ 0.     0.   ]
 [ 1.225  1.225]]
(3, 1) (3, 2)
```

NumPy confronta le due shape partendo dall'ultima dimensione e risalendo fino alla prima. Due dimensioni sono compatibili quando sono uguali o quando una delle due vale 1. Una dimensione iniziale mancante conta come 1. Una dimensione di dimensione 1 viene riutilizzata lungo la dimensione più grande, e NumPy non copia i dati.

| Shape di `X` | Shape dell'altro array | Risultato |
|--------------|--------------------------|--------|
| `(3, 2)` | `(2,)`, medie delle colonne | `(3, 2)` |
| `(3, 2)` | `(3, 1)`, norme delle righe con `keepdims=True` | `(3, 2)` |
| `(3, 2)` | `(3,)`, norme delle righe senza `keepdims` | `ValueError` |

L'ultima riga è un errore comune. NumPy confronta il 2 finale con 3, e nessuno dei due vale 1. Usa `keepdims=True` quando riduci lungo le righe e poi combini il risultato con l'array originale.

## Mettilo in produzione

Questa lezione produce `outputs/prompt-python-review.md`. È un prompt di revisione per codice Python in progetti di AI e di dati. Dagli un file o un diff. Controlla il codice alla ricerca degli idiomi e degli errori silenziosi visti in questa lezione:

- Riferimenti condivisi e argomenti di default mutabili
- Generatori che una seconda epoch legge dopo che sono stati esauriti
- Numeri casuali senza seed, o con il solo seed globale
- Statistiche calcolate sullo split di test
- Cicli in Python puro su grandi array numerici

Riporta ogni problema trovato con una posizione, il problema e una correzione.

## Esercizi

1. Esegui `run_demo(seed=8)` da `main.py`. Trova le righe di output che cambiano e quelle che restano uguali. Spiega perché le dimensioni dello split restano uguali.
2. Scrivi `median(values)` in Python puro. Testala confrontandola con `statistics.median` su liste di lunghezza dispari e pari.
3. Scrivi `stream_records(path)`, un generatore che restituisce un `Record` alla volta da un file CSV. Crea un file di 200,000 righe. Confronta con `tracemalloc` il picco di memoria di `stream_records` e di `load_records`.
4. Scrivi `matvec(matrix, vector)` in Python puro e in NumPy. Misura entrambe con `best_time` per le dimensioni 4, 64 e 1024. Trova la dimensione oltre la quale NumPy diventa più veloce sulla tua macchina.
5. Scrivi la scansione dei costrutti descritta in Il concetto. Usa `ast.parse` e `ast.walk` su ogni file in `phases/*/*/code/*.py`. Conta i file che contengono `ast.ListComp`, `ast.Yield` e `ast.With`, e confronta i tuoi conteggi con la tabella.

### Suggerimenti

**Esercizio 1.** Importa `run_demo` da `code/main.py` e chiamala con `seed=7` e con `seed=8`, poi stampa entrambi i risultati con `format_report`. I valori che derivano da dati casuali cambiano; le dimensioni dello split dipendono solo da `n` e `test_fraction`, quindi restano uguali.

**Esercizio 2.** Ordina prima una copia della lista, poi prendi l'elemento centrale per le lunghezze dispari e la media dei due elementi centrali per le lunghezze pari. Confronta il tuo risultato con `statistics.median` su liste come `[3, 1, 2]` e `[4, 1, 3, 2]`; entrambe devono dare gli stessi numeri.

**Esercizio 3.** Leggi `load_records` in `code/main.py` e mantieni il suo passo di parsing, ma usa `yield` su ogni `Record` invece di aggiungerlo a una lista. Usa `save_records` con `make_dataset(200_000)` per creare il file, poi confronta `peak_bytes(lambda: load_records(path))` con `peak_bytes(lambda: sum(1 for _ in your_generator(path)))`. Il generatore deve essere consumato dentro la callable, altrimenti `peak_bytes` misura solo la sua creazione. Deve riportare un picco molto più basso.

**Esercizio 4.** Usa `dot` come modello per la versione in Python puro e chiamala una volta per ogni riga, poi usa `np.array(matrix) @ np.array(vector)` per NumPy. Misura entrambe con `best_time` e stampa una riga di tabella per ogni dimensione; i due risultati devono coincidere prima che tu confronti i tempi.

**Esercizio 5.** Leggi ogni file con `Path.read_text`, analizzalo con `ast.parse` e usa `any(isinstance(node, ast.ListComp) for node in ast.walk(tree))` per verificare un costrutto. Conta ogni file una sola volta, perché la tabella in Il concetto conta file.

## Termini chiave

| Termine | Cosa si dice | Cosa significa |
|------|----------------|----------------------|
| Iterabile (iterable) | "Qualcosa su cui puoi fare un ciclo" | Un oggetto accettato da `iter()`, come una lista, un file o un generatore |
| Iteratore (iterator) | "Un cursore" | Un oggetto il cui metodo `__next__` restituisce un elemento per chiamata e solleva `StopIteration` alla fine |
| Generatore (generator) | "Una lista pigra" | Un iteratore ottenuto da una funzione con `yield` o da una generator expression. Crea ogni elemento su richiesta e viene eseguito una sola volta. |
| Comprehension | "Un ciclo in una riga" | Un'espressione che costruisce una lista, un dict o un set da un iterabile, con un filtro opzionale |
| Closure | "Una funzione dentro una funzione" | Una funzione che conserva variabili della funzione che l'ha creata |
| Dataclass | "Una struct" | Una classe i cui metodi `__init__`, `__repr__` e `__eq__` vengono scritti da Python a partire dai campi annotati |
| Context manager | "Un blocco with" | Un oggetto che esegue codice di preparazione all'inizio di un blocco `with` e codice di pulizia alla fine, anche dopo un'eccezione |
| Seed | "Il numero casuale" | Il valore iniziale di un generatore pseudo-casuale. Lo stesso seed produce la stessa sequenza. |
| Codice vettorizzato | "Codice veloce" | Codice che applica una sola operazione a un intero array, così il ciclo lo esegue codice compilato |
| Broadcasting | "Adattamento automatico delle shape" | Le regole di NumPy che combinano array di shape diverse riutilizzando le dimensioni di dimensione 1, senza copie |

## Letture consigliate

- [The Python Tutorial: Data Structures](https://docs.python.org/3/tutorial/datastructures.html): liste, tuple, set, dict e comprehension.
- [The Python Tutorial: Classes](https://docs.python.org/3/tutorial/classes.html): scope, classi, iteratori e generatori.
- [dataclasses](https://docs.python.org/3/library/dataclasses.html): tutte le opzioni del decoratore, compresi `frozen` e `field`.
- [collections](https://docs.python.org/3/library/collections.html): `Counter`, `defaultdict`, `deque` e gli altri tipi contenitore.
- [itertools](https://docs.python.org/3/library/itertools.html): `islice`, `chain`, `product`, `batched` e ricette che li combinano.
- [Sorting Techniques](https://docs.python.org/3/howto/sorting.html): funzioni chiave, ordinamenti stabili e ordinamenti su più chiavi.
- [timeit](https://docs.python.org/3/library/timeit.html): come misurare piccoli pezzi di codice, e perché riportare il minimo.
- [random](https://docs.python.org/3/library/random.html): il generatore globale, le istanze di `random.Random` e la riproducibilità.
- [PEP 255: Simple Generators](https://peps.python.org/pep-0255/): la proposta che ha introdotto `yield`, con le ragioni delle sue scelte di design.
- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html): le regole complete sulle shape, con diagrammi.
- [Harris et al., Array programming with NumPy, Nature 585, 2020](https://doi.org/10.1038/s41586-020-2649-2): il design dell'array NumPy e le ragioni della sua velocità.
