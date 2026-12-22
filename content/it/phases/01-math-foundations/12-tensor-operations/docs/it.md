# Operazioni sui tensori

> I tensori sono il linguaggio comune tra i dati e il deep learning. Ogni immagine, ogni frase, ogni gradiente passa attraverso di loro.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Implementare da zero una classe tensore con shape, strides, reshape, transpose e operazioni elemento per elemento
- Applicare le regole di broadcasting per operare su tensori di forme diverse senza copiare i dati
- Scrivere espressioni einsum per prodotti scalari, moltiplicazioni di matrici, prodotti esterni e operazioni in batch
- Seguire le forme esatte dei tensori in ogni passaggio della multi-head attention

## Il problema

Costruisci un transformer. Il forward pass sembra pulito. Lo esegui e ottieni: `RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x768)`. Fissi le shape. Provi una transpose. Ora dice `Expected 4D input (got 3D input)`. Aggiungi un unsqueeze. Si rompe qualcos'altro.

Gli errori di shape sono il bug più comune nel codice di deep learning. Concettualmente non sono difficili -- ogni operazione ha un contratto sulle shape -- ma si moltiplicano in fretta. Un transformer ha decine di reshape, transpose e broadcast concatenati. Basta un asse sbagliato e l'errore si propaga a cascata. Peggio ancora, alcuni errori di shape non sollevano nessun errore. Producono silenziosamente spazzatura facendo il broadcasting lungo la dimensione sbagliata o sommando sull'asse sbagliato.

Le matrici gestiscono le relazioni a coppie tra due insiemi di cose. I dati reali non stanno in due dimensioni. Un batch di 32 immagini RGB 224x224 è un tensore 4D: `(32, 3, 224, 224)`. Anche la self-attention con 12 head è 4D: `(batch, heads, seq_len, head_dim)`. Ti serve una struttura dati che si generalizzi a qualsiasi numero di dimensioni, con operazioni che si compongono in modo pulito su tutte. Quella struttura è il tensore. Padroneggia le sue operazioni e gli errori di shape diventano banali da debuggare.

## Il concetto

### Cos'è un tensore

Un tensore è un array multidimensionale di numeri con un tipo di dato uniforme. Il numero di dimensioni è il **rango** (o **ordine**). Ogni dimensione è un **asse**. La **shape** è una tupla che elenca la dimensione lungo ogni asse.

```mermaid
graph LR
    S["Scalar<br/>rank 0<br/>shape: ()"] --> V["Vector<br/>rank 1<br/>shape: (3,)"]
    V --> M["Matrix<br/>rank 2<br/>shape: (2,3)"]
    M --> T3["3D Tensor<br/>rank 3<br/>shape: (2,2,2)"]
    T3 --> T4["4D Tensor<br/>rank 4<br/>shape: (B,C,H,W)"]
```

Elementi totali = prodotto di tutte le dimensioni. Una shape `(2, 3, 4)` contiene $2 \cdot 3 \cdot 4 = 24$ elementi.

### Shape dei tensori nel deep learning

Tipi di dati diversi corrispondono per convenzione a shape specifiche.

```mermaid
graph TD
    subgraph Vision
        V1["(B, C, H, W)<br/>32, 3, 224, 224"]
    end
    subgraph NLP
        N1["(B, T, D)<br/>16, 128, 768"]
    end
    subgraph Attention
        A1["(B, H, T, D)<br/>16, 12, 128, 64"]
    end
    subgraph Weights
        W1["Linear: (out, in)<br/>Conv2D: (out_c, in_c, kH, kW)<br/>Embedding: (vocab, dim)"]
    end
```

PyTorch usa NCHW (channels-first). TensorFlow usa per default NHWC (channels-last). Layout incompatibili causano rallentamenti silenziosi o errori.

### Come funziona il layout in memoria

Un array 2D in memoria è una sequenza 1D di byte. Gli **stride** ti dicono quanti elementi saltare per fare un passo lungo ogni asse.

```mermaid
graph LR
    subgraph "Row-major (C order)"
        R["a b c d e f<br/>strides: (3, 1)"]
    end
    subgraph "Column-major (F order)"
        C["a d b e c f<br/>strides: (1, 2)"]
    end
```

La transpose non sposta i dati. Scambia gli stride, rendendo il tensore **non contiguo** -- gli elementi di una riga non sono più adiacenti in memoria.

### Regole di broadcasting

Il broadcasting ti permette di operare su tensori di forme diverse senza copiare i dati. Allinea le shape da destra. Due dimensioni sono compatibili quando sono uguali o una delle due è 1. Alle shape con meno dimensioni si aggiungono degli 1 a sinistra.

```
Tensor A:     (8, 1, 6, 1)
Tensor B:        (7, 1, 5)
Padded B:     (1, 7, 1, 5)
Result:       (8, 7, 6, 5)
```

### Einsum: l'operazione universale sui tensori

La notazione di Einstein etichetta ogni asse con una lettera. Gli assi presenti nell'input ma non nell'output vengono sommati. Quelli presenti in entrambi vengono mantenuti.

```mermaid
graph LR
    subgraph "matmul: ik,kj -> ij"
        A["A(I,K)"] --> |"sum over k"| C["C(I,J)"]
        B["B(K,J)"] --> |"sum over k"| C
    end
```

Pattern chiave: `i,i->` (prodotto scalare), `i,j->ij` (prodotto esterno), `ii->` (traccia), `ij->ji` (transpose), `bij,bjk->bik` (matmul in batch), `bhtd,bhsd->bhts` (score di attenzione).

```figure
tensor-broadcast
```

## Costruiscilo

Il codice si trova in `code/tensors.py`. Ogni passo rimanda all'implementazione lì contenuta. Il port in TypeScript in `code/tensors.ts` stampa lo stesso output.

```bash
python3 code/tensors.py
npx tsx code/tensors.ts
```

### Passo 1: Memorizzazione dei tensori e stride

Un tensore memorizza una lista piatta di numeri più i metadati della shape. Gli stride dicono alla logica di indicizzazione come mappare gli indici multidimensionali su posizioni piatte.

```python
class Tensor:
    def __init__(self, data, shape=None):
        if isinstance(data, (list, tuple)):
            self._data, self._shape = self._flatten_nested(data)
        elif isinstance(data, np.ndarray):
            self._data = data.flatten().tolist()
            self._shape = tuple(data.shape)
        else:
            self._data = [data]
            self._shape = ()

        if shape is not None:
            total = reduce(lambda a, b: a * b, shape, 1)
            if total != len(self._data):
                raise ValueError(
                    f"Cannot reshape {len(self._data)} elements into shape {shape}"
                )
            self._shape = tuple(shape)

        self._strides = self._compute_strides(self._shape)

    @staticmethod
    def _compute_strides(shape):
        if len(shape) == 0:
            return ()
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return tuple(strides)
```

Per la shape `(3, 4)`, gli stride sono `(4, 1)` -- salta 4 elementi per avanzare di una riga, salta 1 elemento per avanzare di una colonna.

### Passo 2: Reshape, squeeze, unsqueeze

Reshape cambia la shape senza cambiare l'ordine degli elementi. Il numero totale di elementi deve restare lo stesso. Usa `-1` per una dimensione per farne dedurre la dimensione.

```python
t = Tensor(list(range(12)), shape=(2, 6))
r = t.reshape((3, 4))
r = t.reshape((-1, 3))
```

Squeeze rimuove gli assi di dimensione 1. Unsqueeze ne inserisce uno. Unsqueeze è fondamentale per il broadcasting -- un vettore di bias `(D,)` sommato a un batch `(B, T, D)` richiede un unsqueeze a `(1, 1, D)`.

```python
t = Tensor(list(range(6)), shape=(1, 3, 1, 2))
s = t.squeeze()
v = Tensor([1, 2, 3])
u = v.unsqueeze(0)
```

### Passo 3: Transpose e permute

Transpose scambia due assi. Permute riordina tutti gli assi. È così che si converte tra NCHW e NHWC.

```python
mat = Tensor(list(range(6)), shape=(2, 3))
tr = mat.transpose(0, 1)

t4d = Tensor(list(range(24)), shape=(1, 2, 3, 4))
perm = t4d.permute((0, 2, 3, 1))
```

Dopo una transpose o una permute, il tensore è non contiguo in memoria. In PyTorch, `view` fallisce sui tensori non contigui -- usa `reshape` oppure chiama prima `.contiguous()`.

### Passo 4: Operazioni elemento per elemento e riduzioni

Le operazioni elemento per elemento (somma, moltiplicazione, sottrazione) si applicano indipendentemente a ogni elemento e preservano la shape. Le riduzioni (sum, mean, max) collassano uno o più assi.

```python
a = Tensor([[1, 2], [3, 4]])
b = Tensor([[10, 20], [30, 40]])
c = a + b
d = a * 2
s = a.sum(axis=0)
```

Global average pooling in una CNN: `(B, C, H, W).mean(axis=[2, 3])` produce `(B, C)`. Mean pooling sulla sequenza nell'NLP: `(B, T, D).mean(axis=1)` produce `(B, D)`.

### Passo 5: Broadcasting con NumPy

La funzione `demo_broadcasting_numpy()` in `tensors.py` mostra i pattern fondamentali.

```python
activations = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
result = activations + bias

images = np.random.randn(2, 3, 4, 4)
scale = np.array([0.5, 1.0, 1.5]).reshape(1, 3, 1, 1)
result = images * scale

a = np.array([1, 2, 3]).reshape(-1, 1)
b = np.array([10, 20, 30, 40]).reshape(1, -1)
outer = a * b
```

Distanza a coppie tramite broadcasting: trasforma `(M, 2)` in `(M, 1, 2)` e `(N, 2)` in `(1, N, 2)`, sottrai, eleva al quadrato, somma lungo l'ultimo asse, estrai la radice quadrata. Risultato: `(M, N)`.

### Passo 6: Operazioni einsum

Le funzioni `demo_einsum()` e `demo_einsum_gallery()` percorrono tutti i pattern più comuni.

```python
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])
dot = np.einsum("i,i->", a, b)

A = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
B = np.array([[7, 8, 9], [10, 11, 12]], dtype=float)
matmul = np.einsum("ik,kj->ij", A, B)

batch_A = np.random.randn(4, 3, 5)
batch_B = np.random.randn(4, 5, 2)
batch_mm = np.einsum("bij,bjk->bik", batch_A, batch_B)
```

Il costo computazionale di una contrazione è il prodotto di tutte le dimensioni degli indici (mantenuti e sommati). Per `bij,bjk->bik` con $B=32$, $I=128$, $J=64$, $K=128$: $32 \cdot 128 \cdot 64 \cdot 128 = 33{,}554{,}432$ moltiplicazioni-somme.

### Passo 7: Meccanismo di attenzione tramite einsum

La funzione `demo_attention_einsum()` implementa la multi-head attention da capo a fondo.

```python
B, H, T, D = 2, 4, 8, 16
E = H * D

X = np.random.randn(B, T, E)
W_q = np.random.randn(E, E) * 0.02

Q = np.einsum("bte,ek->btk", X, W_q)
Q = Q.reshape(B, T, H, D).transpose(0, 2, 1, 3)

scores = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(D)
weights = softmax(scores, axis=-1)
attn_output = np.einsum("bhts,bhsd->bhtd", weights, V)

concat = attn_output.transpose(0, 2, 1, 3).reshape(B, T, E)
output = np.einsum("bte,ek->btk", concat, W_o)
```

Ogni passaggio è un'operazione sui tensori: proiezione (matmul tramite einsum), suddivisione in head (reshape + transpose), score di attenzione (matmul in batch tramite einsum), somma pesata (matmul in batch tramite einsum), unione delle head (transpose + reshape), proiezione di output (matmul tramite einsum).

## Usalo

### Da zero contro NumPy

| Operazione | Da zero (classe Tensor) | NumPy |
|---|---|---|
| Creazione | `Tensor([[1,2],[3,4]])` | `np.array([[1,2],[3,4]])` |
| Reshape | `t.reshape((3,4))` | `a.reshape(3,4)` |
| Transpose | `t.transpose(0,1)` | `a.T` or `a.transpose(0,1)` |
| Squeeze | `t.squeeze(0)` | `np.squeeze(a, 0)` |
| Somma | `t.sum(axis=0)` | `a.sum(axis=0)` |
| Einsum | N/D | `np.einsum("ij,jk->ik", a, b)` |

### Da zero contro PyTorch

```python
import torch

t = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
t.shape
t.stride()
t.is_contiguous()

t.reshape(3, 2)
t.unsqueeze(0)
t.transpose(0, 1)
t.transpose(0, 1).contiguous()

torch.einsum("ik,kj->ij", A, B)
```

PyTorch aggiunge autograd, supporto GPU e kernel BLAS ottimizzati. La semantica delle shape è identica. Se capisci la versione da zero, gli errori di shape in PyTorch diventano leggibili.

### Ogni layer di una rete neurale come operazione sui tensori

| Operazione | Forma tensoriale | Einsum |
|---|---|---|
| Layer lineare | `Y = X @ W.T + b` | `"bd,od->bo"` + bias |
| QKV dell'attenzione | `Q = X @ W_q` | `"btd,dh->bth"` |
| Score di attenzione | `Q @ K.T / sqrt(d)` | `"bhtd,bhsd->bhts"` |
| Output dell'attenzione | `softmax(scores) @ V` | `"bhts,bhsd->bhtd"` |
| Batch norm | `(X - mu) / sigma * gamma` | elemento per elemento + broadcast |
| Softmax | `exp(x) / sum(exp(x))` | elemento per elemento + riduzione |

## Mettilo in produzione

Questa lezione produce due prompt riutilizzabili:

1. **`outputs/prompt-tensor-shapes.md`** -- Un prompt sistematico per il debug delle incompatibilità di shape dei tensori. Include tabelle decisionali per ogni operazione comune (matmul, broadcast, cat, Linear, Conv2d, BatchNorm, softmax) e una tabella di consultazione delle correzioni.

2. **`outputs/prompt-tensor-debugger.md`** -- Un prompt di debug passo per passo da incollare in qualsiasi assistente AI quando un errore di shape ti blocca. Dagli il messaggio di errore e le shape dei tuoi tensori, e ottieni la correzione esatta.

## Esercizi

1. **Facile -- Reshape di andata e ritorno.** Prendi un tensore di shape `(2, 3, 4)`. Fai il reshape a `(6, 4)`, poi a `(24,)`, poi di nuovo a `(2, 3, 4)`. Verifica che l'ordine degli elementi sia preservato a ogni passo stampando i dati piatti.

2. **Medio -- Implementa il broadcasting.** Estendi la classe `Tensor` con un metodo `broadcast_to(shape)` che espande le dimensioni di taglia 1 per adattarle a una shape di destinazione. Poi modifica `_elementwise_op` in modo che faccia automaticamente il broadcasting prima di operare. Testa con le shape `(3, 1)` e `(1, 4)` che producono `(3, 4)`.

3. **Difficile -- Costruisci einsum da zero.** Implementa una funzione base `einsum(subscripts, *tensors)` che gestisca almeno: prodotto scalare (`i,i->`), moltiplicazione di matrici (`ij,jk->ik`), prodotto esterno (`i,j->ij`) e transpose (`ij->ji`). Analizza la stringa dei subscript, individua gli indici contratti e itera su tutte le combinazioni di indici. Confronta i risultati con `np.einsum`.

4. **Difficile -- Tracciatore di shape dell'attenzione.** Scrivi una funzione che prende come input `batch_size`, `seq_len`, `embed_dim` e `num_heads` e stampa la shape esatta a ogni passaggio della multi-head attention: input, proiezione Q/K/V, suddivisione in head, score di attenzione, pesi softmax, somma pesata, unione delle head, proiezione di output. Verifica rispetto all'output di `demo_attention_einsum()`.

### Suggerimenti

**Esercizio 1.** Costruisci il tensore da `list(range(24))` in modo che ogni elemento mostri la propria posizione. Dopo ogni chiamata a `reshape`, stampa `flatten().to_list()` e verifica che sia ancora da 0 a 23 in ordine.

**Esercizio 2.** Una dimensione può fare broadcasting solo quando le due dimensioni sono uguali o una delle due è 1, quindi controlla prima questa regola e solleva un errore se non vale. Per le shape `(3, 1)` e `(1, 4)`, verifica che l'elemento `[i][j]` del risultato sia uguale a `a[i][0] + b[0][j]`, e confronta il risultato completo con NumPy.

**Esercizio 3.** Dividi i subscript su `->`. Una lettera che compare negli input ma non nell'output è un indice sommato, quindi itera su tutti i valori di ogni lettera e somma nella posizione di output. Testa ciascuno dei quattro casi su piccoli array casuali con `np.allclose(mine, np.einsum(...))`.

**Esercizio 4.** Parti dalla dimensione della head `embed_dim // num_heads` e verifica con un assert che `embed_dim % num_heads == 0`. Gli score di attenzione hanno shape `(batch_size, num_heads, seq_len, seq_len)`, quindi controlla la tua stampa rispetto a quella shape e alle shape stampate da `demo_attention_einsum()`.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Tensore | "Una matrice ma con più dimensioni" | Un array multidimensionale con tipo uniforme e shape, stride e operazioni ben definiti |
| Rango | "Il numero di dimensioni" | Il numero di assi. Una matrice ha rango 2, che non è il rango della matrice |
| Shape | "La dimensione del tensore" | Una tupla che elenca la dimensione lungo ogni asse. `(2, 3)` significa 2 righe, 3 colonne |
| Stride | "Come è disposta la memoria" | Il numero di elementi da saltare per avanzare di una posizione lungo ogni asse |
| Broadcasting | "Funziona e basta quando le shape sono diverse" | Un insieme rigoroso di regole: allinea da destra, le dimensioni devono essere uguali oppure una deve essere 1 |
| Contiguo | "Il tensore è normale" | Elementi memorizzati in sequenza, senza buchi né riordinamenti rispetto al layout logico |
| Einsum | "Un modo elegante per scrivere matmul" | Una notazione generale che esprime in una riga qualsiasi contrazione di tensori, prodotto esterno, traccia o transpose |
| View | "Uguale a reshape" | Un tensore che condivide lo stesso buffer di memoria ma con metadati di shape/stride diversi. Fallisce sui dati non contigui |
| Contrazione | "Sommare su un indice" | L'operazione generale in cui un indice condiviso tra tensori viene moltiplicato e sommato, producendo un risultato di rango inferiore |
| NCHW / NHWC | "Il formato di PyTorch contro quello di TensorFlow" | Convenzioni di layout in memoria per i tensori di immagini. NCHW mette i canali prima delle dimensioni spaziali, NHWC dopo |

## Letture consigliate

- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) -- Le regole canoniche con esempi visivi
- [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html) -- Quando le view funzionano e quando copiano
- [einops](https://github.com/arogozhnikov/einops) -- Una libreria che rende il reshape dei tensori leggibile e sicuro
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) -- Visualizza le shape dei tensori che scorrono attraverso l'attenzione
- [Einstein Summation in NumPy](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) -- Documentazione completa di einsum con esempi
