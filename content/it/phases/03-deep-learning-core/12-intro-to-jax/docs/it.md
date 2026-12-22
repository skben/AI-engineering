# Introduzione a JAX

> PyTorch modifica i tensori. TensorFlow costruisce grafi. JAX compila funzioni pure. L'ultimo approccio cambia il modo in cui pensi al deep learning.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 03 Lessons 01-10, basic NumPy
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Scrivere codice di reti neurali a funzioni pure con l'API funzionale di JAX (jax.numpy, jax.grad, jax.jit, jax.vmap)
- Spiegare la differenza di design fondamentale tra la mutazione eager di PyTorch e il modello di compilazione funzionale di JAX
- Applicare la compilazione jit e la vettorizzazione vmap per accelerare i training loop rispetto al Python ingenuo
- Addestrare una rete semplice in JAX e confrontare la gestione esplicita dello stato con l'approccio orientato agli oggetti di PyTorch

## Il problema

Sai costruire reti neurali in PyTorch. Definisci un `nn.Module`, chiami `.backward()`, fai avanzare l'ottimizzatore. Funziona. Lo usano milioni di persone.

Ma PyTorch ha un vincolo scritto nel DNA: traccia le operazioni in modo eager, una alla volta, in Python. Ogni `tensor + tensor` è un lancio di kernel separato. Ogni passo di addestramento reinterpreta lo stesso codice Python. Va benissimo finché non devi addestrare un modello da 540 miliardi di parametri su 2.048 TPU. A quel punto l'overhead ti uccide.

Google DeepMind addestra Gemini su JAX. Anthropic ha addestrato Claude su JAX. Non sono operazioni piccole: sono i più grandi addestramenti di reti neurali sulla Terra. Hanno scelto JAX perché tratta il tuo training loop come un programma compilabile, non come una sequenza di chiamate Python.

JAX è NumPy con tre superpoteri: differenziazione automatica, compilazione JIT verso XLA e vettorizzazione automatica. Scrivi una funzione che elabora un esempio. JAX ti dà una funzione che elabora un batch, calcola i gradienti, compila in codice macchina e gira su più device. Tutto senza modificare la funzione originale.

## Il concetto

### La filosofia di JAX

JAX è un framework funzionale. Niente classi, niente stato mutabile, niente metodo `.backward()`. Invece:

| PyTorch | JAX |
|---------|-----|
| Classe `nn.Module` con stato | Funzione pura: `f(params, x) -> y` |
| `loss.backward()` | `jax.grad(loss_fn)(params, x, y)` |
| Eager execution | Compilazione JIT via XLA |
| Ciclo manuale `for x in batch:` | Auto-vettorizzazione con `jax.vmap(f)` |
| `DataParallel` / `FSDP` | Auto-parallelismo con `jax.pmap(f)` |
| `model.parameters()` mutabile | Pytree immutabile di array |

Non è una preferenza di stile. È un vincolo del compilatore. La compilazione JIT richiede funzioni pure: gli stessi input producono sempre gli stessi output, senza effetti collaterali. È questa restrizione a rendere possibili speedup di 100x.

### jax.numpy: la superficie familiare

JAX reimplementa l'API di NumPy sugli acceleratori:

```python
import jax.numpy as jnp

a = jnp.array([1.0, 2.0, 3.0])
b = jnp.array([4.0, 5.0, 6.0])
c = jnp.dot(a, b)
```

Stessi nomi di funzione. Stesse regole di broadcasting. Stessa semantica di slicing. Ma gli array vivono su GPU/TPU e ogni operazione è tracciabile dal compilatore.

Una differenza fondamentale: gli array JAX sono immutabili. Niente `a[0] = 5`. Si scrive invece `a = a.at[0].set(5)`. Per una settimana sembra scomodo, poi scatta qualcosa: è l'immutabilità a rendere componibili trasformazioni come `grad`, `jit` e `vmap`.

### jax.grad: autodiff funzionale

PyTorch attacca i gradienti ai tensori (`.grad`). JAX attacca i gradienti alle funzioni.

```python
import jax

def f(x):
    return x ** 2

df = jax.grad(f)
df(3.0)
```

`jax.grad` prende una funzione e restituisce una nuova funzione che calcola il gradiente. Nessuna chiamata a `.backward()`. Nessun grafo computazionale memorizzato sui tensori. Il gradiente è semplicemente un'altra funzione che puoi chiamare, comporre o compilare con JIT.

Si compone in modo arbitrario:

```python
d2f = jax.grad(jax.grad(f))
d2f(3.0)
```

Derivate seconde. Derivate terze. Jacobiani. Hessiani. Tutto componendo `grad`. Anche PyTorch può farlo (`torch.autograd.functional.hessian`), ma è un'aggiunta posticcia. In JAX è la base.

Il vincolo: `grad` funziona solo su funzioni pure. Niente istruzioni print al loro interno (vengono eseguite durante il tracing, non durante l'esecuzione). Nessuna mutazione di stato esterno. Nessuna generazione di numeri casuali senza una gestione esplicita delle chiavi.

### jit: compilare verso XLA

```python
@jax.jit
def train_step(params, x, y):
    loss = loss_fn(params, x, y)
    return loss

fast_step = jax.jit(train_step)
```

Alla prima chiamata JAX traccia la funzione: registra quali operazioni avvengono, senza eseguirle. Poi passa quella traccia a XLA (Accelerated Linear Algebra), il compilatore di Google per TPU e GPU. XLA fonde le operazioni, elimina le copie di memoria ridondanti e genera codice macchina ottimizzato.

Le chiamate successive saltano del tutto Python. Il codice compilato gira sull'acceleratore a velocità C++.

Quando JIT aiuta:
- Passi di addestramento (lo stesso calcolo ripetuto migliaia di volte)
- Inferenza (stesso modello, input diversi)
- Qualsiasi funzione chiamata più di una volta con input di shape simile

Quando JIT danneggia:
- Funzioni con control flow Python che dipende dai valori (`if x > 0` dove x è un array tracciato)
- Calcoli una tantum (l'overhead di compilazione supera il tempo di esecuzione)
- Debug (il tracing nasconde l'esecuzione reale)

La restrizione sul control flow è reale. `jax.lax.cond` sostituisce `if/else`. `jax.lax.scan` sostituisce i cicli `for`. Non sono opzionali: sono il prezzo della compilazione.

### vmap: vettorizzazione automatica

Scrivi una funzione che elabora un esempio:

```python
def predict(params, x):
    return jnp.dot(params['w'], x) + params['b']
```

`vmap` la solleva per elaborare un batch:

```python
batch_predict = jax.vmap(predict, in_axes=(None, 0))
```

`in_axes=(None, 0)` significa: non fare batch su `params` (condivisi), fai batch sull'asse 0 di `x`. Nessun ciclo `for` manuale. Nessun reshaping. Nessuna gestione della dimensione di batch. JAX individua la dimensione di batch e vettorizza l'intero calcolo.

Non è zucchero sintattico. `vmap` genera codice vettorizzato fuso che gira 10-100 volte più veloce di un ciclo Python. E si compone con `jit` e `grad`:

```python
per_example_grads = jax.vmap(jax.grad(loss_fn), in_axes=(None, 0, 0))
```

Gradienti per esempio. Una riga. In PyTorch è quasi impossibile senza ripieghi.

### pmap: parallelismo dei dati tra device

```python
parallel_step = jax.pmap(train_step, axis_name='devices')
```

`pmap` replica la funzione su tutti i device disponibili (GPU/TPU) e divide il batch. All'interno della funzione, `jax.lax.pmean` e `jax.lax.psum` sincronizzano i gradienti tra i device.

Google addestra Gemini su migliaia di chip TPU v5e usando `pmap` (e il suo successore `shard_map`). Il modello di programmazione: scrivi la versione per un solo device, avvolgila con `pmap`, fatto.

### Pytree: la struttura dati universale

JAX opera su "pytree": combinazioni annidate di liste, tuple, dizionari e array. I parametri del tuo modello sono un pytree:

```python
params = {
    'layer1': {'w': jnp.zeros((784, 256)), 'b': jnp.zeros(256)},
    'layer2': {'w': jnp.zeros((256, 128)), 'b': jnp.zeros(128)},
    'layer3': {'w': jnp.zeros((128, 10)),  'b': jnp.zeros(10)},
}
```

Ogni trasformazione JAX (`grad`, `jit`, `vmap`) sa come attraversare i pytree. `jax.tree.map(f, tree)` applica `f` a ogni foglia. È così che gli ottimizzatori aggiornano tutti i parametri in una volta:

```python
params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
```

Nessun metodo `.parameters()`. Nessuna registrazione dei parametri. La struttura ad albero è il modello.

### Funzionale contro orientato agli oggetti

PyTorch conserva lo stato dentro gli oggetti:

```python
class Model(nn.Module):
    def __init__(self):
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        return self.linear(x)
```

JAX usa funzioni pure con stato esplicito:

```python
def predict(params, x):
    return jnp.dot(x, params['w']) + params['b']
```

I parametri vengono passati in ingresso. Nulla viene memorizzato. Nulla viene modificato. Questo rende ogni funzione testabile, componibile e compilabile. Significa anche che i parametri li gestisci tu, oppure usi una libreria come Flax o Equinox.

### L'ecosistema JAX

JAX ti dà le primitive. Le librerie ti danno l'ergonomia:

| Libreria | Ruolo | Stile |
|---------|------|-------|
| **Flax** (Google) | Layer di reti neurali | `nn.Module` con stato esplicito |
| **Equinox** (Patrick Kidger) | Layer di reti neurali | Basata su pytree, pythonica |
| **Optax** (DeepMind) | Ottimizzatori + schedule dell'LR | Trasformazioni di gradiente componibili |
| **Orbax** (Google) | Checkpointing | Salva/ripristina pytree |
| **CLU** (Google) | Metriche + logging | Utility per training loop |

Optax è la libreria standard per gli ottimizzatori. Separa la trasformazione del gradiente (Adam, SGD, clipping) dall'aggiornamento dei parametri, rendendo banale la composizione:

```python
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(learning_rate=1e-3),
)
```

### Quando usare JAX e quando PyTorch

| Fattore | JAX | PyTorch |
|--------|-----|---------|
| Supporto TPU | Di prima classe (Google ha costruito entrambi) | Mantenuto dalla community (torch_xla) |
| Supporto GPU | Buono (CUDA via XLA) | Il migliore della categoria (CUDA nativo) |
| Debug | Difficile (tracing + compilazione) | Facile (eager, riga per riga) |
| Ecosistema | Orientato alla ricerca (Flax, Equinox) | Enorme (HuggingFace, torchvision, ecc.) |
| Assunzioni | Di nicchia (Google/DeepMind/Anthropic) | Mainstream (ovunque) |
| Addestramento su larga scala | Superiore (XLA, pmap, mesh) | Buono (FSDP, DeepSpeed) |
| Velocità di prototipazione | Più lenta (overhead funzionale) | Più veloce (modifichi e vai) |
| Inferenza in produzione | TensorFlow Serving, Vertex AI | TorchServe, Triton, ONNX |
| Chi lo usa | DeepMind (Gemini), Anthropic (Claude) | Meta (Llama), OpenAI (GPT), Stability AI |

La risposta onesta: usa PyTorch a meno che tu non abbia un motivo specifico per usare JAX. Questi motivi sono: accesso a TPU, bisogno di gradienti per esempio, addestramento multi-device su scala massiccia, o lavorare in Google/DeepMind/Anthropic.

### Numeri casuali in JAX

JAX non ha uno stato casuale globale. Ogni operazione casuale richiede una chiave PRNG esplicita:

```python
key = jax.random.PRNGKey(42)
key1, key2 = jax.random.split(key)
w = jax.random.normal(key1, shape=(784, 256))
```

All'inizio è fastidioso. Ma garantisce la riproducibilità tra device e compilazioni, una proprietà che `torch.manual_seed` non può garantire in ambienti multi-GPU.

```figure
batchnorm-effect
```

## Costruiscilo

### Passo 1: setup e dati

Addestreremo un MLP a 3 layer su MNIST usando JAX e Optax. 784 input, due layer nascosti da 256 e 128 neuroni, 10 classi di output.

```python
import jax
import jax.numpy as jnp
from jax import random
import optax

def get_mnist_data():
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = mnist.data.astype('float32') / 255.0
    y = mnist.target.astype('int')
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return X_train, y_train, X_test, y_test
```

### Passo 2: inizializzare i parametri

Nessuna classe. Solo una funzione che restituisce un pytree:

```python
def init_params(key):
    k1, k2, k3 = random.split(key, 3)
    scale1 = jnp.sqrt(2.0 / 784)
    scale2 = jnp.sqrt(2.0 / 256)
    scale3 = jnp.sqrt(2.0 / 128)
    params = {
        'layer1': {
            'w': scale1 * random.normal(k1, (784, 256)),
            'b': jnp.zeros(256),
        },
        'layer2': {
            'w': scale2 * random.normal(k2, (256, 128)),
            'b': jnp.zeros(128),
        },
        'layer3': {
            'w': scale3 * random.normal(k3, (128, 10)),
            'b': jnp.zeros(10),
        },
    }
    return params
```

Inizializzazione He, fatta a mano. Tre chiavi PRNG ricavate da un unico seed. Ogni peso è un array immutabile in un dizionario annidato.

### Passo 3: forward pass

```python
def forward(params, x):
    x = jnp.dot(x, params['layer1']['w']) + params['layer1']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer2']['w']) + params['layer2']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer3']['w']) + params['layer3']['b']
    return x

def loss_fn(params, x, y):
    logits = forward(params, x)
    one_hot = jax.nn.one_hot(y, 10)
    return -jnp.mean(jnp.sum(jax.nn.log_softmax(logits) * one_hot, axis=-1))
```

Funzioni pure. Parametri in ingresso, predizione in uscita. Nessun `self`, nessuno stato memorizzato. `loss_fn` calcola la cross-entropy da zero: softmax, logaritmo, media negativa.

### Passo 4: passo di addestramento compilato con JIT

```python
@jax.jit
def train_step(params, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

@jax.jit
def accuracy(params, x, y):
    logits = forward(params, x)
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == y)
```

`jax.value_and_grad` restituisce in un solo passaggio sia il valore della loss sia i gradienti. Il decoratore `@jax.jit` compila entrambe le funzioni verso XLA. Dopo la prima chiamata, ogni passo di addestramento gira senza toccare Python.

### Passo 5: training loop

```python
optimizer = optax.adam(learning_rate=1e-3)

X_train, y_train, X_test, y_test = get_mnist_data()
X_train, X_test = jnp.array(X_train), jnp.array(X_test)
y_train, y_test = jnp.array(y_train), jnp.array(y_test)

key = random.PRNGKey(0)
params = init_params(key)
opt_state = optimizer.init(params)

batch_size = 128
n_epochs = 10

for epoch in range(n_epochs):
    key, subkey = random.split(key)
    perm = random.permutation(subkey, len(X_train))
    X_shuffled = X_train[perm]
    y_shuffled = y_train[perm]

    epoch_loss = 0.0
    n_batches = len(X_train) // batch_size
    for i in range(n_batches):
        start = i * batch_size
        xb = X_shuffled[start:start + batch_size]
        yb = y_shuffled[start:start + batch_size]
        params, opt_state, loss = train_step(params, opt_state, xb, yb)
        epoch_loss += loss

    train_acc = accuracy(params, X_train[:5000], y_train[:5000])
    test_acc = accuracy(params, X_test, y_test)
    print(f"Epoch {epoch + 1:2d} | Loss: {epoch_loss / n_batches:.4f} | "
          f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
```

10 epoch. ~97% di accuratezza sul test. La prima epoch è lenta (compilazione JIT). Le epoch 2-10 sono veloci.

Nota cosa manca: niente `.zero_grad()`, niente `.backward()`, niente `.step()`. L'intero aggiornamento è una sola chiamata di funzione composta. I gradienti vengono calcolati, trasformati da Adam e applicati ai parametri, tutto dentro `train_step`.

## Usalo

### Flax: lo standard di Google

Flax è la libreria di reti neurali per JAX più diffusa. Reintroduce `nn.Module`, ma con una gestione esplicita dello stato:

```python
import flax.linen as nn

class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(256)(x)
        x = nn.relu(x)
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)
        return x

model = MLP()
params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 784)))
logits = model.apply(params, x_batch)
```

Stessa struttura di PyTorch, ma `params` è separato dal modello. `model.init()` crea i parametri. `model.apply(params, x)` esegue il forward pass. L'oggetto modello non ha stato.

### Equinox: l'alternativa pythonica

Equinox (di Patrick Kidger) rappresenta i modelli come pytree:

```python
import equinox as eqx

model = eqx.nn.MLP(
    in_size=784, out_size=10, width_size=256, depth=2,
    activation=jax.nn.relu, key=jax.random.PRNGKey(0)
)
logits = model(x)
```

Il modello stesso è un pytree. Non serve `.apply()`. I parametri sono semplicemente le foglie del modello. È più vicino al modo di pensare di JAX.

### Optax: ottimizzatori componibili

Optax separa la trasformazione del gradiente dall'aggiornamento:

```python
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3,
    warmup_steps=1000, decay_steps=50000
)

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=schedule, weight_decay=0.01),
)
```

Gradient clipping, warmup del learning rate, weight decay: tutto composto come una catena di trasformazioni. Ogni trasformazione vede i gradienti, li modifica e li passa alla successiva. Nessuna classe monolitica per l'ottimizzatore.

## Mettilo in produzione

**Installazione:**

```bash
pip install jax jaxlib optax flax
```

Per il supporto GPU:

```bash
pip install jax[cuda12]
```

Per TPU (Google Cloud):

```bash
pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

**Insidie sulle prestazioni:**

- La prima chiamata JIT è lenta (compilazione). Fai un warm-up prima di misurare.
- Evita i cicli Python sugli array JAX dentro JIT. Usa `jax.lax.scan` o `jax.lax.fori_loop`.
- `jax.debug.print()` funziona dentro JIT. Il normale `print()` no.
- Fai il profiling con `jax.profiler` o TensorBoard. La compilazione XLA può nascondere i colli di bottiglia.
- JAX pre-alloca per default il 75% della memoria della GPU. Imposta `XLA_PYTHON_CLIENT_PREALLOCATE=false` per disattivarlo.

**Checkpointing:**

```python
import orbax.checkpoint as ocp
checkpointer = ocp.PyTreeCheckpointer()
checkpointer.save('/tmp/model', params)
restored = checkpointer.restore('/tmp/model')
```

**Questa lezione produce:**
- `outputs/prompt-jax-optimizer.md` -- un prompt per scegliere la giusta configurazione dell'ottimizzatore JAX
- `outputs/skill-jax-patterns.md` -- una skill sui pattern funzionali in JAX

## Esercizi

1. Aggiungi il dropout all'MLP. In JAX il dropout richiede una chiave PRNG: passa una chiave attraverso il forward pass e dividila per ogni layer di dropout. Confronta l'accuratezza sul test con e senza.

2. Usa `jax.vmap` per calcolare i gradienti per esempio su un batch di 32 immagini MNIST. Calcola la norma del gradiente per ogni esempio. Quali esempi hanno i gradienti più grandi, e perché?

3. Sostituisci la funzione forward manuale con una generica `mlp_forward(params, x)` che funzioni con qualsiasi numero di layer. Usa `jax.tree.leaves` per determinare automaticamente la profondità.

4. Misura il passo di addestramento con e senza `@jax.jit`. Cronometra 100 passi per ciascuno. Quanto è grande lo speedup sul tuo hardware? Qual è l'overhead di compilazione alla prima chiamata?

5. Implementa il gradient clipping componendo `optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))`. Addestra con e senza clipping. Traccia il grafico della norma del gradiente durante l'addestramento per vedere l'effetto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| XLA | "Quello che rende veloce JAX" | Accelerated Linear Algebra: un compilatore che fonde le operazioni e genera kernel GPU/TPU ottimizzati a partire da un grafo computazionale |
| JIT | "Compilazione just-in-time" | JAX traccia la funzione alla prima chiamata, la compila verso XLA, poi esegue la versione compilata nelle chiamate successive |
| Pure function | "Senza effetti collaterali" | Una funzione il cui output dipende solo dagli input: nessuno stato globale, nessuna mutazione, nessuna casualità senza chiavi esplicite |
| vmap | "Auto-batching" | Trasforma una funzione che elabora un esempio in una che elabora un batch, senza riscriverla |
| pmap | "Auto-parallelismo" | Replica una funzione su più device e divide il batch di input |
| Pytree | "Dizionario annidato di array" | Qualsiasi struttura annidata di liste, tuple, dizionari e array che JAX può attraversare e trasformare |
| Tracing | "Registrare il calcolo" | JAX esegue la funzione con valori astratti per costruire un grafo computazionale, senza calcolare risultati reali |
| Functional autodiff | "grad di una funzione" | Calcolare le derivate trasformando funzioni, non attaccando uno spazio per i gradienti ai tensori |
| Optax | "La libreria di ottimizzatori di JAX" | Una libreria componibile di trasformazioni del gradiente (Adam, SGD, clipping, scheduling) che si concatenano |
| Flax | "L'nn.Module di JAX" | La libreria di reti neurali di Google per JAX, che aggiunge astrazioni di layer mantenendo lo stato esplicito |

## Letture consigliate

- JAX documentation: https://jax.readthedocs.io/ -- la documentazione ufficiale, con ottimi tutorial su grad, jit e vmap
- "JAX: composable transformations of Python+NumPy programs" (Bradbury et al., 2018) -- il paper originale che spiega la filosofia di design
- Flax documentation: https://flax.readthedocs.io/ -- la libreria di reti neurali di Google per JAX
- Patrick Kidger, "Equinox: neural networks in JAX via callable PyTrees and filtered transformations" (2021) -- l'alternativa pythonica a Flax
- DeepMind, "Optax: composable gradient transformation and optimisation" -- la libreria standard per gli ottimizzatori
- "You Don't Know JAX" (Colin Raffel, 2020) -- una guida pratica alle insidie e ai pattern di JAX, scritta da uno degli autori di T5
