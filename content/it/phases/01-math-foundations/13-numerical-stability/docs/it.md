# Stabilità numerica

> La virgola mobile è un'astrazione che perde. Ti morderà durante l'addestramento, e non lo vedrai arrivare.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 1, Lessons 01-04
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Implementare softmax e log-sum-exp numericamente stabili con il trucco della sottrazione del massimo
- Riconoscere overflow, underflow e cancellazione catastrofica nei calcoli in virgola mobile
- Verificare i gradienti analitici confrontandoli con gradienti numerici calcolati con differenze finite centrate
- Spiegare perché bfloat16 è preferito a float16 per l'addestramento e come il loss scaling evita l'underflow dei gradienti

## Il problema

Il tuo modello si addestra per tre ore, poi la loss diventa NaN. Aggiungi una print. I logit sono a posto al passo 9.000. Al passo 9.001 valgono `inf`. Al passo 9.002 ogni gradiente è `nan` e l'addestramento è morto.

Oppure: il tuo modello completa l'addestramento, ma l'accuratezza è del 2% inferiore a quella dichiarata nel paper. Controlli tutto. L'architettura coincide. Gli iperparametri coincidono. I dati coincidono. Il problema è che il paper usava float32 e tu hai usato float16 senza lo scaling giusto. Trentadue bit di errore di arrotondamento accumulato si sono mangiati in silenzio la tua accuratezza.

Oppure: implementi da zero la cross-entropy loss. Funziona con logit piccoli. Quando i logit superano 100, restituisce `inf`. La softmax è andata in overflow perché `exp(100)` è più grande di quanto float32 possa rappresentare. Ogni framework di ML gestisce questo caso con un trucco di due righe. Tu non sapevi che il trucco esistesse.

La stabilità numerica non è una questione teorica. È la differenza tra un addestramento che riesce e uno che fallisce in silenzio. Ogni bug serio di ML che ti troverai a debuggare alla fine si riduce alla virgola mobile.

## Il concetto

### IEEE 754: come i computer memorizzano i numeri reali

I computer memorizzano i numeri reali come valori in virgola mobile secondo lo standard IEEE 754. Un float ha tre parti: un bit di segno, un esponente e una mantissa (significando).

```
Float32 layout (32 bits total):
[1 sign] [8 exponent] [23 mantissa]

Value = (-1)^sign * 2^(exponent - 127) * 1.mantissa
```

La mantissa determina la precisione (quante cifre significative). L'esponente determina l'intervallo (quanto grande o piccolo può essere un numero).

```
Format     Bits   Exponent  Mantissa  Decimal digits  Range (approx)
float64    64     11        52        ~15-16          +/- 1.8e308
float32    32     8         23        ~7-8            +/- 3.4e38
float16    16     5         10        ~3-4            +/- 65,504
bfloat16   16     8         7         ~2-3            +/- 3.4e38
```

float32 ti dà circa 7 cifre decimali di precisione. Significa che sa distinguere 1.0000001 da 1.0000002, ma non 1.00000001 da 1.00000002. Dopo 7 cifre è tutto rumore di arrotondamento.

float16 ti dà circa 3 cifre. Il numero più grande che può rappresentare è 65,504. È inquietantemente piccolo per il ML, dove logit, gradienti e attivazioni superano spesso questo valore.

bfloat16 è la risposta di Google al problema di intervallo di float16. Ha lo stesso esponente a 8 bit di float32 (stesso intervallo, fino a 3.4e38) ma solo 7 bit di mantissa (meno precisione di float16). Per addestrare reti neurali l'intervallo conta più della precisione, quindi di solito vince bfloat16.

### Perché 0.1 + 0.2 != 0.3

Il numero 0.1 non può essere rappresentato esattamente in virgola mobile binaria. In base 2 è una frazione periodica:

```
0.1 in binary = 0.0001100110011001100110011... (repeating forever)
```

Float32 la tronca a 23 bit di mantissa. Il valore memorizzato è circa 0.100000001490116. Allo stesso modo, 0.2 è memorizzato come circa 0.200000002980232. La loro somma è 0.300000004470348, non 0.3.

```
In Python:
>>> 0.1 + 0.2
0.30000000000000004

>>> 0.1 + 0.2 == 0.3
False
```

Per il ML conta perché:

1. Confronti sulla loss come `if loss < threshold` possono dare risposte sbagliate
2. Accumulare molti valori piccoli (aggiornamenti del gradiente su migliaia di passi) si allontana dalla somma vera
3. Checksum e test di riproducibilità falliscono se confronti float con `==`

La soluzione: non confrontare mai float con `==`. Usa `abs(a - b) < epsilon` oppure `math.isclose()`.

### Cancellazione catastrofica

Quando sottrai due numeri in virgola mobile quasi uguali, le cifre significative si annullano e ti resta rumore di arrotondamento promosso a cifre principali.

```
a = 1.0000001    (stored as 1.00000011920929 in float32)
b = 1.0000000    (stored as 1.00000000000000 in float32)

True difference:  0.0000001
Computed:         0.00000011920929

Relative error: 19.2%
```

È un errore relativo del 19% da una singola sottrazione. Nel ML succede ogni volta che:

- Calcoli la varianza di dati con media grande: $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ quando $\mathbb{E}[x]$ è grande
- Sottrai log-probabilità quasi uguali
- Calcoli gradienti con differenze finite usando un epsilon troppo piccolo

La soluzione: riorganizza le formule per evitare di sottrarre numeri grandi e quasi uguali. Per la varianza, usa l'algoritmo di Welford oppure centra prima i dati. Per le log-probabilità, lavora sempre nello spazio logaritmico.

### Overflow e underflow

L'overflow si verifica quando un risultato è troppo grande per essere rappresentato. L'underflow si verifica quando è troppo piccolo (più vicino a zero del più piccolo numero positivo rappresentabile).

```
Float32 boundaries:
  Maximum:  3.4028235e+38
  Minimum positive (normal): 1.175e-38
  Minimum positive (denorm): 1.401e-45
  Overflow:  anything > 3.4e38 becomes inf
  Underflow: anything < 1.4e-45 becomes 0.0
```

La funzione `exp()` è la fonte principale di overflow nel ML:

```
exp(88.7)  = 3.40e+38   (barely fits in float32)
exp(89.0)  = inf         (overflow)
exp(-87.3) = 1.18e-38   (barely above underflow)
exp(-104)  = 0.0         (underflow to zero)
```

La funzione `log()` sbatte nella direzione opposta:

```
log(0.0)   = -inf
log(-1.0)  = nan
log(1e-45) = -103.3      (fine)
log(1e-46) = -inf        (input underflowed to 0, then log(0) = -inf)
```

Nel ML, `exp()` compare in softmax, sigmoide e calcoli di probabilità. `log()` compare in cross-entropy, log-verosimiglianze e divergenza KL. La combinazione `log(exp(x))` è un campo minato senza i trucchi giusti.

### Il trucco log-sum-exp

Calcolare `log(sum(exp(x_i)))` direttamente è numericamente pericoloso. Se un `x_i` è grande, `exp(x_i)` va in overflow. Se tutti gli `x_i` sono molto negativi, ogni `exp(x_i)` va in underflow a zero e `log(0)` vale `-inf`.

Il trucco: sottrai il valore massimo prima di calcolare l'esponenziale.

```math
\log\left(\sum_i \exp(x_i)\right) = \max(x) + \log\left(\sum_i \exp(x_i - \max(x))\right)
```

Perché funziona: dopo aver sottratto `max(x)`, l'esponenziale più grande è `exp(0) = 1`. Nessun overflow è possibile. Almeno un termine della somma vale 1, quindi la somma è almeno 1, e `log(1) = 0`. Nessun underflow a `-inf` è possibile.

Dimostrazione:

```math
\begin{aligned}
& \log\left(\sum_i \exp(x_i)\right) \\
&= \log\left(\sum_i \exp(x_i - c + c)\right) && \text{(add and subtract } c\text{)} \\
&= \log\left(\sum_i \exp(x_i - c) \cdot \exp(c)\right) && (\exp(a+b) = \exp(a) \cdot \exp(b)) \\
&= \log\left(\exp(c) \cdot \sum_i \exp(x_i - c)\right) && \text{(factor out } \exp(c)\text{)} \\
&= c + \log\left(\sum_i \exp(x_i - c)\right) && (\log(a \cdot b) = \log(a) + \log(b))
\end{aligned}
```

Poni `c = max(x)` e l'overflow sparisce.

Questo trucco compare ovunque nel ML:
- Normalizzazione della softmax
- Calcolo della cross-entropy loss
- Somma di log-probabilità nei modelli di sequenza
- Misture di gaussiane
- Inferenza variazionale

### Perché la softmax ha bisogno del trucco della sottrazione del massimo

La softmax converte i logit in probabilità:

```math
\mathop{\mathrm{softmax}}(x_i) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}
```

Senza il trucco, i logit [100, 101, 102] causano overflow:

```
exp(100) = 2.69e43
exp(101) = 7.31e43
exp(102) = 1.99e44
sum      = 2.99e44

2.69e43 > 3.4e38, the float32 maximum, so every term overflows.
exp(88.7) is already at the float32 limit.
exp(100) = inf in float32.
```

Con il trucco, sottrai max(x) = 102:

```
exp(100 - 102) = exp(-2) = 0.135
exp(101 - 102) = exp(-1) = 0.368
exp(102 - 102) = exp(0)  = 1.000
sum = 1.503

softmax = [0.090, 0.245, 0.665]
```

Le probabilità sono identiche. Il calcolo è sicuro. Non è un'ottimizzazione. È un requisito di correttezza.

### NaN e Inf: rilevamento e prevenzione

`nan` (Not a Number) e `inf` (infinito) si propagano come un virus nei calcoli. Un solo `nan` in un aggiornamento del gradiente rende `nan` il peso, che rende `nan` ogni output successivo. L'addestramento muore in un passo.

Come compare `inf`:
- `exp()` di un numero positivo grande
- Divisione per zero: `1.0 / 0.0`
- Overflow di `float32` nelle accumulazioni

Come compare `nan`:
- `0.0 / 0.0`
- `inf - inf`
- `inf * 0`
- `sqrt()` di un numero negativo
- `log()` di un numero negativo
- Qualsiasi operazione aritmetica che coinvolga un `nan` già esistente

Rilevamento:

```python
import math

math.isnan(x)       # True if x is nan
math.isinf(x)       # True if x is +inf or -inf
math.isfinite(x)    # True if x is neither nan nor inf
```

Strategie di prevenzione:

1. Limita gli input di `exp()`: `exp(clamp(x, -80, 80))`
2. Aggiungi un epsilon ai denominatori: `x / (y + 1e-8)`
3. Aggiungi un epsilon dentro `log()`: `log(x + 1e-8)`
4. Usa implementazioni stabili (log-sum-exp, softmax stabile)
5. Gradient clipping per evitare l'esplosione dei pesi
6. Controlla `nan`/`inf` dopo ogni forward pass durante il debug

### Verifica numerica del gradiente

I gradienti analitici (dalla backpropagation) possono contenere bug. La verifica numerica del gradiente li controlla calcolando i gradienti con differenze finite.

La formula della differenza centrata:

```math
\frac{df}{dx} \approx \frac{f(x + h) - f(x - h)}{2h}
```

Ha accuratezza $O(h^2)$, molto meglio della differenza in avanti $(f(x+h) - f(x)) / h$, che è solo $O(h)$.

Scegliere $h$: se è troppo grande l'approssimazione è sbagliata. Se è troppo piccolo la cancellazione catastrofica distrugge il risultato. Un valore tipico va da `h = 1e-5` a `1e-7`.

Il controllo: calcola la differenza relativa tra gradiente analitico e gradiente numerico.

```math
\text{relative\_error} = \frac{\lvert \text{grad}_{\text{analytical}} - \text{grad}_{\text{numerical}} \rvert}{\max(\lvert \text{grad}_{\text{analytical}} \rvert, \lvert \text{grad}_{\text{numerical}} \rvert, 10^{-8})}
```

Regole pratiche:
- relative_error < 1e-7: perfetto, il gradiente è corretto
- relative_error < 1e-5: accettabile, probabilmente corretto
- relative_error > 1e-3: qualcosa non va
- relative_error > 1: il gradiente è completamente sbagliato

Verifica sempre i gradienti quando implementi un nuovo layer o una nuova funzione di loss. PyTorch fornisce `torch.autograd.gradcheck()` per questo.

### Addestramento in precisione mista

Le GPU moderne hanno hardware specializzato (Tensor Core) che calcola le moltiplicazioni di matrici in float16 da 2 a 8 volte più velocemente che in float32. L'addestramento in precisione mista (mixed precision) sfrutta questo:

```
1. Maintain float32 master copy of weights
2. Forward pass in float16 (fast)
3. Compute loss in float32 (prevents overflow)
4. Backward pass in float16 (fast)
5. Scale gradients to float32
6. Update float32 master weights
```

Il problema dell'addestramento solo in float16: i gradienti sono spesso molto piccoli (1e-8 o meno). Float16 manda in underflow a zero tutto ciò che è sotto ~6e-8. Il tuo modello smette di imparare perché tutti gli aggiornamenti del gradiente sono zero.

La soluzione è il loss scaling:

```
1. Multiply loss by a large scale factor (e.g., 1024)
2. Backward pass computes gradients of (loss * 1024)
3. All gradients are 1024x larger (pushed above float16 underflow)
4. Divide gradients by 1024 before updating weights
5. Net effect: same update, but no underflow
```

Il loss scaling dinamico regola il fattore di scala in automatico. Parti da un valore grande (65536). Se i gradienti vanno in overflow a `inf`, dimezzalo. Se passano $N$ passi senza overflow, raddoppialo.

### bfloat16 contro float16: perché bfloat16 vince nell'addestramento

```
float16:   [1 sign] [5 exponent]  [10 mantissa]
bfloat16:  [1 sign] [8 exponent]  [7 mantissa]
```

float16 ha più precisione (10 bit di mantissa contro 7) ma un intervallo limitato (massimo ~65,504). bfloat16 ha meno precisione ma lo stesso intervallo di float32 (massimo ~3.4e38).

Per addestrare reti neurali:

- Attivazioni e logit superano regolarmente 65,504 durante i picchi dell'addestramento. float16 va in overflow; bfloat16 regge.
- Il loss scaling è necessario con float16 ma di solito superfluo con bfloat16, perché il suo intervallo copre tutto lo spettro di grandezze dei gradienti.
- bfloat16 è un semplice troncamento di float32: elimini i 16 bit più bassi della mantissa. La conversione è banale e senza perdite nell'esponente.

float16 è preferito per l'inferenza, dove i valori sono limitati e la precisione conta di più. bfloat16 è preferito per l'addestramento, dove conta di più l'intervallo. Per questo le TPU e le GPU NVIDIA moderne (A100, H100) supportano bfloat16 in modo nativo.

### Gradient clipping

I gradienti esplodono quando crescono in modo esponenziale attraverso molti layer (succede spesso in RNN, reti profonde e transformer). Un solo gradiente grande può corrompere tutti i pesi in un passo.

Due tipi di clipping:

**Clip per valore:** limita ogni elemento del gradiente in modo indipendente.

```
grad = clamp(grad, -max_val, max_val)
```

Semplice, ma può cambiare la direzione del vettore gradiente.

**Clip per norma:** scala l'intero vettore gradiente in modo che la sua norma non superi una soglia.

```
if ||grad|| > max_norm:
    grad = grad * (max_norm / ||grad||)
```

Conserva la direzione del gradiente. È quello che fa `torch.nn.utils.clip_grad_norm_()`. È la scelta standard.

Valori tipici: `max_norm=1.0` per i transformer, `max_norm=0.5` per l'RL, `max_norm=5.0` per reti più semplici.

Il gradient clipping non è un trucchetto. È un meccanismo di sicurezza. Senza, un solo batch anomalo può produrre un gradiente abbastanza grande da rovinare settimane di addestramento.

### I layer di normalizzazione come stabilizzatori numerici

Batch normalization, layer normalization e RMS normalization di solito vengono presentate come regolarizzatori che aiutano l'addestramento a convergere. Sono anche stabilizzatori numerici.

Senza normalizzazione, le attivazioni possono crescere o ridursi in modo esponenziale attraverso i layer:

```
Layer 1: values in [0, 1]
Layer 5: values in [0, 100]
Layer 10: values in [0, 10,000]
Layer 50: values in [0, inf]
```

La normalizzazione ricentra e riscala le attivazioni a ogni layer:

```math
\mathop{\mathrm{LayerNorm}}(x) = \frac{x - \mathop{\mathrm{mean}}(x)}{\mathop{\mathrm{std}}(x) + \epsilon} \cdot \gamma + \beta
```

L'`epsilon` (tipicamente 1e-5) evita la divisione per zero quando tutte le attivazioni sono identiche. I parametri appresi `gamma` e `beta` permettono alla rete di ripristinare qualsiasi scala le serva.

Così i valori restano in un intervallo numericamente sicuro in tutta la rete, evitando sia l'overflow nel forward pass sia l'esplosione dei gradienti nel backward pass.

### Bug numerici comuni nel ML

**Bug: la loss è NaN dopo qualche epoch.**
Causa: i logit sono cresciuti troppo e la softmax è andata in overflow. Oppure il learning rate è troppo alto e i pesi sono divergenti.
Soluzione: usa la softmax stabile (sottrazione del massimo), riduci il learning rate, aggiungi il gradient clipping.

**Bug: la loss è bloccata su log(num_classes).**
Causa: il modello produce probabilità quasi uniformi. Spesso significa che i gradienti svaniscono o che il modello non sta imparando affatto.
Soluzione: controlla che le etichette dei dati siano corrette, verifica la funzione di loss, cerca ReLU morte.

**Bug: l'accuratezza di validazione è più bassa del previsto dell'1-3%.**
Causa: precisione mista senza un loss scaling adeguato. L'underflow dei gradienti azzera in silenzio gli aggiornamenti piccoli.
Soluzione: attiva il loss scaling dinamico, oppure passa a bfloat16.

**Bug: le norme dei gradienti sono 0.0 per alcuni layer.**
Causa: neuroni ReLU morti (tutti gli input negativi), oppure underflow in float16.
Soluzione: usa LeakyReLU o GELU, usa lo scaling dei gradienti, controlla l'inizializzazione dei pesi.

**Bug: il modello funziona su una GPU ma dà risultati diversi su un'altra.**
Causa: ordine di accumulazione in virgola mobile non deterministico. Le riduzioni parallele su GPU sommano in ordini diversi su hardware diverso, e l'addizione in virgola mobile non è associativa.
Soluzione: accetta piccole differenze (1e-6), oppure imposta `torch.use_deterministic_algorithms(True)` e accetta il calo di velocità.

**Bug: `exp()` restituisce `inf` nel calcolo della loss.**
Causa: logit grezzi passati a `exp()` senza il trucco della sottrazione del massimo.
Soluzione: usa `torch.nn.functional.log_softmax()`, che implementa log-sum-exp internamente.

**Bug: l'addestramento diverge dopo il passaggio da float32 a float16.**
Causa: float16 non può rappresentare gradienti di grandezza inferiore a 6e-8 né attivazioni superiori a 65,504.
Soluzione: usa la precisione mista con loss scaling (AMP), oppure usa bfloat16.

```figure
logsumexp-stability
```

## Costruiscilo

### Passo 1: mostra i limiti di precisione della virgola mobile

```python
print("=== Floating Point Precision ===")
print(f"0.1 + 0.2 = {0.1 + 0.2}")
print(f"0.1 + 0.2 == 0.3? {0.1 + 0.2 == 0.3}")
print(f"Difference: {(0.1 + 0.2) - 0.3:.2e}")
```

### Passo 2: implementa la softmax ingenua e quella stabile

```python
import math

def softmax_naive(logits):
    exps = [math.exp(z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def softmax_stable(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

safe_logits = [2.0, 1.0, 0.1]
print(f"Naive:  {softmax_naive(safe_logits)}")
print(f"Stable: {softmax_stable(safe_logits)}")

dangerous_logits = [100.0, 101.0, 102.0]
print(f"Stable: {softmax_stable(dangerous_logits)}")
# softmax_naive(dangerous_logits) would return [nan, nan, nan]
```

### Passo 3: implementa un log-sum-exp stabile

```python
def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))

def logsumexp_stable(values):
    c = max(values)
    return c + math.log(sum(math.exp(v - c) for v in values))

safe = [1.0, 2.0, 3.0]
print(f"Naive:  {logsumexp_naive(safe):.6f}")
print(f"Stable: {logsumexp_stable(safe):.6f}")

large = [500.0, 501.0, 502.0]
print(f"Stable: {logsumexp_stable(large):.6f}")
# logsumexp_naive(large) returns inf
```

### Passo 4: implementa una cross-entropy stabile

```python
def cross_entropy_naive(true_class, logits):
    probs = softmax_naive(logits)
    return -math.log(probs[true_class])

def cross_entropy_stable(true_class, logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = math.log(sum(math.exp(s) for s in shifted))
    log_prob = shifted[true_class] - log_sum_exp
    return -log_prob

logits = [2.0, 5.0, 1.0]
true_class = 1
print(f"Naive:  {cross_entropy_naive(true_class, logits):.6f}")
print(f"Stable: {cross_entropy_stable(true_class, logits):.6f}")
```

### Passo 5: verifica del gradiente

```python
def numerical_gradient(f, x, h=1e-5):
    grad = []
    for i in range(len(x)):
        x_plus = x[:]
        x_minus = x[:]
        x_plus[i] += h
        x_minus[i] -= h
        grad.append((f(x_plus) - f(x_minus)) / (2 * h))
    return grad

def check_gradient(analytical, numerical, tolerance=1e-5):
    for i, (a, n) in enumerate(zip(analytical, numerical)):
        denom = max(abs(a), abs(n), 1e-8)
        rel_error = abs(a - n) / denom
        status = "OK" if rel_error < tolerance else "FAIL"
        print(f"  param {i}: analytical={a:.8f} numerical={n:.8f} "
              f"rel_error={rel_error:.2e} [{status}]")

def f(params):
    x, y = params
    return x**2 + 3*x*y + y**3

def f_grad(params):
    x, y = params
    return [2*x + 3*y, 3*x + 3*y**2]

point = [2.0, 1.0]
analytical = f_grad(point)
numerical = numerical_gradient(f, point)
check_gradient(analytical, numerical)
```

## Usalo

### Simulazione della precisione mista

```python
import struct

def float32_to_float16_round(x):
    packed = struct.pack('f', x)
    f32 = struct.unpack('f', packed)[0]
    packed16 = struct.pack('e', f32)
    return struct.unpack('e', packed16)[0]

def simulate_bfloat16(x):
    packed = struct.pack('f', x)
    as_int = int.from_bytes(packed, 'little')
    truncated = as_int & 0xFFFF0000
    repacked = truncated.to_bytes(4, 'little')
    return struct.unpack('f', repacked)[0]
```

### Gradient clipping

```python
def clip_by_norm(gradients, max_norm):
    total_norm = math.sqrt(sum(g**2 for g in gradients))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        return [g * scale for g in gradients]
    return gradients

grads = [10.0, 20.0, 30.0]
clipped = clip_by_norm(grads, max_norm=5.0)
print(f"Original norm: {math.sqrt(sum(g**2 for g in grads)):.2f}")
print(f"Clipped norm:  {math.sqrt(sum(g**2 for g in clipped)):.2f}")
print(f"Direction preserved: {[c/clipped[0] for c in clipped]} == {[g/grads[0] for g in grads]}")
```

### Rilevamento di NaN/Inf

```python
def check_tensor(name, values):
    has_nan = any(math.isnan(v) for v in values)
    has_inf = any(math.isinf(v) for v in values)
    if has_nan or has_inf:
        print(f"WARNING {name}: nan={has_nan} inf={has_inf}")
        return False
    return True

check_tensor("good", [1.0, 2.0, 3.0])
check_tensor("bad",  [1.0, float('nan'), 3.0])
check_tensor("ugly", [1.0, float('inf'), 3.0])
```

Vedi `code/numerical.py` per le implementazioni complete, con tutti i casi limite dimostrati. Il file `code/numerical.ts` è un port in TypeScript con le stesse funzioni e le stesse demo.

## Mettilo in produzione

Questa lezione produce:
- `code/numerical.py` con softmax stabile, log-sum-exp, cross-entropy, verifica del gradiente e simulazione della precisione mista
- `outputs/prompt-numerical-debugger.md` per diagnosticare NaN/Inf e problemi numerici durante l'addestramento

Queste implementazioni stabili ricompaiono nella Fase 3, quando costruisci il ciclo di addestramento, e nella Fase 4, quando implementi i meccanismi di attenzione.

## Esercizi

1. **Cancellazione catastrofica.** Calcola la varianza di [1000000.0, 1000001.0, 1000002.0] con la formula ingenua $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ in float32. Poi calcolala con l'algoritmo online di Welford. Confronta gli errori rispetto alla varianza vera (0.6667).

2. **Caccia alla precisione.** Trova il più piccolo valore float32 positivo `x` tale che `1.0 + x == 1.0` in Python. È l'epsilon di macchina. Verifica che coincida con `numpy.finfo(numpy.float32).eps`.

3. **Casi limite di log-sum-exp.** Prova la tua funzione `logsumexp_stable` con: (a) tutti i valori uguali, (b) un valore molto più grande degli altri, (c) tutti i valori molto negativi (-1000). Verifica che dia risultati corretti dove la versione ingenua fallisce.

4. **Verifica del gradiente di un layer di rete neurale.** Implementa un singolo layer lineare `y = Wx + b` e il suo backward pass analitico. Usa `numerical_gradient` per verificarne la correttezza con una matrice dei pesi 3x2.

5. **Esperimento di loss scaling.** Simula un addestramento in float16: crea gradienti casuali nell'intervallo [1e-9, 1e-3], convertili in float16 e misura quale frazione diventa zero. Poi applica il loss scaling (moltiplica per 1024), converti in float16, riscala all'indietro e misura di nuovo la frazione di zeri.

### Suggerimenti

**Esercizio 1.** Converti i tre valori con `np.float32` prima di elevarli al quadrato, poi chiama `variance_naive` e `welford_variance`. Un valore vicino a $10^{12}$ in float32 ha una spaziatura molto più grande di 1, quindi aspettati che il risultato ingenuo sia lontano da 0.6667 e quello di Welford vicino.

**Esercizio 2.** Parti da `x = np.float32(1.0)` e dimezzalo finché `np.float32(1.0) + x != np.float32(1.0)`. Tieni ogni valore in float32, poi confronta l'ultimo valore che ha ancora cambiato la somma con `numpy.finfo(numpy.float32).eps`, che vale $2^{-23}$.

**Esercizio 3.** Prevedi prima ogni risposta. Per $n$ valori uguali a $c$, il risultato è $c + \ln n$. Con un valore grande, il risultato è vicino a quel valore. Con valori intorno a -1000, il risultato è vicino a $-1000 + \ln n$, mentre `logsumexp_naive` restituisce `-inf` perché ogni esponenziale va in underflow a 0.

**Esercizio 4.** Per $y = Wx + b$ con una loss $L$, il gradiente rispetto a $W$ è il prodotto esterno tra il gradiente a monte e $x$. Scrivi la loss come funzione di $W$ appiattita, chiama `numerical_gradient` e passa entrambi i risultati a `check_gradient`.

**Esercizio 5.** Campiona le grandezze su scala logaritmica con `10 ** np.random.uniform(-9, -3, n)` e converti con `np.float16`. Float16 non riesce a conservare valori sotto circa $6 \times 10^{-8}$, quindi aspettati che circa un quarto dei valori diventi zero prima dello scaling e quasi nessuno dopo la moltiplicazione per 1024.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| IEEE 754 | "Lo standard dei float" | Standard internazionale che definisce i formati binari in virgola mobile, le regole di arrotondamento e i valori speciali (inf, nan). Ogni CPU e GPU moderna lo implementa. |
| Epsilon di macchina | "Il limite di precisione" | Il più piccolo valore $e$ tale che $1.0 + e \ne 1.0$ in un dato formato float. Per float32 vale circa 1.19e-7. |
| Cancellazione catastrofica | "Perdita di precisione da sottrazione" | Quando sottrai numeri in virgola mobile quasi uguali, le cifre significative si annullano e il rumore di arrotondamento domina il risultato. |
| Overflow | "Numero troppo grande" | Un risultato supera il massimo valore rappresentabile e diventa inf. exp(89) va in overflow in float32. |
| Underflow | "Numero troppo piccolo" | Un risultato è più vicino a zero del più piccolo numero positivo rappresentabile e diventa 0.0. exp(-104) va in underflow in float32. |
| Trucco log-sum-exp | "Prima sottrai il massimo" | Calcolare $\log(\sum \exp(x))$ mettendo in evidenza $\exp(\max(x))$ per evitare overflow e underflow. Si usa in softmax, cross-entropy e calcoli con log-probabilità. |
| Softmax stabile | "Softmax che non esplode" | Sottrarre $\max(\text{logits})$ prima dell'esponenziale. Risultato numericamente identico, nessun overflow possibile. |
| Verifica del gradiente | "Controlla la tua backprop" | Confrontare i gradienti analitici della backpropagation con i gradienti numerici da differenze finite per scovare bug di implementazione. |
| Precisione mista | "Forward in float16, backward in float32" | Usare float a precisione più bassa per le operazioni critiche per la velocità e float a precisione più alta per le operazioni numericamente sensibili. L'accelerazione tipica è 2-3x. |
| Loss scaling | "Evita l'underflow dei gradienti" | Moltiplicare la loss per una costante grande prima della backprop, così i gradienti restano nell'intervallo rappresentabile di float16, poi dividere per la stessa costante prima di aggiornare i pesi. |
| bfloat16 | "Brain floating point" | Il formato a 16 bit di Google con 8 bit di esponente (stesso intervallo di float32) e 7 bit di mantissa (meno precisione di float16). Preferito per l'addestramento. |
| Gradient clipping | "Metti un tetto alla norma del gradiente" | Scalare il vettore gradiente in modo che la sua norma non superi una soglia. Impedisce ai gradienti esplosivi di rovinare i pesi. |
| NaN | "Not a Number" | Valore float speciale prodotto da operazioni non definite (0/0, inf-inf, sqrt(-1)). Si propaga in tutti i calcoli successivi. |
| Inf | "Infinito" | Valore float speciale prodotto da overflow o divisione per zero. Combinato può produrre NaN (inf - inf, inf * 0). |
| Gradiente numerico | "Derivata a forza bruta" | Approssimare una derivata valutando $f(x+h)$ e $f(x-h)$ e dividendo per $2h$. Lento ma affidabile per la verifica. |

## Letture consigliate

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg 1991)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) -- il riferimento definitivo, denso ma completo
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) -- il paper NVIDIA che ha introdotto il loss scaling per l'addestramento in float16
- [AMP: Automatic Mixed Precision (documentazione PyTorch)](https://pytorch.org/docs/stable/amp.html) -- guida pratica alla precisione mista in PyTorch
- [Formato bfloat16 (documentazione Google Cloud TPU)](https://cloud.google.com/tpu/docs/bfloat16) -- perché Google ha scelto questo formato per le TPU
- [Kahan Summation (Wikipedia)](https://en.wikipedia.org/wiki/Kahan_summation_algorithm) -- algoritmo per ridurre l'errore di arrotondamento nelle somme in virgola mobile
