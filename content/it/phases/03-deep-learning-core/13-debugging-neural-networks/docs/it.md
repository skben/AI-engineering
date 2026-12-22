# Debugging delle reti neurali

> La tua rete è stata compilata. È partita. Ha prodotto un numero. Il numero è sbagliato e niente è andato in crash. Benvenuto nel tipo di debugging più difficile -- quello in cui non c'è nessun messaggio di errore.

**Type:** Build
**Languages:** Python, PyTorch
**Prerequisites:** Phase 03 Lessons 01-10 (especially backpropagation, loss functions, optimizers)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Diagnosticare i guasti più comuni delle reti neurali (loss NaN, curva di loss piatta, overfitting, oscillazioni) con strategie di debugging sistematiche
- Applicare la tecnica "overfit one batch" per verificare che l'architettura del modello e il ciclo di addestramento siano corretti
- Ispezionare l'ampiezza dei gradienti, la distribuzione delle attivazioni e la norma dei pesi per individuare problemi di gradienti che svaniscono o esplodono
- Costruire una checklist di debugging che copra pipeline dei dati, architettura del modello, funzione di loss, ottimizzatore e learning rate

## Il problema

Il software tradizionale va in crash quando è rotto. Un puntatore nullo lancia un'eccezione. Un tipo non compatibile fallisce in compilazione. Un errore off-by-one produce un output chiaramente sbagliato.

Le reti neurali non ti concedono questo lusso.

Una rete neurale rotta arriva fino in fondo, stampa un valore di loss e produce predizioni. La loss potrebbe perfino diminuire. Le predizioni potrebbero sembrare plausibili. Ma il modello è sbagliato in silenzio: impara scorciatoie, memorizza il rumore o converge verso un minimo locale inutile. Alcuni ricercatori di Google hanno stimato che il 60-70% del tempo di debugging in ML se ne va in bug "silenziosi", che non producono errori ma degradano la qualità del modello.

La differenza tra un modello che funziona e uno rotto è spesso una singola riga fuori posto: uno `zero_grad()` mancante, una dimensione trasposta, un learning rate sbagliato di un fattore 10. Il classico "Recipe for Training Neural Networks" (2019) si apre proprio così: "The most common neural net mistakes are bugs that don't crash."

Questa lezione ti insegna a trovare quei bug.

## Il concetto

### La mentalità del debugging

Dimentica il debugging a colpi di print e preghiere. Il debugging delle reti neurali richiede un approccio sistematico, perché il ciclo di feedback è lento (da minuti a ore per ogni run di addestramento) e i sintomi sono ambigui (una loss cattiva può significare 20 cose diverse).

La regola d'oro: **parti semplice, aggiungi complessità un pezzo alla volta e verifica ogni pezzo in modo indipendente.**

```mermaid
flowchart TD
    A["Loss not decreasing"] --> B{"Check learning rate"}
    B -->|"Too high"| C["Loss oscillates or explodes"]
    B -->|"Too low"| D["Loss barely moves"]
    B -->|"Reasonable"| E{"Check gradients"}
    E -->|"All zeros"| F["Dead ReLUs or vanishing gradients"]
    E -->|"NaN/Inf"| G["Exploding gradients"]
    E -->|"Normal"| H{"Check data pipeline"}
    H -->|"Labels shuffled"| I["Random-chance accuracy"]
    H -->|"Preprocessing bug"| J["Model learns noise"]
    H -->|"Data is fine"| K{"Check architecture"}
    K -->|"Too small"| L["Underfitting"]
    K -->|"Too deep"| M["Optimization difficulty"]
```

### Sintomo 1: la loss non scende

È la lamentela più comune. Il ciclo di addestramento gira, le epoch passano e la loss resta piatta oppure oscilla in modo selvaggio.

**Learning rate sbagliato.** Troppo alto: la loss oscilla o salta a NaN. Troppo basso: la loss scende così lentamente che sembra piatta. Con Adam, parti da 1e-3. Con SGD, parti da 1e-1 o 1e-2. Prova sempre 3 learning rate distanziati di 10x l'uno dall'altro (per esempio 1e-2, 1e-3, 1e-4) prima di concludere che il problema sia altrove.

**ReLU morte.** Se un neurone ReLU riceve un input molto negativo, restituisce 0 e il suo gradiente è 0. Non si attiverà mai più. Se muoiono abbastanza neuroni, la rete non riesce a imparare. Controllo: stampa la frazione di attivazioni esattamente uguali a 0 dopo ogni layer ReLU. Se più del 50% sono morte, passa a LeakyReLU o riduci il learning rate.

**Gradienti che svaniscono (vanishing gradients).** Nelle reti profonde con attivazioni sigmoid o tanh, i gradienti si riducono in modo esponenziale mentre si propagano all'indietro. Quando arrivano al primo layer valgono ~0. I primi layer smettono di imparare. Soluzione: usa ReLU/GELU, aggiungi connessioni residue oppure usa la batch normalization.

**Gradienti che esplodono (exploding gradients).** Il problema opposto: i gradienti crescono in modo esponenziale. È comune nelle RNN e nelle reti molto profonde. La loss salta a NaN. Soluzione: gradient clipping (`torch.nn.utils.clip_grad_norm_`), learning rate più basso oppure aggiunta di normalizzazione.

### Sintomo 2: la loss scende ma il modello è scadente

La loss scende. L'accuratezza in addestramento arriva al 99%. Ma l'accuratezza sul test è al 55%. Oppure il modello produce output senza senso sui dati reali.

**Overfitting.** Il modello memorizza i dati di addestramento invece di imparare pattern. Il divario tra loss di addestramento e loss di validazione cresce nel tempo. Soluzione: più dati, dropout, weight decay, early stopping, data augmentation.

**Data leakage.** I dati di test sono finiti nell'addestramento. L'accuratezza è sospettosamente alta. Cause comuni: mescolare prima di dividere, preprocessare con statistiche calcolate sull'intero dataset, campioni duplicati tra gli split. Soluzione: prima dividi, poi preprocessa, e controlla i duplicati.

**Errori nelle etichette.** Nella maggior parte dei dataset reali il 5-10% delle etichette è sbagliato (Northcutt et al., 2021 -- "Pervasive Label Errors in Test Sets"). Il modello impara il rumore. Soluzione: usa il confident learning per trovare e correggere gli esempi etichettati male, oppure la loss truncation per ignorare i campioni con loss elevata.

### Sintomo 3: NaN o Inf nella loss

Il valore della loss diventa `nan` o `inf`. L'addestramento è morto.

**Learning rate troppo alto.** Gli aggiornamenti del gradiente vanno così oltre il bersaglio che i pesi esplodono. Soluzione: riducilo di 10x.

**log(0) o log(negativo).** La loss di cross-entropy calcola `log(p)`. Se il tuo modello produce esattamente 0 o una probabilità negativa, il logaritmo esplode. Soluzione: limita le predizioni a `[eps, 1-eps]` con `eps=1e-7`.

**Divisione per zero.** La batch normalization divide per la deviazione standard. Un batch con valori costanti ha std=0. Soluzione: aggiungi un epsilon al denominatore (PyTorch lo fa di default, ma le implementazioni personalizzate potrebbero non farlo).

**Overflow numerico.** Attivazioni grandi passate a `exp()` producono Inf. Il softmax è particolarmente esposto. Soluzione: sottrai il massimo prima dell'esponenziale (il trucco log-sum-exp).

### Tecnica 1: gradient checking

Confronta i gradienti analitici (dalla backprop) con i gradienti numerici (dalle differenze finite). Se non coincidono, il tuo backward pass ha un bug.

Gradiente numerico per il parametro `w`:

```math
\text{grad\_numerical} = \frac{\text{loss}(w + \text{eps}) - \text{loss}(w - \text{eps})}{2 \cdot \text{eps}}
```

Metrica di accordo (differenza relativa):

```math
\text{rel\_diff} = \frac{\lvert \text{grad\_analytical} - \text{grad\_numerical} \rvert}{\max(\lvert \text{grad\_analytical} \rvert, \lvert \text{grad\_numerical} \rvert, 10^{-8})}
```

Se `rel_diff < 1e-5`: corretto. Se `rel_diff > 1e-3`: quasi certamente un bug.

```mermaid
flowchart LR
    A["Parameter w"] --> B["w + eps"]
    A --> C["w - eps"]
    B --> D["Forward pass"]
    C --> E["Forward pass"]
    D --> F["loss+"]
    E --> G["loss-"]
    F --> H["(loss+ - loss-) / 2eps"]
    G --> H
    H --> I["Compare to backprop gradient"]
```

### Tecnica 2: statistiche delle attivazioni

Durante l'addestramento, monitora media e deviazione standard delle attivazioni dopo ogni layer. Le reti sane mantengono attivazioni con media vicina a 0 e std vicina a 1 (dopo la normalizzazione), o almeno limitate.

| Indicatore di salute | Media | Std | Diagnosi |
|-----------------|------|-----|-----------|
| Sana | ~0 | ~1 | La rete impara normalmente |
| Saturata | >>0 o <<0 | ~0 | Attivazioni bloccate su valori estremi |
| Morta | 0 | 0 | I neuroni sono morti (tutti zeri) |
| In esplosione | >>10 | >>10 | Attivazioni che crescono senza limite |

### Tecnica 3: visualizzazione del flusso dei gradienti

Traccia l'ampiezza media del gradiente per ogni layer. In una rete sana, le ampiezze dei gradienti dovrebbero essere grosso modo simili tra i layer. Se i primi layer hanno gradienti 1000x più piccoli degli ultimi, hai gradienti che svaniscono.

```mermaid
graph LR
    subgraph "Healthy Gradient Flow"
        L1["Layer 1<br/>grad: 0.05"] --- L2["Layer 2<br/>grad: 0.04"] --- L3["Layer 3<br/>grad: 0.06"] --- L4["Layer 4<br/>grad: 0.05"]
    end
```

```mermaid
graph LR
    subgraph "Vanishing Gradient Flow"
        V1["Layer 1<br/>grad: 0.0001"] --- V2["Layer 2<br/>grad: 0.003"] --- V3["Layer 3<br/>grad: 0.02"] --- V4["Layer 4<br/>grad: 0.08"]
    end
```

### Tecnica 4: il test overfit-one-batch

La singola tecnica di debugging più importante nel deep learning.

Prendi un batch piccolo (8-32 campioni). Addestra su quel batch per 100+ iterazioni. La loss dovrebbe arrivare quasi a zero e l'accuratezza in addestramento al 100%. Se non succede, il tuo modello o il tuo ciclo di addestramento ha un bug fondamentale: non passare all'addestramento completo.

Questo test intercetta:
- Funzioni di loss rotte
- Backward pass rotti
- Architetture troppo piccole per rappresentare i dati
- Ottimizzatore non collegato ai parametri del modello
- Dati ed etichette disallineati

Richiede 30 secondi e ti risparmia ore di debugging su run di addestramento completi.

### Tecnica 5: learning rate finder

Leslie Smith (2017) ha proposto di far variare il learning rate da molto piccolo (1e-7) a molto grande (10) nell'arco di una epoch, registrando la loss. Traccia la loss in funzione del learning rate. Il learning rate ottimale è circa 10x più piccolo di quello in cui la loss inizia a scendere più rapidamente.

```mermaid
graph TD
    subgraph "LR Finder Plot"
        direction LR
        A["1e-7: loss=2.3"] --> B["1e-5: loss=2.3"]
        B --> C["1e-3: loss=1.8"]
        C --> D["1e-2: loss=0.9 -- steepest"]
        D --> E["1e-1: loss=0.5"]
        E --> F["1.0: loss=NaN -- too high"]
    end
```

Miglior LR in questo esempio: ~1e-3 (un ordine di grandezza prima del punto più ripido).

### Bug comuni in PyTorch

Questi sono i bug che fanno perdere più ore, nel complesso, alla community di PyTorch:

| Bug | Sintomo | Soluzione |
|-----|---------|-----|
| Dimenticare `optimizer.zero_grad()` | I gradienti si accumulano tra i batch, la loss oscilla | Aggiungi `optimizer.zero_grad()` prima di `loss.backward()` |
| Dimenticare `model.eval()` in fase di test | Dropout e batch norm si comportano diversamente, l'accuratezza di test varia tra un run e l'altro | Aggiungi `model.eval()` e `torch.no_grad()` |
| Shape dei tensor sbagliate | Il broadcasting silenzioso produce risultati sbagliati, senza errori | Stampa le shape dopo ogni operazione durante il debugging |
| Disallineamento CPU/GPU | `RuntimeError: expected CUDA tensor` | Usa `.to(device)` sul modello E sui dati |
| Tensor non scollegati (detach) | Il grafo computazionale cresce all'infinito, OOM | Usa `.detach()` o `with torch.no_grad()` |
| Operazioni in-place che rompono autograd | `RuntimeError: modified by in-place operation` | Sostituisci `x += 1` con `x = x + 1` |
| Dati non normalizzati | Loss bloccata al livello del caso | Normalizza gli input a mean=0, std=1 |
| Etichette con dtype sbagliato | La cross-entropy si aspetta `Long`, riceve `Float` | Converti le etichette: `labels.long()` |

### La tabella di debugging principale

| Sintomo | Causa probabile | Prima cosa da provare |
|---------|-------------|-------------------|
| Loss bloccata a -log(1/num_classes) | Il modello predice una distribuzione uniforme | Controlla la pipeline dei dati, verifica che le etichette corrispondano agli input |
| Loss NaN dopo pochi step | Learning rate troppo alto | Riduci il LR di 10x |
| Loss NaN da subito | log(0) o divisione per zero | Aggiungi un epsilon a logaritmi e divisioni |
| Loss che oscilla in modo selvaggio | LR troppo alto o batch size troppo piccolo | Riduci il LR, aumenta il batch size |
| Loss che scende e poi si appiattisce | LR troppo alto per la fase di rifinitura | Aggiungi uno schedule del LR (cosine o step decay) |
| Acc. di addestramento alta, acc. di test bassa | Overfitting | Aggiungi dropout, weight decay, più dati |
| Acc. di addestramento = acc. di test = caso | Il modello non sta imparando nulla | Esegui il test overfit-one-batch |
| Acc. di addestramento = acc. di test ma entrambe basse | Underfitting | Modello più grande, più layer, più feature |
| Gradienti tutti a zero | ReLU morte o grafo computazionale scollegato | Passa a LeakyReLU, controlla `.requires_grad` |
| Memoria esaurita durante l'addestramento | Batch troppo grande o grafo non liberato | Riduci il batch size, usa `torch.no_grad()` per la valutazione |

```figure
learning-curves
```

## Costruiscilo

Un toolkit diagnostico che monitora attivazioni, gradienti e curve di loss. Romperai deliberatamente una rete e userai il toolkit per diagnosticare ogni problema.

### Passo 1: la classe NetworkDebugger

Si aggancia a un modello PyTorch per registrare le statistiche di attivazioni e gradienti per ogni layer.

```python
import torch
import torch.nn as nn
import math


class NetworkDebugger:
    def __init__(self, model):
        self.model = model
        self.activation_stats = {}
        self.gradient_stats = {}
        self.loss_history = []
        self.lr_losses = []
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ReLU, nn.LeakyReLU)):
                hook = module.register_forward_hook(self._make_activation_hook(name))
                self.hooks.append(hook)
                hook = module.register_full_backward_hook(self._make_gradient_hook(name))
                self.hooks.append(hook)

    def _make_activation_hook(self, name):
        def hook(module, input, output):
            with torch.no_grad():
                out = output.detach().float()
                self.activation_stats[name] = {
                    "mean": out.mean().item(),
                    "std": out.std().item(),
                    "fraction_zero": (out == 0).float().mean().item(),
                    "min": out.min().item(),
                    "max": out.max().item(),
                }
        return hook

    def _make_gradient_hook(self, name):
        def hook(module, grad_input, grad_output):
            if grad_output[0] is not None:
                with torch.no_grad():
                    grad = grad_output[0].detach().float()
                    self.gradient_stats[name] = {
                        "mean": grad.mean().item(),
                        "std": grad.std().item(),
                        "abs_mean": grad.abs().mean().item(),
                        "max": grad.abs().max().item(),
                    }
        return hook

    def record_loss(self, loss_value):
        self.loss_history.append(loss_value)

    def check_loss_health(self):
        if len(self.loss_history) < 2:
            return "NOT_ENOUGH_DATA"
        recent = self.loss_history[-10:]
        if any(math.isnan(v) or math.isinf(v) for v in recent):
            return "NAN_OR_INF"
        if len(self.loss_history) >= 20:
            first_half = sum(self.loss_history[:10]) / 10
            second_half = sum(self.loss_history[-10:]) / 10
            if second_half >= first_half * 0.99:
                return "NOT_DECREASING"
        if len(recent) >= 5:
            diffs = [recent[i+1] - recent[i] for i in range(len(recent)-1)]
            if max(diffs) - min(diffs) > 2 * abs(sum(diffs) / len(diffs)):
                return "OSCILLATING"
        return "HEALTHY"

    def check_activations(self):
        issues = []
        for name, stats in self.activation_stats.items():
            if stats["fraction_zero"] > 0.5:
                issues.append(f"DEAD_NEURONS: {name} has {stats['fraction_zero']:.0%} zero activations")
            if abs(stats["mean"]) > 10:
                issues.append(f"EXPLODING_ACTIVATIONS: {name} mean={stats['mean']:.2f}")
            if stats["std"] < 1e-6:
                issues.append(f"COLLAPSED_ACTIVATIONS: {name} std={stats['std']:.2e}")
        return issues if issues else ["HEALTHY"]

    def check_gradients(self):
        issues = []
        grad_magnitudes = []
        for name, stats in self.gradient_stats.items():
            grad_magnitudes.append((name, stats["abs_mean"]))
            if stats["abs_mean"] < 1e-7:
                issues.append(f"VANISHING_GRADIENT: {name} abs_mean={stats['abs_mean']:.2e}")
            if stats["abs_mean"] > 100:
                issues.append(f"EXPLODING_GRADIENT: {name} abs_mean={stats['abs_mean']:.2e}")
        if len(grad_magnitudes) >= 2:
            first_mag = grad_magnitudes[0][1]
            last_mag = grad_magnitudes[-1][1]
            if last_mag > 0 and first_mag / last_mag > 100:
                issues.append(f"GRADIENT_RATIO: first/last = {first_mag/last_mag:.0f}x (vanishing)")
        return issues if issues else ["HEALTHY"]

    def print_report(self):
        print("\n=== NETWORK DEBUGGER REPORT ===")
        print(f"\nLoss health: {self.check_loss_health()}")
        if self.loss_history:
            print(f"  Last 5 losses: {[f'{v:.4f}' for v in self.loss_history[-5:]]}")
        print("\nActivation diagnostics:")
        for item in self.check_activations():
            print(f"  {item}")
        print("\nGradient diagnostics:")
        for item in self.check_gradients():
            print(f"  {item}")
        print("\nPer-layer activation stats:")
        for name, stats in self.activation_stats.items():
            print(f"  {name}: mean={stats['mean']:.4f} std={stats['std']:.4f} zero={stats['fraction_zero']:.1%}")
        print("\nPer-layer gradient stats:")
        for name, stats in self.gradient_stats.items():
            print(f"  {name}: abs_mean={stats['abs_mean']:.2e} max={stats['max']:.2e}")

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
```

### Passo 2: il test overfit-one-batch

```python
def overfit_one_batch(model, x_batch, y_batch, criterion, lr=0.01, steps=200):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    print("\n=== OVERFIT ONE BATCH TEST ===")
    print(f"Batch size: {x_batch.shape[0]}, Steps: {steps}")

    for step in range(steps):
        optimizer.zero_grad()
        output = model(x_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                preds = (output > 0).float() if output.shape[-1] == 1 else output.argmax(dim=1)
                targets = y_batch if y_batch.dim() == 1 else y_batch.squeeze()
                acc = (preds.squeeze() == targets).float().mean().item()
            print(f"  Step {step:3d} | Loss: {loss.item():.6f} | Accuracy: {acc:.1%}")

    final_loss = loss.item()
    if final_loss > 0.1:
        print(f"\n  FAIL: Loss did not converge ({final_loss:.4f}). Model or training loop is broken.")
        return False
    print(f"\n  PASS: Loss converged to {final_loss:.6f}")
    return True
```

### Passo 3: learning rate finder

```python
def find_learning_rate(model, x_data, y_data, criterion, start_lr=1e-7, end_lr=10, steps=100):
    import copy
    original_state = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=start_lr)
    lr_mult = (end_lr / start_lr) ** (1 / steps)

    model.train()
    results = []
    best_loss = float("inf")
    current_lr = start_lr

    print("\n=== LEARNING RATE FINDER ===")

    for step in range(steps):
        optimizer.zero_grad()
        output = model(x_data)
        loss = criterion(output, y_data)

        if math.isnan(loss.item()) or loss.item() > best_loss * 10:
            break

        best_loss = min(best_loss, loss.item())
        results.append((current_lr, loss.item()))

        loss.backward()
        optimizer.step()

        current_lr *= lr_mult
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

    model.load_state_dict(original_state)

    if len(results) < 10:
        print("  Could not complete LR sweep -- loss diverged too quickly")
        return results

    min_loss_idx = min(range(len(results)), key=lambda i: results[i][1])
    suggested_lr = results[max(0, min_loss_idx - 10)][0]

    print(f"  Swept {len(results)} steps from {start_lr:.0e} to {results[-1][0]:.0e}")
    print(f"  Minimum loss {results[min_loss_idx][1]:.4f} at lr={results[min_loss_idx][0]:.2e}")
    print(f"  Suggested learning rate: {suggested_lr:.2e}")

    return results
```

### Passo 4: gradient checker

```python
def _flat_to_multi_index(flat_idx, shape):
    multi_idx = []
    remaining = flat_idx
    for dim in reversed(shape):
        multi_idx.insert(0, remaining % dim)
        remaining //= dim
    return tuple(multi_idx)


def gradient_check(model, x, y, criterion, eps=1e-4):
    model.train()
    x_double = x.double()
    y_double = y.double()
    model_double = model.double()

    print("\n=== GRADIENT CHECK ===")
    overall_max_diff = 0
    checked = 0

    for name, param in model_double.named_parameters():
        if not param.requires_grad:
            continue

        layer_max_diff = 0

        model_double.zero_grad()
        output = model_double(x_double)
        loss = criterion(output, y_double)
        loss.backward()
        analytical_grad = param.grad.clone()

        num_checks = min(5, param.numel())
        for i in range(num_checks):
            idx = _flat_to_multi_index(i, param.shape)
            original = param.data[idx].item()

            param.data[idx] = original + eps
            with torch.no_grad():
                loss_plus = criterion(model_double(x_double), y_double).item()

            param.data[idx] = original - eps
            with torch.no_grad():
                loss_minus = criterion(model_double(x_double), y_double).item()

            param.data[idx] = original

            numerical = (loss_plus - loss_minus) / (2 * eps)
            analytical = analytical_grad[idx].item()

            denom = max(abs(numerical), abs(analytical), 1e-8)
            rel_diff = abs(numerical - analytical) / denom

            layer_max_diff = max(layer_max_diff, rel_diff)
            checked += 1

        overall_max_diff = max(overall_max_diff, layer_max_diff)
        status = "OK" if layer_max_diff < 1e-5 else "MISMATCH"
        print(f"  {name}: max_rel_diff={layer_max_diff:.2e} [{status}]")

    model.float()

    print(f"\n  Checked {checked} parameters")
    if overall_max_diff < 1e-5:
        print("  PASS: Gradients match (rel_diff < 1e-5)")
    elif overall_max_diff < 1e-3:
        print("  WARN: Small differences (1e-5 < rel_diff < 1e-3)")
    else:
        print("  FAIL: Gradient mismatch detected (rel_diff > 1e-3)")
    return overall_max_diff
```

### Passo 5: reti rotte di proposito

Ora applica il toolkit a reti rotte e diagnostica ciascuna.

```python
def demo_broken_networks():
    torch.manual_seed(42)
    x = torch.randn(64, 10)
    y = (x[:, 0] > 0).long()

    print("\n" + "=" * 60)
    print("BUG 1: Learning rate too high (lr=10)")
    print("=" * 60)
    model1 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    debugger1 = NetworkDebugger(model1)
    optimizer1 = torch.optim.SGD(model1.parameters(), lr=10.0)
    criterion = nn.CrossEntropyLoss()
    for step in range(20):
        optimizer1.zero_grad()
        out = model1(x)
        loss = criterion(out, y)
        debugger1.record_loss(loss.item())
        loss.backward()
        optimizer1.step()
    debugger1.print_report()
    debugger1.remove_hooks()

    print("\n" + "=" * 60)
    print("BUG 2: Dead ReLUs from bad initialization")
    print("=" * 60)
    model2 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
    with torch.no_grad():
        for m in model2.modules():
            if isinstance(m, nn.Linear):
                m.weight.fill_(-1.0)
                m.bias.fill_(-5.0)
    debugger2 = NetworkDebugger(model2)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    for step in range(50):
        optimizer2.zero_grad()
        out = model2(x)
        loss = criterion(out, y)
        debugger2.record_loss(loss.item())
        loss.backward()
        optimizer2.step()
    debugger2.print_report()
    debugger2.remove_hooks()

    print("\n" + "=" * 60)
    print("BUG 3: Missing zero_grad (gradients accumulate)")
    print("=" * 60)
    model3 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    debugger3 = NetworkDebugger(model3)
    optimizer3 = torch.optim.SGD(model3.parameters(), lr=0.01)
    for step in range(50):
        out = model3(x)
        loss = criterion(out, y)
        debugger3.record_loss(loss.item())
        loss.backward()
        optimizer3.step()
    debugger3.print_report()
    debugger3.remove_hooks()

    print("\n" + "=" * 60)
    print("HEALTHY NETWORK: Correct setup for comparison")
    print("=" * 60)
    model_good = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    debugger_good = NetworkDebugger(model_good)
    optimizer_good = torch.optim.Adam(model_good.parameters(), lr=1e-3)
    for step in range(50):
        optimizer_good.zero_grad()
        out = model_good(x)
        loss = criterion(out, y)
        debugger_good.record_loss(loss.item())
        loss.backward()
        optimizer_good.step()
    debugger_good.print_report()
    debugger_good.remove_hooks()

    print("\n" + "=" * 60)
    print("OVERFIT-ONE-BATCH TEST (healthy model)")
    print("=" * 60)
    model_test = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    overfit_one_batch(model_test, x[:8], y[:8], criterion)

    print("\n" + "=" * 60)
    print("LEARNING RATE FINDER")
    print("=" * 60)
    model_lr = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    find_learning_rate(model_lr, x, y, criterion)

    print("\n" + "=" * 60)
    print("GRADIENT CHECK")
    print("=" * 60)
    model_grad = nn.Sequential(nn.Linear(10, 8), nn.ReLU(), nn.Linear(8, 2))
    gradient_check(model_grad, x[:4], y[:4], criterion)
```

## Usalo

### Strumenti integrati di PyTorch

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(768, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)

with torch.autograd.detect_anomaly():
    output = model(input_tensor)
    loss = criterion(output, target)
    loss.backward()

for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad_mean={param.grad.abs().mean():.2e}")
```

### Integrazione con Weights & Biases

```python
import wandb

wandb.init(project="debug-training")

for epoch in range(100):
    loss = train_one_epoch()
    wandb.log({
        "loss": loss,
        "lr": optimizer.param_groups[0]["lr"],
        "grad_norm": torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")),
    })

    for name, param in model.named_parameters():
        if param.grad is not None:
            wandb.log({f"grad/{name}": wandb.Histogram(param.grad.cpu().numpy())})
```

### TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/debug_experiment")

for epoch in range(100):
    loss = train_one_epoch()
    writer.add_scalar("Loss/train", loss, epoch)

    for name, param in model.named_parameters():
        writer.add_histogram(f"weights/{name}", param, epoch)
        if param.grad is not None:
            writer.add_histogram(f"gradients/{name}", param.grad, epoch)
```

### La checklist di debugging (prima dell'addestramento completo)

1. Esegui il test overfit-one-batch. Se fallisce, fermati.
2. Stampa il riepilogo del modello: verifica che il numero di parametri sia ragionevole.
3. Esegui un singolo forward pass con dati casuali: controlla la shape dell'output.
4. Addestra per 5 epoch: verifica che la loss scenda.
5. Controlla le statistiche delle attivazioni: nessun layer morto, nessuna esplosione.
6. Controlla il flusso dei gradienti: niente gradienti che svaniscono o esplodono.
7. Verifica la pipeline dei dati: stampa 5 campioni casuali con le loro etichette.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-nn-debugger.md` -- un prompt per diagnosticare i fallimenti nell'addestramento delle reti neurali
- `outputs/skill-debug-checklist.md` -- una checklist ad albero decisionale per il debugging dei problemi di addestramento

Pattern di deploy chiave per il debugging:
- Aggiungi hook di monitoraggio agli script di addestramento in produzione
- Registra le statistiche di attivazioni e gradienti su W&B o TensorBoard ogni N step
- Implementa allarmi automatici per loss NaN, neuroni morti (>80% zeri) o esplosione dei gradienti
- Esegui sempre il test overfit-one-batch quando cambi architettura o pipeline dei dati

## Esercizi

1. **Aggiungi un rilevatore di gradienti che esplodono.** Modifica `NetworkDebugger` in modo che rilevi quando i gradienti superano una soglia e suggerisca automaticamente un valore di gradient clipping. Provalo su una rete di 20 layer senza normalizzazione.

2. **Costruisci un "resuscitatore" di neuroni morti.** Scrivi una funzione che identifichi i neuroni ReLU morti (che restituiscono sempre 0) e reinizializzi i loro pesi in ingresso con l'inizializzazione di Kaiming. Mostra che così si recupera una rete in cui più del 70% dei neuroni è morto.

3. **Implementa il learning rate finder con i grafici.** Estendi `find_learning_rate` in modo che salvi i risultati in un CSV e scrivi uno script separato che legga il CSV e mostri la curva LR vs loss con matplotlib. Individua il LR ottimale per ResNet-18 su CIFAR-10.

4. **Crea un validatore della pipeline dei dati.** Scrivi una funzione che controlli: campioni duplicati tra gli split di train/test, squilibrio nella distribuzione delle etichette (rapporto >10:1), normalizzazione degli input (media vicina a 0, std vicina a 1) e valori NaN/Inf nei dati. Eseguila su un dataset corrotto di proposito.

5. **Fai il debugging di un fallimento reale.** Prendi il mini-framework della Lezione 10, introduci un bug sottile (per esempio trasponi la matrice dei pesi nel backward) e usa il gradient checking per individuare esattamente quale parametro ha gradienti errati. Documenta il processo di debugging.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Bug silenzioso | "Gira ma dà risultati sbagliati" | Un bug che non produce errori ma degrada la qualità del modello -- la modalità di guasto dominante in ML |
| ReLU morta | "I neuroni sono morti" | Un neurone ReLU il cui input è sempre negativo, quindi restituisce 0 e riceve gradiente 0 in modo permanente |
| Gradienti che svaniscono | "I primi layer smettono di imparare" | I gradienti si riducono in modo esponenziale attraverso i layer, congelando di fatto i pesi dei primi layer |
| Gradienti che esplodono | "La loss è andata a NaN" | I gradienti crescono in modo esponenziale attraverso i layer, causando aggiornamenti dei pesi così grandi da andare in overflow |
| Gradient checking | "Verificare che la backprop sia corretta" | Confrontare i gradienti analitici della backprop con i gradienti numerici ottenuti dalle differenze finite |
| Overfit-one-batch | "Il test di debugging più importante" | Addestrare su un solo batch piccolo per verificare che il modello SIA IN GRADO di imparare -- se non ci riesce, qualcosa è rotto alla base |
| LR finder | "Una scansione per trovare il learning rate giusto" | Aumentare in modo esponenziale il learning rate nell'arco di una epoch e scegliere il valore appena prima che la loss diverga |
| Data leakage | "I dati di test sono finiti nell'addestramento" | Quando informazioni del test set contaminano l'addestramento, producendo un'accuratezza artificialmente alta |
| Statistiche delle attivazioni | "Monitorare la salute dei layer" | Tracciare media, std e frazione di zeri dell'output di ogni layer per rilevare neuroni morti, saturi o in esplosione |
| Gradient clipping | "Limitare l'ampiezza del gradiente" | Ridimensionare i gradienti quando la loro norma supera una soglia, evitando aggiornamenti esplosivi |

## Letture consigliate

- Smith, "Cyclical Learning Rates for Training Neural Networks" (2017) -- il paper che introduce il learning rate range test (LR finder)
- Northcutt et al., "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks" (2021) -- dimostra che il 3-6% delle etichette in ImageNet, CIFAR-10 e altri benchmark importanti è sbagliato
- Zhang et al., "Understanding Deep Learning Requires Rethinking Generalization" (2017) -- il paper che mostra che le reti neurali possono memorizzare etichette casuali, ed è per questo che il test overfit-one-batch funziona
- Documentazione di PyTorch su `torch.autograd.detect_anomaly` e `torch.autograd.set_detect_anomaly` per il rilevamento integrato di NaN/Inf
