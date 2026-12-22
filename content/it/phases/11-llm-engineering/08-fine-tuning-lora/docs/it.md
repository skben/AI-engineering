# Fine-tuning con LoRA e QLoRA

> Il fine-tuning completo di un modello da 7B richiede 56GB di VRAM. Tu non li hai. Nemmeno la maggior parte delle aziende. LoRA ti permette di fare il fine-tuning dello stesso modello in 6GB, addestrando meno dell'1% dei parametri. Non è un compromesso: sulla maggior parte dei task eguaglia la qualità del fine-tuning completo. L'intero ecosistema del fine-tuning open source si regge su questo trucco.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lesson 06 (Instruction Tuning / SFT)
**Time:** ~75 minutes
**Related:** Phase 10 covers the SFT/DPO loops from scratch. This lesson plugs those into the 2026 PEFT toolkits (PEFT, TRL, Unsloth, Axolotl, LLaMA-Factory).

## Obiettivi di apprendimento

- Implementare LoRA iniettando matrici adapter a basso rango (A e B) nei layer di attenzione di un modello preaddestrato
- Calcolare il risparmio di parametri di LoRA rispetto al fine-tuning completo: un rango $r$ con dimensione $d_{\text{model}}$ addestra $2 \cdot r \cdot d$ parametri invece di $d^2$
- Fare il fine-tuning di un modello con QLoRA (base quantizzata a 4 bit + adapter LoRA) per farlo stare nella memoria di una GPU consumer
- Fondere i pesi LoRA nel modello base per il deploy e confrontare la velocità di inferenza con e senza adapter

## Il problema

Hai un modello base. Llama 3 8B. Vuoi che risponda ai ticket di assistenza clienti con il tono di voce della tua azienda. La risposta è SFT. Ma l'SFT ha un problema di costi.

Il fine-tuning completo aggiorna ogni parametro del modello. Llama 3 8B ha 8 miliardi di parametri. In fp16 ogni parametro occupa 2 byte. Sono 16GB solo per caricare i pesi. Durante l'addestramento servono anche i gradienti (16GB), gli stati dell'optimizer per Adam (32GB per momento + varianza) e le attivazioni. Totale: circa 56GB di VRAM per un singolo modello da 8B.

Una A100 da 80GB ci sta a malapena. Due A100 costano 3-4 $/ora sui cloud provider. Addestrare per 3 epoch su 50.000 esempi richiede 6-10 ore. Sono 30-40 $ per esperimento. Fai 10 esperimenti per trovare gli iperparametri giusti e hai speso 400 $ prima di fare il deploy di qualsiasi cosa.

Scala il discorso a Llama 3 70B e i numeri diventano assurdi. 140GB solo per i pesi. Serve un cluster. Più di 100 $ per esperimento.

C'è anche un problema più profondo. Il fine-tuning completo modifica ogni peso del modello. Se fai il fine-tuning su dati di assistenza clienti, puoi degradare le capacità generali del modello. Si chiama catastrophic forgetting (dimenticanza catastrofica). Il modello migliora sul tuo task e peggiora in tutto il resto.

Ti serve un metodo che addestri meno parametri, usi meno memoria e non distrugga le conoscenze già presenti nel modello.

## Il concetto

### LoRA: Low-Rank Adaptation

Edward Hu e colleghi di Microsoft hanno pubblicato LoRA nel giugno 2021. L'intuizione del paper: gli aggiornamenti dei pesi durante il fine-tuning hanno un rango intrinseco basso. Non serve aggiornare tutti i 16,7 milioni di parametri di una matrice di pesi 4096x4096. L'informazione utile dell'aggiornamento può essere catturata da una matrice di rango 16 o 32.

Ecco la matematica. Un layer lineare standard calcola:

```math
y = Wx
```

Dove $W$ è una matrice $d_{\text{out}} \times d_{\text{in}}$. Per una proiezione di attenzione 4096x4096 sono 16.777.216 parametri.

LoRA congela $W$ e aggiunge una decomposizione a basso rango:

```math
y = Wx + BAx
```

Dove $B$ è $(d_{\text{out}} \times r)$ e $A$ è $(r \times d_{\text{in}})$. Il rango $r$ è molto più piccolo di $d$: di solito 8, 16 o 32.

Per $r=16$ su un layer 4096x4096:
- Parametri originali: 4096 x 4096 = 16.777.216
- Parametri LoRA: (4096 x 16) + (16 x 4096) = 65.536 + 65.536 = 131.072
- Riduzione: 131.072 / 16.777.216 = 0,78%

Addestri lo 0,78% dei parametri e ottieni il 95-100% della qualità.

```mermaid
graph LR
    X["Input x"] --> W["Frozen W (d x d)"]
    X --> A["A (r x d)"]
    A --> B["B (d x r)"]
    W --> Plus["+ (merge)"]
    B --> Plus
    Plus --> Y["Output y"]

    style W fill:#1a1a2e,stroke:#e94560,color:#fff
    style A fill:#0f3460,stroke:#16213e,color:#fff
    style B fill:#0f3460,stroke:#16213e,color:#fff
```

A viene inizializzata con una gaussiana casuale. B viene inizializzata a zero. Quindi il contributo di LoRA parte da zero: il modello inizia l'addestramento dal suo comportamento originale e impara gradualmente l'adattamento.

### Il fattore di scala: alpha

LoRA introduce un fattore di scala $\alpha$ che controlla quanto l'aggiornamento a basso rango influisce sull'output:

```math
y = Wx + \frac{\alpha}{r} \cdot BAx
```

Quando $\alpha = r$, la scala è 1x. Quando $\alpha = 2r$ (il default comune), la scala è 2x. Questo iperparametro controlla il learning rate del percorso LoRA indipendentemente dal learning rate di base.

Indicazioni pratiche:
- $\alpha = 2 \cdot \text{rank}$ è una convenzione diffusa nella community (il paper originale usava $\alpha = \text{rank}$ nella maggior parte degli esperimenti)
- $\alpha = \text{rank}$ dà una scala 1x, prudente ma stabile
- Un $\alpha$ più alto significa aggiornamenti più grandi a ogni step, il che può accelerare la convergenza o causare instabilità

### Dove applicare LoRA

Un transformer ha molti layer lineari. Non serve aggiungere LoRA a tutti. Il paper originale ha provato diverse combinazioni:

| Layer di destinazione | Parametri addestrabili (7B) | Qualità |
|--------------|----------------------|---------|
| solo q_proj | 4.7M | Buona |
| q_proj + v_proj | 9.4M | Migliore |
| q_proj + k_proj + v_proj + o_proj | 18.9M | La migliore per l'attenzione |
| Tutti i layer lineari (attenzione + MLP) | 37.7M | Guadagno marginale, 2x parametri |

Il punto ottimale per la maggior parte dei task: q_proj + v_proj. Colpisce le proiezioni di query e value nella self-attention, che controllano a cosa il modello presta attenzione e quali informazioni estrae. Aggiungere i layer MLP aiuta nei task complessi come la generazione di codice, ma raddoppia il numero di parametri con rendimenti decrescenti sui task più semplici.

### Scelta del rango

Il rango $r$ controlla l'espressività dell'adattamento:

| Rango | Parametri addestrabili (per layer) | Ideale per |
|------|---------------------------|----------|
| 4 | 32,768 | Classificazione semplice, sentiment |
| 8 | 65,536 | Q&A su un solo dominio, riassunti |
| 16 | 131,072 | Task multi-dominio, seguire istruzioni |
| 32 | 262,144 | Ragionamento complesso, generazione di codice |
| 64 | 524,288 | Rendimenti decrescenti per la maggior parte dei task |
| 128 | 1,048,576 | Raramente giustificato |

Hu et al. hanno mostrato che $r=4$ cattura già la maggior parte dell'adattamento per i task semplici. $r=8$ e $r=16$ sono le scelte più comuni nella pratica. Oltre $r=64$ la qualità raramente migliora e si comincia a perdere il vantaggio di memoria di LoRA.

### QLoRA: quantizzazione a 4 bit + LoRA

Tim Dettmers e colleghi dell'Università di Washington hanno pubblicato QLoRA nel maggio 2023. L'idea: quantizzare il modello base congelato a precisione 4 bit, poi montare sopra adapter LoRA in fp16.

Questo cambia radicalmente l'equazione della memoria:

| Metodo | Memoria dei pesi (7B) | Memoria per l'addestramento (7B) | GPU richiesta |
|--------|-------------------|---------------------|-------------|
| Fine-tuning completo (fp16) | 14GB | ~56GB | 1x A100 80GB |
| LoRA (base fp16) | 14GB | ~18GB | 1x A100 40GB |
| QLoRA (base a 4 bit) | 3.5GB | ~6GB | 1x RTX 3090 24GB |

QLoRA dà tre contributi tecnici:

**NF4 (Normal Float 4-bit)**: un nuovo tipo di dato pensato apposta per i pesi delle reti neurali. I pesi delle reti neurali seguono una distribuzione più o meno normale. NF4 colloca i suoi 16 livelli di quantizzazione ai quantili di una distribuzione normale standard. Dal punto di vista della teoria dell'informazione è ottimale per dati distribuiti normalmente. Perde meno informazione della quantizzazione uniforme a 4 bit (INT4) o del Float4 standard.

**Double quantization**: anche le costanti di quantizzazione occupano memoria. Ogni blocco di 64 pesi richiede un fattore di scala fp32 (4 byte). Per un modello da 7B sono 0.4GB in più. La double quantization quantizza queste costanti in fp8 e riduce l'overhead a 0.1GB. Poco, ma si somma.

**Paged optimizer**: durante l'addestramento, gli stati dell'optimizer (momento e varianza di Adam) possono superare la memoria della GPU sulle sequenze lunghe. I paged optimizer usano la memoria unificata di NVIDIA per spostare automaticamente gli stati dell'optimizer nella RAM della CPU quando la memoria della GPU si esaurisce, e per riportarli indietro quando servono. Evita i crash per OOM al prezzo di un po' di throughput.

### La questione della qualità

Ridurre i parametri o quantizzare la base peggiora la qualità? I risultati di più paper:

| Metodo | MMLU (5-shot) | MT-Bench | HumanEval |
|--------|--------------|----------|-----------|
| Fine-tuning completo (Llama 2 7B) | 48.3 | 6.72 | 14.6 |
| LoRA r=16 | 47.9 | 6.68 | 14.0 |
| QLoRA r=16 (NF4) | 47.5 | 6.61 | 13.4 |
| QLoRA r=64 (NF4) | 48.1 | 6.70 | 14.2 |

LoRA con $r=16$ è entro l'1% del fine-tuning completo sulla maggior parte dei benchmark. QLoRA con $r=16$ perde ancora una frazione di punto percentuale. QLoRA con $r=64$ eguaglia in sostanza il fine-tuning completo usando il 90% di memoria in meno.

### Costi nel mondo reale

Fine-tuning di Llama 3 8B su 50.000 esempi (3 epoch):

| Metodo | GPU | Tempo | Costo |
|--------|-----|------|------|
| Fine-tuning completo | 2x A100 80GB | 8 ore | ~$32 |
| LoRA r=16 | 1x A100 40GB | 4 ore | ~$8 |
| QLoRA r=16 | 1x RTX 4090 24GB | 6 ore | ~$5 |
| QLoRA r=16 (Unsloth) | 1x RTX 4090 24GB | 2.5 ore | ~$2 |
| QLoRA r=16 | 1x T4 16GB | 12 ore | ~$4 |

QLoRA su una singola GPU consumer costa meno di un pranzo. Per questo la community del fine-tuning dei modelli open-weight è esplosa nel 2023 e per questo, nel 2026, ogni framework di addestramento qui sotto include QLoRA di default.

### Lo stack PEFT del 2026

| Framework | Cos'è | Scegli quando |
|-----------|-----------|-----------|
| **Hugging Face PEFT** | La libreria canonica per LoRA/QLoRA/DoRA/IA3 | Vuoi controllo totale e il tuo ciclo di addestramento è già su `transformers.Trainer` |
| **TRL** | I trainer di HF per l'apprendimento da feedback (SFT, DPO, GRPO, PPO, ORPO) | Ti serve DPO/GRPO dopo l'SFT; è costruita sopra PEFT |
| **Unsloth** | Riscrittura con kernel Triton del forward/backward pass | Vuoi uno speedup di 2-5x e metà della VRAM senza perdita di accuratezza; famiglie Llama/Mistral/Qwen |
| **Axolotl** | Wrapper con configurazione YAML su PEFT + TRL + DeepSpeed + Unsloth | Vuoi run di addestramento riproducibili e versionati |
| **LLaMA-Factory** | GUI/CLI/API su PEFT + TRL | Vuoi fare fine-tuning senza scrivere codice; oltre 100 famiglie di modelli supportate |
| **torchtune** | Recipe native PyTorch, senza dipendenza da `transformers` | Vuoi poche dipendenze e la tua organizzazione ha già standardizzato su PyTorch |

Regola pratica: uso di ricerca o esperimento una tantum → PEFT. Pipeline di produzione ripetibile → Axolotl con i kernel Unsloth attivi. Prototipazione usa e getta → LLaMA-Factory.

### Fondere gli adapter

Dopo l'addestramento hai due cose: il modello base congelato e un piccolo adapter LoRA (di solito 10-100MB). Puoi:

1. **Tenerli separati**: carichi il modello base, poi carichi l'adapter sopra. Cambi adapter per task diversi. È così che si servono più varianti con fine-tuning a partire da un solo modello base.

2. **Fonderli in modo permanente**: calcoli $W' = W + (\alpha/r) \cdot BA$ e salvi il risultato come nuovo modello completo. Il modello fuso ha le stesse dimensioni dell'originale. Nessun overhead in inferenza. Nessun adapter da gestire.

Per servire più task (adapter per l'assistenza clienti, per il codice, per la traduzione) tienili separati. Per fare il deploy di un singolo modello specializzato, fondili.

Tecniche avanzate di fusione per combinare più adapter:

- **TIES-Merging** (Yadav et al. 2023): elimina i parametri di piccola magnitudine, risolve i conflitti di segno, poi fonde. Riduce l'interferenza tra gli adapter.
- **DARE** (Yu et al. 2023): scarta a caso alcuni parametri dell'adapter prima della fusione e riscala il resto. Sorprendentemente efficace nel combinare capacità diverse.
- **Task arithmetic**: si sommano o si sottraggono semplicemente i pesi degli adapter. Sommare un adapter "code" e un adapter "math" spesso produce un modello bravo in entrambi.

### Quando NON fare fine-tuning

Il fine-tuning è la terza opzione, non la prima.

**Prima: prompt engineering.** Scrivi un system prompt migliore. Aggiungi esempi few-shot. Usa la chain-of-thought. Non costa nulla e richiede pochi minuti. Se con il prompting arrivi all'80% del risultato, probabilmente non ti serve il fine-tuning.

**Seconda: RAG.** Se il modello deve conoscere i tuoi dati specifici (documenti, knowledge base, catalogo prodotti), il retrieval costa meno ed è più facile da mantenere che inserire tutto nei pesi. Vedi la Lezione 06.

**Terza: fine-tuning.** Usalo quando serve che il modello adotti uno stile, un formato o uno schema di ragionamento specifico che il prompting non riesce a ottenere. Quando serve un output strutturato coerente. Quando devi distillare un modello più grande in uno più piccolo. Quando la latenza conta e non puoi permetterti i token in più del prompting few-shot.

```mermaid
graph TD
    Start["Need better model behavior?"] --> PE["Try prompt engineering"]
    PE -->|"Works"| Done["Ship it"]
    PE -->|"Not enough"| RAG["Need external knowledge?"]
    RAG -->|"Yes"| RAGBuild["Build RAG pipeline"]
    RAG -->|"No, need style/format change"| FT["Fine-tune with LoRA/QLoRA"]
    RAGBuild -->|"Works"| Done
    RAGBuild -->|"Also need style change"| FT
    FT --> Done

    style Start fill:#1a1a2e,stroke:#e94560,color:#fff
    style Done fill:#0f3460,stroke:#16213e,color:#fff
```

```figure
lora-params
```

## Costruiscilo

Implementiamo LoRA da zero in puro PyTorch. Nessuna libreria. Nessuna magia. Costruirai il layer LoRA, lo inietterai in un modello, lo addestrerai e fonderai di nuovo i pesi.

### Passo 1: il layer LoRA

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.A = nn.Parameter(torch.randn(in_features, rank) * (1 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x):
        return (x @ self.A @ self.B) * self.scaling
```

A viene inizializzata con valori casuali scalati. B viene inizializzata a zero. Il prodotto BA parte da zero, quindi il modello inizia con il suo comportamento originale.

### Passo 2: layer lineare avvolto con LoRA

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

Il layer lineare originale è congelato. Solo i parametri LoRA (A e B) sono addestrabili.

### Passo 3: iniettare LoRA in un modello

```python
def inject_lora(model, target_modules, rank=8, alpha=16):
    for param in model.parameters():
        param.requires_grad = False

    lora_layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(t in name for t in target_modules):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = dict(model.named_modules())[parent_name]
                lora_linear = LinearWithLoRA(module, rank, alpha)
                setattr(parent, child_name, lora_linear)
                lora_layers[name] = lora_linear
    return lora_layers
```

Per prima cosa congela ogni parametro del modello. Poi percorri l'albero del modello, trova i layer lineari che corrispondono ai nomi di destinazione e sostituiscili con le versioni avvolte con LoRA. Le matrici LoRA A e B sono gli unici parametri addestrabili di tutto il modello.

### Passo 4: contare i parametri

```python
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100 * trainable / total if total > 0 else 0
    }
```

### Passo 5: fondere i pesi

```python
def merge_lora_weights(model):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            with torch.no_grad():
                merged = (
                    module.lora.A @ module.lora.B
                ) * module.lora.scaling
                module.linear.weight.data += merged.T
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            if parent_name:
                parent = dict(model.named_modules())[parent_name]
            else:
                parent = model
            setattr(parent, child_name, module.linear)
```

Dopo la fusione i layer LoRA non ci sono più. Il modello ha le stesse dimensioni dell'originale, con l'adattamento incorporato nei pesi. Nessun overhead in inferenza.

### Passo 6: quantizzazione QLoRA simulata

```python
def quantize_to_nf4(tensor, block_size=64):
    blocks = tensor.reshape(-1, block_size)
    scales = blocks.abs().max(dim=1, keepdim=True).values / 7.0
    scales = torch.clamp(scales, min=1e-8)
    quantized = torch.round(blocks / scales).clamp(-8, 7).to(torch.int8)
    return quantized, scales

def dequantize_from_nf4(quantized, scales, original_shape):
    dequantized = quantized.float() * scales
    return dequantized.reshape(original_shape)
```

Questo codice simula la quantizzazione a 4 bit mappando i pesi in 16 livelli discreti all'interno di blocchi da 64. Il QLoRA di produzione usa la libreria bitsandbytes per un vero NF4 su GPU.

### Passo 7: ciclo di addestramento

```python
def train_lora(model, data, epochs=5, lr=1e-3, batch_size=4):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    criterion = nn.MSELoss()

    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        indices = torch.randperm(len(data["inputs"]))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i + batch_size]
            x = data["inputs"][batch_idx]
            y = data["targets"][batch_idx]

            output = model(x)
            loss = criterion(output, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)

    return losses
```

### Passo 8: demo completa

```python
def demo():
    torch.manual_seed(42)
    d_model = 256
    n_classes = 10

    model = nn.Sequential(
        nn.Linear(d_model, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, n_classes),
    )

    n_samples = 500
    x = torch.randn(n_samples, d_model)
    y = torch.randint(0, n_classes, (n_samples,))
    y_onehot = torch.zeros(n_samples, n_classes).scatter_(1, y.unsqueeze(1), 1.0)

    data = {"inputs": x, "targets": y_onehot}

    params_before = count_parameters(model)

    lora_layers = inject_lora(
        model, target_modules=["0", "2"], rank=8, alpha=16
    )

    params_after = count_parameters(model)

    losses = train_lora(model, data, epochs=20, lr=1e-3)

    merge_lora_weights(model)
    params_merged = count_parameters(model)

    return {
        "params_before": params_before,
        "params_after": params_after,
        "params_merged": params_merged,
        "losses": losses,
    }
```

La demo crea un piccolo modello, inietta LoRA in due layer, lo addestra e fonde di nuovo i pesi. Il numero di parametri addestrabili passa da tutti a circa l'1% durante l'addestramento LoRA, poi dopo la fusione si torna all'architettura originale.

## Usalo

Con l'ecosistema Hugging Face, LoRA su un modello reale richiede circa 20 righe:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

Per QLoRA, aggiungi la quantizzazione di bitsandbytes:

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=bnb_config,
    device_map="auto",
)

model = get_peft_model(model, lora_config)
```

Tutto qui. Stesso ciclo di addestramento. Stessa pipeline di dati. Il modello base ora vive in 4 bit, gli adapter LoRA si addestrano in fp16 e il tutto sta in 6GB.

Per l'addestramento con il Trainer di Hugging Face:

```python
from transformers import TrainingArguments, Trainer
from datasets import load_dataset

dataset = load_dataset("tatsu-lab/alpaca", split="train[:5000]")

training_args = TrainingArguments(
    output_dir="./lora-llama",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="paged_adamw_8bit",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

model.save_pretrained("./lora-adapter")
```

L'adapter salvato pesa 10-100MB. Il modello base resta intatto. Puoi condividere gli adapter sull'Hugging Face Hub senza ridistribuire il modello completo.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-lora-advisor.md` -- un prompt che ti aiuta a decidere rango LoRA, moduli di destinazione e iperparametri per il tuo task specifico
- `outputs/skill-fine-tuning-guide.md` -- una skill che insegna agli agent l'albero decisionale su quando e come fare fine-tuning

## Esercizi

1. **Studio di ablazione sul rango.** Esegui la demo con rango 2, 4, 8, 16, 32 e 64. Traccia la loss finale in funzione del rango. Trova il punto di rendimenti decrescenti in cui raddoppiare il rango non dimezza più la loss. Per un semplice task di classificazione su feature a 256 dimensioni, dovrebbe essere intorno a r=8-16.

2. **Confronto dei moduli di destinazione.** Modifica inject_lora per puntare solo al layer "0", solo al layer "2", solo al layer "4" e a tutti e tre. Addestra ogni variante per 20 epoch. Confronta la velocità di convergenza e la loss finale. Rispecchia la decisione reale di puntare a q_proj, a v_proj o a tutti i layer lineari.

3. **Analisi dell'errore di quantizzazione.** Prendi le matrici di pesi del modello addestrato prima e dopo quantize_to_nf4 / dequantize_from_nf4. Calcola l'errore quadratico medio, l'errore assoluto massimo e la correlazione tra i pesi originali e quelli ricostruiti. Prova block_size di 32, 64, 128 e 256.

4. **Serving multi-adapter.** Addestra due adapter LoRA su sottoinsiemi diversi dei dati (indici pari contro dispari). Salva entrambi gli adapter. Carica il modello base una sola volta, poi cambia adapter e verifica che ciascuno produca output diversi sullo stesso input. È così che i sistemi di produzione servono più modelli con fine-tuning a partire da una sola base.

5. **Inferenza fusa e non fusa.** Confronta l'output del modello LoRA prima e dopo merge_lora_weights sugli stessi 100 input. Verifica che gli output siano identici (entro la tolleranza in virgola mobile di 1e-5). Poi misura la velocità di inferenza in entrambi i casi: il modello fuso dovrebbe essere leggermente più veloce, perché è una sola moltiplicazione di matrici invece di due.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| LoRA | "Fine-tuning efficiente" | Low-Rank Adaptation: congela i pesi base, addestra due piccole matrici A e B il cui prodotto approssima l'aggiornamento completo dei pesi |
| QLoRA | "Fine-tuning su un laptop" | LoRA quantizzato: carica il modello base in NF4 a 4 bit, addestra sopra adapter LoRA in fp16, rendendo possibile il fine-tuning di un 7B in 6GB di VRAM |
| Rango (r) | "Quanto può imparare il modello" | La dimensione interna delle matrici A e B; controlla l'espressività rispetto al numero di parametri |
| Alpha | "Il learning rate di LoRA" | Fattore di scala applicato all'output di LoRA; $\alpha/r$ scala il contributo dell'adattamento all'output finale |
| NF4 | "Quantizzazione a 4 bit" | Normal Float 4: un tipo di dato a 4 bit con livelli di quantizzazione ai quantili della distribuzione normale, ottimale per i pesi delle reti neurali |
| Adapter | "La piccola parte addestrata" | Le matrici LoRA A e B salvate come file separato (10-100MB), caricabile sopra qualsiasi copia del modello base |
| Moduli di destinazione (target modules) | "Quali layer ricevono LoRA" | I layer lineari specifici (q_proj, v_proj, ecc.) in cui vengono iniettati gli adapter LoRA |
| Fusione (merging) | "Incorporalo" | Calcolare $W + (\alpha/r) \cdot BA$ e sostituire il peso originale, eliminando l'overhead dell'adapter in inferenza |
| Paged optimizer | "Non andare in OOM durante l'addestramento" | Spostare gli stati dell'optimizer (momento e varianza di Adam) sulla CPU quando la memoria della GPU si esaurisce |
| Catastrophic forgetting | "Il fine-tuning ha rotto tutto il resto" | Quando l'aggiornamento di tutti i pesi fa perdere al modello capacità apprese in precedenza |

## Letture consigliate

- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021) -- il paper originale che introduce il metodo di decomposizione a basso rango, testato su GPT-3 175B con rango anche solo 4
- Dettmers et al., "QLoRA: Efficient Finetuning of Quantized Language Models" (2023) -- introduce NF4, double quantization e paged optimizer, rendendo possibile il fine-tuning di un 65B su una singola GPU da 48GB
- Documentazione della libreria PEFT (huggingface.co/docs/peft) -- la libreria standard per LoRA, QLoRA e altri metodi di fine-tuning efficiente nei parametri nell'ecosistema Hugging Face
- Yadav et al., "TIES-Merging: Resolving Interference When Merging Models" (2023) -- tecniche per combinare più adapter LoRA senza degradare la qualità
- [Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (NeurIPS 2023)](https://arxiv.org/abs/2305.18290) -- derivazione di DPO; la fase di preference tuning che viene dopo l'SFT, senza bisogno di un reward model.
- [Documentazione di TRL](https://huggingface.co/docs/trl/) -- riferimento ufficiale per `SFTTrainer`, `DPOTrainer`, `KTOTrainer` e per la superficie di integrazione con PEFT/bitsandbytes/Unsloth.
- [Documentazione di Unsloth](https://docs.unsloth.ai/) -- kernel fusi che raddoppiano il throughput del fine-tuning e dimezzano la memoria; il livello prestazionale sotto TRL.
- [Documentazione di Axolotl](https://axolotl-ai-cloud.github.io/axolotl/) -- trainer SFT/DPO/QLoRA multi-GPU configurato con YAML; l'alternativa config-as-code agli script scritti a mano.
