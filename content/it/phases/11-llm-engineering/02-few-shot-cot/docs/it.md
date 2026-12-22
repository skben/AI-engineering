# Few-Shot, Chain-of-Thought, Tree-of-Thought

> Dire a un modello cosa fare è prompting. Mostrargli come ragionare è engineering. La differenza tra il 78% e il 91% di accuratezza, con lo stesso modello, lo stesso task e gli stessi dati, non dipende da un modello migliore. Dipende da una strategia di ragionamento migliore.

**Type:** Build
**Languages:** Python
**Prerequisites:** Lesson 11.01 (Prompt Engineering)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Implementare il few-shot prompting scegliendo e formattando esempi dimostrativi che massimizzino l'accuratezza sul task
- Applicare il ragionamento chain-of-thought (CoT) per migliorare l'accuratezza su problemi a più passaggi, come i problemi di matematica scritti a parole
- Costruire un prompt tree-of-thought che esplora più percorsi di ragionamento e sceglie il migliore
- Misurare il miglioramento di accuratezza di zero-shot, few-shot e CoT su un benchmark standard

## Il problema

Stai costruendo un'app di tutoraggio di matematica. Il tuo prompt dice: "Solve this word problem." GPT-5 risponde correttamente il 94% delle volte su GSM8K, il benchmark standard di matematica per la scuola primaria. Pensi di aver già raggiunto il massimo. Non è così: il chain-of-thought aggiunge ancora 3-4 punti.

Aggiungi cinque parole -- "Let's think step by step" -- e l'accuratezza sale al 91%. Aggiungi qualche esempio svolto e arriva al 95%. Stesso modello. Stessa temperatura. Stesso costo API. L'unica differenza è che hai dato al modello un foglio di brutta.

Non è un trucco. È il modo in cui funziona il ragionamento. Gli esseri umani non risolvono i problemi a più passaggi con un solo salto mentale. Nemmeno i transformer. Quando costringi un modello a generare token intermedi, quei token diventano parte del contesto per il token successivo. Ogni passaggio del ragionamento alimenta il successivo. Il modello, letteralmente, calcola la strada verso la risposta.

Ma "think step by step" è l'inizio, non la fine. E se campionassi cinque percorsi di ragionamento e prendessi il voto di maggioranza? E se lasciassi che il modello esplori un albero di possibilità, valutando e potando i rami? E se alternassi il ragionamento all'uso di strumenti? Non sono ipotesi. Sono tecniche pubblicate, con miglioramenti misurati, e le costruirai tutte in questa lezione.

## Il concetto

### Zero-Shot contro Few-Shot: quando gli esempi battono le istruzioni

Il prompting zero-shot dà al modello un task e nient'altro. Il prompting few-shot gli dà prima degli esempi.

Wei et al. (2022) hanno misurato questo effetto su 8 benchmark. Per task semplici come la classificazione del sentiment, zero-shot e few-shot differivano di meno del 2%. Per task complessi come l'aritmetica a più passaggi e il ragionamento simbolico, il few-shot migliorava l'accuratezza del 10-25%.

L'intuizione: gli esempi sono istruzioni compresse. Invece di descrivere il formato dell'output, lo mostri. Invece di spiegare il processo di ragionamento, lo dimostri. Il modello riconosce i pattern negli esempi in modo più affidabile di quanto interpreti istruzioni astratte.

```mermaid
graph TD
    subgraph Comparison["Zero-Shot vs Few-Shot"]
        direction LR
        Z["Zero-Shot\n'Classify this review'\nModel guesses format\n78% on GSM8K"]
        F["Few-Shot\n'Here are 3 examples...\nNow classify this review'\nModel matches pattern\n85% on GSM8K"]
    end

    Z ~~~ F

    style Z fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

**Quando vince il few-shot:** task sensibili al formato, classificazione, estrazione strutturata, gergo di dominio, qualsiasi task in cui il modello deve seguire un pattern specifico.

**Quando vince lo zero-shot:** domande fattuali semplici, task creativi in cui gli esempi limitano la creatività, task in cui trovare buoni esempi è più difficile che scrivere buone istruzioni.

### Selezione degli esempi: simili battono casuali

Non tutti gli esempi sono uguali. Scegliere esempi simili all'input di destinazione supera la selezione casuale del 5-15% nei task di classificazione (Liu et al., 2022). Tre principi:

1. **Somiglianza semantica**: scegli gli esempi più vicini all'input nello spazio degli embedding
2. **Diversità delle etichette**: copri tutte le categorie di output nei tuoi esempi
3. **Corrispondenza della difficoltà**: adatta il livello di complessità a quello del problema di destinazione

Il numero ottimale di esempi per la maggior parte dei task è 3-5. Sotto i 3, il modello non ha abbastanza segnale per estrarre il pattern. Sopra i 5, i rendimenti sono decrescenti e sprechi token della finestra di contesto. Per la classificazione con molte etichette, usa un esempio per etichetta.

### Chain-of-Thought: dare ai modelli un foglio di brutta

Il prompting Chain-of-Thought (CoT) è stato introdotto da Wei et al. (2022) a Google Brain. L'idea è semplice: invece di chiedere al modello solo la risposta, gli chiedi di mostrare prima i passaggi del suo ragionamento.

```mermaid
graph LR
    subgraph Standard["Standard Prompting"]
        Q1["Q: Roger has 5 balls.\nHe buys 2 cans of 3.\nHow many balls?"] --> A1["A: 11"]
    end

    subgraph CoT["Chain-of-Thought Prompting"]
        Q2["Q: Roger has 5 balls.\nHe buys 2 cans of 3.\nHow many balls?"] --> R2["Roger starts with 5.\n2 cans of 3 = 6.\n5 + 6 = 11."] --> A2["A: 11"]
    end

    style Q1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style Q2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style R2 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style A2 fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Perché funziona, meccanicamente? Ogni token generato da un transformer diventa contesto per il token successivo. Senza CoT, il modello deve comprimere tutto il ragionamento nello stato nascosto di un singolo forward pass. Con il CoT, il modello esternalizza i calcoli intermedi sotto forma di token. Ogni token di ragionamento estende la profondità effettiva di calcolo.

**Benchmark GSM8K (matematica per la scuola primaria, 8.5K problemi):**

| Model | Zero-Shot | Zero-Shot CoT | Few-Shot CoT |
|-------|-----------|---------------|--------------|
| GPT-4o | 78% | 91% | 95% |
| GPT-5 | 94% | 97% | 98% |
| o4-mini (reasoning) | 97% | — | — |
| Claude Opus 4.7 | 93% | 97% | 98% |
| Gemini 3 Pro | 92% | 96% | 98% |
| Llama 4 70B | 80% | 89% | 94% |
| DeepSeek-V3.1 | 89% | 94% | 96% |

**Nota sui modelli di ragionamento.** Modelli come la serie o di OpenAI (o3, o4-mini) e DeepSeek-R1 eseguono internamente il chain-of-thought prima di emettere la risposta. Aggiungere "Let's think step by step" a un modello di ragionamento è ridondante e a volte controproducente: lo hanno già fatto.

Due varianti di CoT:

**Zero-shot CoT**: aggiungi "Let's think step by step" al prompt. Non servono esempi. Kojima et al. (2022) hanno mostrato che questa singola frase migliora l'accuratezza su task di aritmetica, buon senso e ragionamento simbolico.

**Few-shot CoT**: fornisci esempi che includono i passaggi del ragionamento. È più efficace dello zero-shot CoT perché il modello vede esattamente il formato di ragionamento che ti aspetti.

**Quando il CoT peggiora le cose**: richiamo di fatti semplici ("What is the capital of France?"), classificazione a passaggio singolo, task in cui la velocità conta più dell'accuratezza. Il CoT aggiunge 50-200 token di overhead di ragionamento per ogni query. Per task ad alto throughput e bassa complessità, è un costo sprecato.

### Self-Consistency: campiona molte volte, vota una volta

Wang et al. (2023) hanno introdotto la self-consistency. L'idea: un singolo percorso CoT può contenere errori di ragionamento. Ma se campioni N percorsi di ragionamento indipendenti (con temperatura > 0) e prendi il voto di maggioranza sulla risposta finale, gli errori si annullano.

```mermaid
graph TD
    P["Problem: 'A store has 48 apples.\nThey sell 1/3 on Monday\nand 1/4 of the rest on Tuesday.\nHow many are left?'"]

    P --> Path1["Path 1: 48 - 16 = 32\n32 - 8 = 24\nAnswer: 24"]
    P --> Path2["Path 2: 1/3 of 48 = 16\nRemaining: 32\n1/4 of 32 = 8\n32 - 8 = 24\nAnswer: 24"]
    P --> Path3["Path 3: 48/3 = 16 sold\n48 - 16 = 32\n32/4 = 8 sold\n32 - 8 = 24\nAnswer: 24"]
    P --> Path4["Path 4: Sell 1/3: 48 - 12 = 36\nSell 1/4: 36 - 9 = 27\nAnswer: 27"]
    P --> Path5["Path 5: Monday: 48 * 2/3 = 32\nTuesday: 32 * 3/4 = 24\nAnswer: 24"]

    Path1 --> V["Majority Vote\n24: 4 votes\n27: 1 vote\nFinal: 24"]
    Path2 --> V
    Path3 --> V
    Path4 --> V
    Path5 --> V

    style P fill:#1a1a2e,stroke:#ffa500,color:#fff
    style Path1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path4 fill:#1a1a2e,stroke:#e94560,color:#fff
    style Path5 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style V fill:#1a1a2e,stroke:#51cf66,color:#fff
```

La self-consistency ha portato l'accuratezza su GSM8K dal 56.5% (CoT singolo) al 74.4% con N=40, negli esperimenti originali su PaLM 540B. Su GPT-5 il miglioramento è piccolo (dal 97% al 98%) perché l'accuratezza di base è già satura. La tecnica dà il meglio sui modelli con un'accuratezza CoT di base tra il 60% e l'85% -- il punto ideale in cui gli errori sul singolo percorso sono frequenti ma non sistematici. Per i modelli di ragionamento (serie o, R1) la self-consistency è assorbita dal campionamento interno integrato.

Il compromesso: N campioni significano N volte il costo API e la latenza. In pratica, N=5 cattura la maggior parte del beneficio. N=3 è il minimo per un voto sensato. N > 10 ha rendimenti decrescenti per la maggior parte dei task.

### Tree-of-Thought: esplorazione ramificata

Yao et al. (2023) hanno introdotto il Tree-of-Thought (ToT). Dove il CoT segue un unico percorso lineare di ragionamento, il ToT esplora più rami e valuta quali sono più promettenti prima di proseguire.

```mermaid
graph TD
    Root["Problem"] --> B1["Thought 1a"]
    Root --> B2["Thought 1b"]
    Root --> B3["Thought 1c"]

    B1 --> E1["Eval: 0.8"]
    B2 --> E2["Eval: 0.3"]
    B3 --> E3["Eval: 0.9"]

    E1 -->|Continue| B1a["Thought 2a"]
    E1 -->|Continue| B1b["Thought 2b"]
    E3 -->|Continue| B3a["Thought 2a"]
    E3 -->|Continue| B3b["Thought 2b"]

    E2 -->|Prune| X["X"]

    B1a --> E4["Eval: 0.7"]
    B3a --> E5["Eval: 0.95"]

    E5 -->|Best path| Final["Solution"]

    style Root fill:#1a1a2e,stroke:#ffa500,color:#fff
    style E2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style X fill:#1a1a2e,stroke:#e94560,color:#fff
    style E5 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Final fill:#1a1a2e,stroke:#51cf66,color:#fff
    style B1 fill:#1a1a2e,stroke:#808080,color:#fff
    style B2 fill:#1a1a2e,stroke:#808080,color:#fff
    style B3 fill:#1a1a2e,stroke:#808080,color:#fff
    style B1a fill:#1a1a2e,stroke:#808080,color:#fff
    style B1b fill:#1a1a2e,stroke:#808080,color:#fff
    style B3a fill:#1a1a2e,stroke:#808080,color:#fff
    style B3b fill:#1a1a2e,stroke:#808080,color:#fff
    style E1 fill:#1a1a2e,stroke:#808080,color:#fff
    style E3 fill:#1a1a2e,stroke:#808080,color:#fff
    style E4 fill:#1a1a2e,stroke:#808080,color:#fff
```

Il ToT ha tre componenti:

1. **Generazione dei pensieri**: produce più candidati per il passo successivo
2. **Valutazione dello stato**: assegna un punteggio a ogni candidato (come valutatore si può usare lo stesso LLM)
3. **Algoritmo di ricerca**: BFS o DFS lungo l'albero, potando i rami con punteggio basso

Sul task Game of 24 (combinare 4 numeri con operazioni aritmetiche per ottenere 24), GPT-4 con prompting standard risolve il 7.3% dei problemi. Con il CoT, il 4.0% (qui il CoT in realtà peggiora le cose perché lo spazio di ricerca è ampio). Con il ToT, il 74%.

Il ToT è costoso. Ogni nodo dell'albero richiede una chiamata all'LLM. Un albero con fattore di ramificazione 3 e profondità 3 richiede fino a 39 chiamate all'LLM. Usalo solo per problemi in cui lo spazio di ricerca è grande ma valutabile -- pianificazione, risoluzione di puzzle, problem solving creativo con vincoli.

### ReAct: pensare + agire

Yao et al. (2022) hanno combinato tracce di ragionamento e azioni. Il modello alterna pensiero (generare ragionamento) e azione (chiamare strumenti, cercare, calcolare).

```mermaid
graph LR
    Q["Question:\nWhat is the\npopulation of the\ncountry where\nthe Eiffel Tower\nis located?"]
    T1["Thought: I need to\nfind which country\nhas the Eiffel Tower"]
    A1["Action: search\n'Eiffel Tower location'"]
    O1["Observation:\nParis, France"]
    T2["Thought: Now I need\nFrance's population"]
    A2["Action: search\n'France population 2024'"]
    O2["Observation:\n68.4 million"]
    T3["Thought: I have\nthe answer"]
    F["Answer:\n68.4 million"]

    Q --> T1 --> A1 --> O1 --> T2 --> A2 --> O2 --> T3 --> F

    style Q fill:#1a1a2e,stroke:#ffa500,color:#fff
    style T1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O1 fill:#1a1a2e,stroke:#808080,color:#fff
    style T2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style A2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O2 fill:#1a1a2e,stroke:#808080,color:#fff
    style T3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

ReAct supera il CoT puro nei task ad alta intensità di conoscenza perché può ancorare il ragionamento a dati reali. Su HotpotQA (question answering multi-hop), ReAct con GPT-4 ottiene il 35.1% di exact match contro il 29.4% del solo CoT. Il vero punto di forza è che gli errori di ragionamento vengono corretti dalle osservazioni -- il modello può aggiornare il proprio piano durante l'esecuzione.

ReAct è la base degli agent AI moderni. Ogni framework per agent (LangChain, CrewAI, AutoGen) implementa una variante del ciclo Thought-Action-Observation. Costruirai agent completi nella Fase 14. Questa lezione tratta il pattern di prompting.

### Prompting strutturato: tag XML, delimitatori, intestazioni

Quando i prompt si complicano, la struttura evita che il modello confonda le sezioni. Tre approcci:

**Tag XML** (funzionano al meglio con Claude, solidi ovunque):
```
<context>
You are reviewing a pull request.
The codebase uses TypeScript and React.
</context>

<task>
Review the following diff for bugs, security issues, and style violations.
</task>

<diff>
{diff_content}
</diff>

<output_format>
List each issue with: file, line, severity (critical/warning/info), description.
</output_format>
```

**Intestazioni Markdown** (universali):
```
## Role
Senior security engineer at a fintech company.

## Task
Analyze this API endpoint for vulnerabilities.

## Input
{api_code}

## Rules
- Focus on OWASP Top 10
- Rate each finding: critical, high, medium, low
- Include remediation steps
```

**Delimitatori** (minimali ma efficaci):
```
---INPUT---
{user_text}
---END INPUT---

---INSTRUCTIONS---
Summarize the above in 3 bullet points.
---END INSTRUCTIONS---
```

### Prompt chaining: scomposizione sequenziale

Alcuni task sono troppo complessi per un singolo prompt. Il prompt chaining li scompone in passaggi, in cui l'output di un prompt diventa l'input del successivo.

```mermaid
graph LR
    I["Raw Input"] --> P1["Prompt 1:\nExtract\nkey facts"]
    P1 --> O1["Facts"]
    O1 --> P2["Prompt 2:\nAnalyze\nfacts"]
    P2 --> O2["Analysis"]
    O2 --> P3["Prompt 3:\nGenerate\nrecommendation"]
    P3 --> F["Final Output"]

    style I fill:#1a1a2e,stroke:#808080,color:#fff
    style P1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O1 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style P2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O2 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style P3 fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Il chaining batte il prompt singolo per tre motivi:

1. **Ogni passaggio è più semplice**: il modello gestisce un task mirato invece di giostrare tutto insieme
2. **Gli output intermedi sono ispezionabili**: puoi validare e correggere tra un passaggio e l'altro
3. **Passaggi diversi possono usare modelli diversi**: un modello economico per l'estrazione, uno costoso per il ragionamento

### Confronto delle prestazioni

| Technique | Best For | GSM8K Accuracy (GPT-5) | API Calls | Token Overhead | Complexity |
|-----------|----------|------------------------|-----------|----------------|------------|
| Zero-Shot | Simple tasks | 94% | 1 | None | Trivial |
| Few-Shot | Format matching | 96% | 1 | 200-500 tokens | Low |
| Zero-Shot CoT | Quick reasoning boost | 97% | 1 | 50-200 tokens | Trivial |
| Few-Shot CoT | Maximum single-call accuracy | 98% | 1 | 300-600 tokens | Low |
| Self-Consistency (N=5) | High-stakes reasoning | 98.5% | 5 | 5x token cost | Medium |
| Reasoning model (o4-mini) | Drop-in CoT replacement | 97% | 1 | hidden (2-10x internal) | Trivial |
| Tree-of-Thought | Search/planning problems | N/A (74% on Game of 24) | 10-40+ | 10-40x token cost | High |
| ReAct | Knowledge-grounded reasoning | N/A (35.1% on HotpotQA) | 3-10+ | Variable | High |
| Prompt Chaining | Complex multi-step tasks | 96% (pipeline) | 2-5 | 2-5x token cost | Medium |

La tecnica giusta dipende da tre fattori: requisito di accuratezza, budget di latenza e tolleranza al costo. Per la maggior parte dei sistemi in produzione, il few-shot CoT con un fallback di self-consistency a 3 campioni copre il 90% dei casi d'uso.

```figure
few-shot-curve
```

## Costruiscilo

Costruiremo un risolutore di problemi di matematica che combina few-shot prompting, ragionamento chain-of-thought e voto di self-consistency in un'unica pipeline. Poi aggiungeremo il tree-of-thought per i problemi difficili.

L'implementazione completa è in `code/advanced_prompting.py`. Ecco i componenti principali.

### Passo 1: archivio di esempi few-shot

Il primo componente gestisce gli esempi few-shot e seleziona quelli più rilevanti per un dato problema.

```python
GSM8K_EXAMPLES = [
    {
        "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells every egg at the farmers' market for $2. How much does she make every day at the farmers' market?",
        "reasoning": "Janet's ducks lay 16 eggs per day. She eats 3 and bakes 4, using 3 + 4 = 7 eggs. So she has 16 - 7 = 9 eggs left. She sells each for $2, so she makes 9 * 2 = $18 per day.",
        "answer": "18"
    },
    ...
]
```

Ogni esempio ha tre parti: la domanda, la catena di ragionamento e la risposta finale. La catena di ragionamento è ciò che trasforma un normale esempio few-shot in un esempio few-shot CoT.

### Passo 2: costruttore del prompt Chain-of-Thought

Il costruttore del prompt assembla in un unico prompt un messaggio di sistema, gli esempi few-shot con le catene di ragionamento e la domanda di destinazione.

```python
def build_cot_prompt(question, examples, num_examples=3):
    system = (
        "You are a math problem solver. "
        "For each problem, show your step-by-step reasoning, "
        "then give the final numerical answer on the last line "
        "in the format: 'The answer is [number]'."
    )

    example_text = ""
    for ex in examples[:num_examples]:
        example_text += f"Q: {ex['question']}\n"
        example_text += f"A: {ex['reasoning']} The answer is {ex['answer']}.\n\n"

    user = f"{example_text}Q: {question}\nA:"
    return system, user
```

Vincolare il formato ("The answer is [number]") è fondamentale. Senza di esso, la self-consistency non può estrarre e confrontare le risposte tra i campioni.

### Passo 3: voto di self-consistency

Campiona N percorsi di ragionamento e prendi la risposta di maggioranza.

```python
def self_consistency_solve(question, examples, client, model, n_samples=5):
    system, user = build_cot_prompt(question, examples)

    answers = []
    reasonings = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            temperature=0.7
        )
        text = response.choices[0].message.content
        reasonings.append(text)
        answer = extract_answer(text)
        if answer is not None:
            answers.append(answer)

    vote_counts = Counter(answers)
    best_answer = vote_counts.most_common(1)[0][0] if vote_counts else None
    confidence = vote_counts[best_answer] / len(answers) if best_answer else 0

    return best_answer, confidence, reasonings, vote_counts
```

La temperatura 0.7 è importante. A temperatura 0.0, tutti gli N campioni sarebbero identici, vanificando lo scopo. Serve abbastanza casualità per ottenere percorsi di ragionamento diversi, ma non così tanta da far produrre al modello nonsense.

### Passo 4: risolutore Tree-of-Thought

Per i problemi in cui il ragionamento lineare fallisce, il ToT esplora più approcci e valuta quale direzione sia più promettente.

```python
def tree_of_thought_solve(question, client, model, breadth=3, depth=3):
    thoughts = generate_initial_thoughts(question, client, model, breadth)
    scored = [(t, evaluate_thought(t, question, client, model)) for t in thoughts]
    scored.sort(key=lambda x: x[1], reverse=True)

    for current_depth in range(1, depth):
        next_thoughts = []
        for thought, score in scored[:2]:
            extensions = extend_thought(thought, question, client, model, breadth)
            for ext in extensions:
                ext_score = evaluate_thought(ext, question, client, model)
                next_thoughts.append((ext, ext_score))
        scored = sorted(next_thoughts, key=lambda x: x[1], reverse=True)

    best_thought = scored[0][0] if scored else ""
    return extract_answer(best_thought), best_thought
```

Il valutatore è a sua volta una chiamata all'LLM. Chiedi al modello: "On a scale of 0.0 to 1.0, how promising is this reasoning path for solving the problem?" Questa è l'intuizione chiave del ToT -- il modello valuta le proprie soluzioni parziali.

### Passo 5: pipeline completa

La pipeline combina tutte le tecniche con una strategia di escalation.

```python
def solve_with_escalation(question, examples, client, model):
    single_answer, _ = few_shot_cot_solve(question, examples, client, model)

    sc_answer, confidence, _, _ = self_consistency_solve(
        question, examples, client, model, n_samples=5
    )

    if confidence >= 0.8 and single_answer == sc_answer:
        return sc_answer, "self_consistency", confidence

    tot_answer, _ = tree_of_thought_solve(question, client, model)
    return tot_answer, "tree_of_thought", None
```

La logica di escalation: prova prima l'opzione economica (CoT singolo). Un singolo percorso deterministico non produce una quota di voti, quindi il suo controllo di qualità è l'accordo: la risposta a temperatura 0 deve coincidere con la risposta di maggioranza dei percorsi campionati. Se non coincide, oppure se la confidence della self-consistency è sotto 0.8 (meno di 4 campioni su 5 concordano), si passa al ToT. Questo bilancia costo e accuratezza -- la maggior parte dei problemi viene risolta a basso costo, i problemi difficili ricevono più calcolo.

## Usalo

### Prompt few-shot basati su template

LangChain offre supporto integrato per template di prompt e parsing dell'output, che semplificano i pattern few-shot e CoT:

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

example_prompt = PromptTemplate(
    input_variables=["question", "reasoning", "answer"],
    template="Q: {question}\nA: {reasoning} The answer is {answer}."
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Q: {input}\nA: Let's think step by step.",
    input_variables=["input"]
)

llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
chain = few_shot_prompt | llm
result = chain.invoke({"input": "If a train travels 120 km in 2 hours..."})
```

LangChain ha anche classi `ExampleSelector` per la selezione per somiglianza semantica:

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_openai import OpenAIEmbeddings

selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    k=3
)
```

### Prompt compilati

DSPy tratta le strategie di prompting come moduli ottimizzabili. Invece di scrivere a mano i prompt CoT, definisci una signature e lasci che DSPy ottimizzi il prompt:

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-4o", temperature=0.7))

class MathSolver(dspy.Module):
    def __init__(self):
        self.solve = dspy.ChainOfThought("question -> answer")

    def forward(self, question):
        return self.solve(question=question)

solver = MathSolver()
result = solver(question="Janet's ducks lay 16 eggs per day...")
```

`ChainOfThought` di DSPy aggiunge automaticamente le tracce di ragionamento. `dspy.majority` implementa la self-consistency:

```python
result = dspy.majority(
    [solver(question=q) for _ in range(5)],
    field="answer"
)
```

### Confronto: da zero contro framework

| Feature | From-Scratch (this lesson) | LangChain | DSPy |
|---------|--------------------------|-----------|------|
| Control over prompt format | Full | Template-based | Automatic |
| Self-consistency | Manual voting | Manual | Built-in (`dspy.majority`) |
| Example selection | Custom logic | `ExampleSelector` | `dspy.BootstrapFewShot` |
| Tree-of-Thought | Custom tree search | Community chains | Not built-in |
| Prompt optimization | Manual iteration | Manual | Automatic compilation |
| Best for | Learning, custom pipelines | Standard workflows | Research, optimization |

## Mettilo in produzione

Questa lezione produce due artefatti.

**1. Reasoning Chain Prompt** (`outputs/prompt-reasoning-chain.md`): un template di prompt pronto per la produzione per il few-shot CoT con self-consistency. Inserisci i tuoi esempi e il tuo dominio di problemi.

**2. CoT Pattern Selection Skill** (`outputs/skill-cot-patterns.md`): un framework decisionale per scegliere la giusta tecnica di ragionamento in base al tipo di task, ai requisiti di accuratezza e ai vincoli di costo.

## Esercizi

1. **Misura il divario**: prendi 10 problemi GSM8K. Risolvi ciascuno con zero-shot, few-shot, zero-shot CoT e few-shot CoT. Registra l'accuratezza di ciascuna tecnica. Quale dà il maggiore miglioramento sul tuo modello?

2. **Esperimento sulla selezione degli esempi**: sugli stessi 10 problemi, confronta la selezione casuale degli esempi con esempi simili scelti a mano. Misura la differenza di accuratezza. A che punto la qualità degli esempi conta più della loro quantità?

3. **Curva del costo della self-consistency**: esegui la self-consistency con N=1, 3, 5, 7, 10 su 20 problemi GSM8K. Traccia l'accuratezza in funzione del costo (token totali). Dov'è il punto di flesso della curva per il tuo modello?

4. **Costruisci un ciclo ReAct**: estendi la pipeline con uno strumento calcolatrice. Quando il modello genera un'espressione matematica, eseguila con `eval()` di Python (in una sandbox) e restituisci il risultato al modello. Misura se il ragionamento ancorato agli strumenti supera il CoT puro.

5. **ToT per task creativi**: adatta il risolutore Tree-of-Thought a un task di scrittura creativa: "Write a 6-word story that is both funny and sad." Usa l'LLM come valutatore. L'esplorazione ramificata produce output creativi migliori della generazione in un solo passaggio?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Few-shot prompting | "Give it some examples" | Includere nel prompt dimostrazioni input-output per ancorare il formato e il comportamento dell'output del modello |
| Chain-of-Thought | "Make it think step by step" | Elicitare token di ragionamento intermedi che estendono il calcolo effettivo del modello prima di produrre una risposta finale |
| Self-Consistency | "Run it multiple times" | Campionare N percorsi di ragionamento diversi a temperatura > 0 e scegliere la risposta finale più frequente tramite voto di maggioranza |
| Tree-of-Thought | "Let it explore options" | Ricerca strutturata su rami di ragionamento in cui ogni soluzione parziale viene valutata e solo i percorsi promettenti vengono espansi |
| ReAct | "Thinking + tool use" | Alternare tracce di ragionamento e azioni esterne (ricerca, calcolo, chiamate API) in un ciclo Thought-Action-Observation |
| Prompt chaining | "Break it into steps" | Scomporre un task complesso in prompt sequenziali in cui ogni output alimenta l'input successivo |
| Zero-shot CoT | "Just add 'think step by step'" | Aggiungere a un prompt una frase che innesca il ragionamento, senza alcun esempio, facendo leva sulla capacità di ragionamento latente del modello |

## Letture consigliate

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) -- Wei et al. 2022. Il paper originale sul CoT di Google Brain. Leggi le sezioni 2-3 per i risultati principali.
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) -- Wang et al. 2023. Il paper sulla self-consistency. La Tabella 1 contiene tutti i numeri che ti servono.
- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) -- Yao et al. 2023. Il paper sul ToT. I risultati sul Game of 24 nella sezione 4 sono il punto forte.
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) -- Yao et al. 2022. La base degli agent AI moderni. La sezione 3 spiega il ciclo Thought-Action-Observation.
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) -- Kojima et al. 2022. Il paper di "Let's think step by step". Sorprendentemente efficace, vista la semplicità.
- [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) -- Khattab et al. 2023. Tratta il prompting come un problema di compilazione. Leggilo se vuoi andare oltre il prompt engineering manuale.
- [OpenAI — Reasoning models guide](https://platform.openai.com/docs/guides/reasoning) -- indicazioni del fornitore su quando il chain-of-thought diventa una modalità di "ragionamento" interna, tariffata per token, anziché un trucco a livello di prompt.
- [Lightman et al., "Let's Verify Step by Step" (2023)](https://arxiv.org/abs/2305.20050) -- process reward model (PRM) che valutano ogni passaggio di una catena; il segnale di supervisione del ragionamento che subentra alle ricompense basate solo sull'esito.
- [Snell et al., "Scaling LLM Test-Time Compute Optimally" (2024)](https://arxiv.org/abs/2408.03314) -- studio sistematico di lunghezza del CoT, campionamento per self-consistency e MCTS; dove va a finire "think step by step" quando l'accuratezza conta più della latenza.
