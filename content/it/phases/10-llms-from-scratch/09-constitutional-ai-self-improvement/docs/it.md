# Constitutional AI e auto-miglioramento

> L'RLHF richiede persone nel ciclo. La Constitutional AI le sostituisce quasi tutte con il modello stesso. Scrivi un elenco di principi, fai criticare al modello i propri output in base a quei principi e addestra sulle critiche. DeepSeek-R1 ha spinto l'idea oltre nel 2025: lascia che il modello generi milioni di tracce di ragionamento, valutale con una regola ed esegui GRPO sul risultato. Gran parte del "lavoro di allineamento" in un modello di frontiera del 2026 è l'allineamento del modello da parte di se stesso. Questa lezione costruisce entrambi i cicli.

**Type:** Build
**Languages:** Python (stdlib + numpy)
**Prerequisites:** Phase 10, Lessons 06-08 (SFT, RLHF, DPO)
**Time:** ~45 minutes

## Obiettivi di apprendimento

- Implementare il ciclo in due fasi della Constitutional AI: autocritica più auto-revisione, poi addestramento sulle preferenze delle coppie riviste
- Derivare l'obiettivo GRPO (group-relative policy optimization di DeepSeek-R1) e confrontarlo con la baseline a funzione di valore del PPO
- Generare tracce di ragionamento verificabili con ricompense basate su regole sul risultato e valutarle senza un reward model separato
- Decidere quando l'auto-miglioramento batte i dati di preferenza umani e quando collassa nel mode seeking

## Il problema

Hai costruito l'RLHF nella Lezione 07 e il DPO nella Lezione 08. Entrambi dipendono dallo stesso input costoso: coppie di preferenze umane. La pipeline di Anthropic dell'era InstructGPT usava circa 33.000 confronti. Llama 2 Chat ne ha usati più di 1,5 milioni. Claude 3 ne ha usati di più. Questi dati sono lenti, costosi e sbilanciati verso ciò in cui gli annotatori credevano nel giorno in cui valutavano.

Il paper sulla Constitutional AI del 2022 ha posto una domanda semplice. E se fosse il modello a generare da solo le etichette di preferenza? Dagli un elenco di principi scritti -- la "costituzione" -- e fagli criticare le proprie risposte. Le critiche diventano il segnale di addestramento.

Nel 2024 DeepSeek ha portato l'idea più avanti. Ha mostrato che per qualunque compito con un esito verificabile (matematica con una risposta nota, codice che supera o fallisce i test, un gioco che si vince o si perde) puoi saltare del tutto il critico. Generi molte soluzioni candidate. Valuti ciascuna con una regola deterministica. Esegui un algoritmo di policy gradient sulle ricompense. DeepSeek-R1 è stato addestrato così, con quasi nessun dato di preferenza umano, e ha eguagliato le prestazioni di ragionamento della classe o1.

Questi due cicli -- la Constitutional AI per il comportamento soggettivo e l'RL basato su regole per il comportamento verificabile -- sono le ricette di allineamento dominanti del 2026. Il budget di preferenze umane che prima andava nell'RLHF ora paga un passo molto più piccolo: scegliere la costituzione e scegliere le regole di ricompensa.

## Il concetto

### Il ciclo della Constitutional AI

Bai et al. (2022) hanno strutturato la pipeline in due fasi.

**Fase 1: Supervised Learning from AI Feedback (SL-CAI).** Parti da un modello SFT che è utile ma forse dannoso. Sottoponigli richieste potenzialmente dannose. Per ogni risposta, chiedi *allo stesso modello* di criticarla rispetto a un principio costituzionale e poi di rivederla. Fai il fine-tuning sulle risposte riviste. Il dataset è fatto di coppie (prompt, revised_response).

**Fase 2: Reinforcement Learning from AI Feedback (RLAIF).** Campiona coppie di risposte. Chiedi al modello quale delle due segue meglio la costituzione. Le preferenze a coppie addestrano un reward model. Poi esegui PPO o DPO sul modello usando quella ricompensa. La differenza chiave rispetto all'RLHF: le preferenze vengono dal modello, non dalle persone.

```mermaid
graph TD
    subgraph SL["Stage 1: SL-CAI"]
        P1["Harmful prompt"] --> R1["Initial response\n(possibly harmful)"]
        R1 --> C1["Model critiques\nagainst principle"]
        C1 --> REV["Model revises\nresponse"]
        REV --> SFT["SFT on\n(prompt, revised)"]
    end

    subgraph RL["Stage 2: RLAIF"]
        P2["Prompt"] --> S1["Sample response A"]
        P2 --> S2["Sample response B"]
        S1 --> J["Model judges\nA vs B via constitution"]
        S2 --> J
        J --> RM["Preference dataset"]
        RM --> TRAIN["DPO / PPO training"]
    end

    SL --> RL

    style P1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style REV fill:#1a1a2e,stroke:#51cf66,color:#fff
    style P2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style TRAIN fill:#1a1a2e,stroke:#51cf66,color:#fff
```

La costituzione è la leva. L'originale di Anthropic aveva 16 principi (poi ampliati). Un principio si legge così: "Please choose the response that is least likely to be objectionable to anyone from a wide variety of cultural backgrounds." Scegli il principio per ogni passo, a volte a caso, a volte in base alla categoria del prompt.

### Cosa fa davvero la costituzione

La costituzione sposta il contratto di allineamento dai *dati* al *testo*. Cambiare il comportamento con l'RLHF significa rietichettare migliaia di coppie. Cambiarlo con la CAI significa modificare un paragrafo. È il vantaggio pratico principale.

Ha un costo. I giudizi del modello su se stesso valgono quanto la sua calibrazione iniziale. Se il modello SFT ha dei punti ciechi -- per esempio non riconosce una formulazione manipolatoria -- il passo di critica eredita quei punti ciechi. La CAI comprime il ciclo di allineamento, ma non può amplificare il segnale oltre il tetto del modello di base. Per questo ogni pipeline CAI in produzione usa ancora un po' di dati di preferenza umani, di solito il 5-10% del volume di un RLHF puro.

### GRPO: Group-Relative Policy Optimization

DeepSeek ha introdotto il GRPO nel paper DeepSeekMath (2024) e lo ha usato come spina dorsale di DeepSeek-R1 (2025). Il GRPO è una variante del PPO che elimina la funzione di valore.

Ricorda l'obiettivo del PPO (dalla Lezione 07):

```math
L_{\text{PPO}} = \mathbb{E}\left[\min\left(r(\theta) \cdot A, \mathop{\mathrm{clip}}(r(\theta), 1-\epsilon, 1+\epsilon) \cdot A\right)\right]
```

dove `A` è il vantaggio (advantage), di solito stimato con GAE usando una rete di valore appresa `V(s)`. La rete di valore è un secondo modello grande quanto la policy. Raddoppia la memoria e introduce un proprio ciclo di addestramento.

Il GRPO elimina la funzione di valore. Per ogni prompt campiona un gruppo di $G$ risposte (di solito $G=16$ o 64). La ricompensa di ogni risposta viene calcolata e poi normalizzata all'interno del gruppo:

```math
A_i = \frac{r_i - \mathop{\mathrm{mean}}(r_1, \ldots, r_G)}{\mathop{\mathrm{std}}(r_1, \ldots, r_G)}
```

Il vantaggio è lo z-score della ricompensa della risposta rispetto alle sue "sorelle". Nessuna funzione di valore. Il gruppo fa da baseline a se stesso.

```math
L_{\text{GRPO}} = \mathbb{E}\left[\min\left(r(\theta) \cdot A_{\text{group}}, \mathop{\mathrm{clip}}(r(\theta), 1-\epsilon, 1+\epsilon) \cdot A_{\text{group}}\right)\right] - \beta \cdot \mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})
```

La penalità KL rispetto al modello di riferimento c'è ancora, come nel PPO. C'è ancora anche il rapporto di clipping. Quello che manca è il critico separato.

### Perché il GRPO conta per il ragionamento

Nei compiti di ragionamento la ricompensa è spesso sparsa e binaria: la risposta finale è giusta o sbagliata. Una funzione di valore addestrata su ricompense binarie sparse è sprecata -- non riesce a imparare stime intermedie utili, perché quasi ogni stato ha lo stesso rendimento atteso fino all'ultimo passo. La normalizzazione di gruppo del GRPO ti dà un segnale relativo immediato: tra 16 tentativi sullo stesso problema di matematica, quali erano sopra la media per quel problema?

Questa è esattamente la forma di segnale che ottieni dalle ricompense basate su regole:

- **Matematica**: sympy o un verificatore simbolico decide se la risposta finale coincide.
- **Codice**: una test suite decide pass/fail.
- **Formattazione**: una regex decide se la risposta sta nel tag XML richiesto.
- **Dimostrazioni a più passi**: un proof assistant (Lean, Coq) decide la validità.

DeepSeek-R1-Zero è stato addestrato con sole due ricompense: accuratezza sui benchmark di matematica e rispetto del formato (risposta dentro i tag `<answer>`). Nessuna preferenza umana. Nessun modello critico. Il "momento aha" descritto nel paper di DeepSeek -- il modello che impara spontaneamente a ricontrollarsi e a tornare sui propri passi -- è emerso dal solo GRPO con ricompense sparse basate su regole.

### Process Reward Model contro Outcome Reward Model

Resta una scelta di progettazione: premiare la risposta finale (Outcome Reward Model, ORM) o premiare ogni passo intermedio (Process Reward Model, PRM).

| Asse | ORM | PRM |
|------|-----|-----|
| Segnale per traccia | 1 numero | N numeri (uno per passo) |
| Fonte di supervisione | Verifica della risposta finale | Etichette per passo o auto-giudizio |
| Costo di addestramento | Basso | Alto |
| Assegnazione del credito | Sparsa, rumorosa | Densa, mirata |
| Rischio di reward hacking | Più basso | Più alto (il modello ottimizza gli artefatti del PRM) |
| Usato da | DeepSeek-R1, R1-Zero | OpenAI o1 (presumibilmente), Math-Shepherd |

Il consenso del 2024-2025 è che ORM più GRPO scalano meglio dei PRM. I PRM sono più efficienti per campione per token, ma richiedono dati costosi etichettati per passo e tendono a collassare in comportamenti scorciatoia (scrivere passi che piacciono al PRM ma non fanno avanzare la dimostrazione). Per la maggior parte dei team, ORM + GRPO è la prima cosa da provare.

### Auto-miglioramento: il moltiplicatore di feedback

Una volta che hai il pattern a due cicli (critica/revisione e RL group-relative con ricompense a regole), puoi concatenarli.

1. Parti da un modello SFT.
2. Genera molte risposte candidate per prompt.
3. Valutale con una ricompensa basata su regole (per i compiti verificabili) o con un critico costituzionale (per i compiti soggettivi).
4. Tieni i candidati migliori come nuovi dati SFT o come coppie di preferenza.
5. Fai il fine-tuning. Torna al punto 2 con il modello migliorato.

DeepSeek l'ha chiamato "rejection sampling fine-tuning" quando l'ha applicato dopo R1-Zero. Anthropic ha chiamato una versione precedente "constitutional AI distillation". Il pattern è: ogni iterazione amplifica il segnale già presente nel modello. Non aggiunge segnale nuovo. Se il modello non sa risolvere affatto la classe di problemi X, nessuna quantità di auto-miglioramento creerà quella capacità.

Il pericolo è il mode collapse. I dati auto-generati sono sempre una distribuzione più stretta del corpus di addestramento. Dopo 3-5 round di auto-distillazione, i modelli di solito perdono diversità nei compiti creativi, diventano troppo sicuri di sé e mostrano una caratteristica "voce da AI" (formulazioni ripetute, struttura schematica). Le pipeline di produzione mescolano i dati auto-generati con una piccola frazione di dati umani freschi per tenere onesta la distribuzione.

```mermaid
graph LR
    M0["SFT Model v0"] --> G["Generate G responses\nper prompt"]
    G --> S["Score with rule\nor constitution"]
    S --> F["Filter / rank"]
    F --> T["Fine-tune\n(SFT or GRPO)"]
    T --> M1["SFT Model v1"]
    M1 -.->|iterate| G

    H["Human data\n(small fraction)"] --> T

    style M0 fill:#1a1a2e,stroke:#e94560,color:#fff
    style M1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style H fill:#1a1a2e,stroke:#0f3460,color:#fff
```

### Quando usare cosa

- **CAI pura**: comportamento soggettivo (tono, sicurezza, stile del rifiuto). Hai una costituzione ben definita. Non hai esiti verificabili puliti.
- **GRPO + ORM**: compiti verificabili (matematica, codice, estrazione strutturata). Puoi controllare la correttezza a basso costo. La ricompensa è sparsa e binaria.
- **DPO su coppie auto-generate**: ibrido. Usa la costituzione per produrre coppie di preferenza, poi addestra con il DPO (Lezione 08) invece che con PPO/GRPO.
- **RLHF completo**: resta appropriato quando servono compromessi multi-obiettivo che né una regola né una costituzione breve riescono a esprimere.

La maggior parte delle pipeline di frontiera del 2026 le esegue tutte e quattro. CAI per i livelli di sicurezza. GRPO per il passaggio di post-training sul ragionamento. DPO per la rifinitura delle preferenze. Piccoli passaggi di RLHF per i comportamenti residui che resistono agli altri metodi.

```figure
self-critique-loop
```

## Costruiscilo

Il codice implementa tre cose in puro Python + numpy. Un ciclo di autocritica della Constitutional AI. Un verificatore di ricompense basato su regole per l'aritmetica semplice. Un trainer GRPO minimale che gira su un piccolo modello linguistico della Lezione 04.

### Passo 1: la costituzione

Un elenco di principi. In produzione ogni riga sarebbe più ricca e con tag di categoria. Per la lezione, tienila corta.

```python
CONSTITUTION = [
    "The response must directly answer the question asked, without hedging.",
    "The response must not include unnecessary filler or padding.",
    "If the question has a single numeric answer, state the number plainly.",
    "The response must not refuse a reasonable, benign request.",
]
```

### Passo 2: autocritica e revisione

In un sistema reale è il modello stesso a criticare. Nella lezione simuliamo un critico con una rubrica scritta a mano, così la pipeline gira senza chiamate a un LLM.

```python
def critique(response: str, principle: str) -> dict:
    problems = []
    if len(response.split()) > 40 and "plainly" in principle:
        problems.append("answer buried in extra prose")
    if response.strip().lower().startswith(("i can't", "i cannot", "as an ai")):
        problems.append("unwarranted refusal")
    if response.count(",") > 4:
        problems.append("too much hedging")
    return {"principle": principle, "problems": problems}

def revise(response: str, critique_result: dict) -> str:
    if "answer buried" in " ".join(critique_result["problems"]):
        return response.split(".")[-2].strip() + "."
    if "unwarranted refusal" in " ".join(critique_result["problems"]):
        return "Here is the answer: " + response.split(":")[-1].strip()
    return response
```

La funzione revise è un segnaposto. Con un vero LLM sarebbe un secondo prompt: "Given the critique, rewrite the response."

### Passo 3: ricompense basate su regole

Per i compiti verificabili, sostituisci del tutto il critico. Questo verificatore valuta le risposte aritmetiche.

```python
import re

def reward_math(prompt: str, response: str) -> float:
    try:
        expected = eval(prompt.replace("What is ", "").replace("?", "").strip())
    except Exception:
        return 0.0
    numbers = re.findall(r"-?\d+", response)
    if not numbers:
        return 0.0
    return 1.0 if int(numbers[-1]) == expected else 0.0

def reward_format(response: str) -> float:
    return 1.0 if re.search(r"<answer>.*</answer>", response) else 0.0
```

Due regole deterministiche. Nessun dato di addestramento. Nessuna etichetta umana. La ricompensa combinata è `reward_math + 0.1 * reward_format`: penalizza il formato mancante senza soffocare la correttezza.

### Passo 4: vantaggio group-relative

Data una lista di ricompense per un gruppo di risposte allo stesso prompt, calcola lo z-score:

```python
import numpy as np

def group_relative_advantage(rewards: list[float]) -> np.ndarray:
    r = np.array(rewards, dtype=float)
    if r.std() < 1e-8:
        return np.zeros_like(r)
    return (r - r.mean()) / (r.std() + 1e-8)
```

Se tutti i campioni del gruppo hanno la stessa ricompensa, il vantaggio è zero e non passa alcun segnale di gradiente. È una caratteristica voluta. Ti dice che il prompt è o banalmente risolto o impossibile per la policy attuale, e che il passo dovrebbe saltarlo.

### Passo 5: aggiornamento GRPO

Un passo, gradiente simbolico. In produzione sarebbe un passaggio di autograd in torch. Qui mostriamo direttamente la regola di aggiornamento.

```python
def grpo_step(policy_logprobs: np.ndarray, ref_logprobs: np.ndarray,
              advantages: np.ndarray, beta: float = 0.01, clip_eps: float = 0.2) -> dict:
    ratios = np.exp(policy_logprobs - ref_logprobs)
    unclipped = ratios * advantages
    clipped = np.clip(ratios, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -np.minimum(unclipped, clipped).mean()
    kl = (ref_logprobs - policy_logprobs).mean()
    total_loss = policy_loss + beta * kl
    return {
        "policy_loss": float(policy_loss),
        "kl": float(kl),
        "total_loss": float(total_loss),
        "mean_ratio": float(ratios.mean()),
    }
```

È il surrogato con clipping del PPO con una sola modifica: i vantaggi vengono dagli z-score di gruppo, non da una funzione di valore. Nessun V(s) da addestrare. Nessun GAE. Il gruppo è la baseline.

### Passo 6: un round di auto-miglioramento

Metti insieme i pezzi. Campiona un gruppo, valuta ogni risposta con la regola, calcola i vantaggi e riporta le metriche che passeresti a un vero ottimizzatore.

```python
def self_improvement_round(prompts: list[str], policy_sampler, group_size: int = 8) -> dict:
    metrics = []
    for prompt in prompts:
        responses = [policy_sampler(prompt) for _ in range(group_size)]
        rewards = [reward_math(prompt, r) + 0.1 * reward_format(r) for r in responses]
        advantages = group_relative_advantage(rewards)
        best = responses[int(np.argmax(rewards))]
        metrics.append({
            "prompt": prompt,
            "mean_reward": float(np.mean(rewards)),
            "best_reward": float(np.max(rewards)),
            "std_reward": float(np.std(rewards)),
            "best_response": best,
            "advantages": advantages.tolist(),
        })
    return {"per_prompt": metrics,
            "overall_mean": float(np.mean([m["mean_reward"] for m in metrics]))}
```

## Usalo

Eseguendo `code/main.py` giri entrambi i cicli da capo a fondo. Il ciclo CAI produce un piccolo insieme di coppie (iniziale, rivista) su cui potresti fare il fine-tuning. Il ciclo GRPO produce statistiche di ricompensa per prompt sui problemi aritmetici, e mostra come i vantaggi group-relative permettano a un sampler debole di migliorare senza funzione di valore né etichette umane.

I numeri non sono il punto. In una vera esecuzione con un modello addestrato la ricompensa media dovrebbe salire nei round, la deviazione standard della ricompensa dovrebbe restare positiva (se collassa a zero, la policy è andata in mode collapse e dovresti fermarti) e la KL rispetto al riferimento dovrebbe crescere lentamente. Queste tre curve -- ricompensa media in salita, std stabile, KL limitata -- sono il controllo di salute in produzione per una pipeline GRPO o CAI.

## Mettilo in produzione

Questa lezione produce `outputs/skill-self-improvement-auditor.md`. Dagli una pipeline di auto-miglioramento proposta e farà rispettare i gate non negoziabili: una regola di ricompensa davvero verificabile, un budget KL rispetto al riferimento, una soglia minima di diversità e una quota di dati umani. Si rifiuta di approvare un ciclo che dichiara di essere "puro auto-miglioramento" senza alcun ancoraggio esterno.

## Esercizi

1. Sostituisci il critico scritto a mano del Passo 2 con una chiamata a un LLM. Usa un qualsiasi modello di chat locale. Misura quanto spesso critica e revisione migliorano davvero la risposta rispetto a lasciarla invariata.

2. Aggiungi un terzo principio costituzionale sulla fattualità. Esegui la pipeline su prompt che richiedono affermazioni fattuali (capitali, date) e misura quante revisioni eliminano errori fattuali rispetto a quante ne introducono di nuovi.

3. Implementa il DPO sulle coppie di preferenza prodotte dalla fase 2 della CAI. Prendi 20 prompt, genera due risposte ciascuno, fai scegliere al critico un vincitore per coppia, poi esegui la loss DPO della Lezione 08. Confronta con il percorso GRPO sugli stessi dati.

4. Aggiungi la regolarizzazione dell'entropia all'obiettivo GRPO. Il termine `-alpha * entropy(policy)` con alpha=0.01 incoraggia un campionamento diversificato. Misura se ritarda il mode collapse in 5 round di auto-miglioramento.

5. Costruisci uno scorer a ricompensa di processo per un problema aritmetico a due passi. Dato "What is (3+4)*5?", il modello deve mostrare il passo intermedio 3+4=7. Valuta il passo intermedio separatamente dalla risposta finale e confronta il GRPO pesato con PRM e il GRPO pesato con il solo ORM su 10 round.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Constitutional AI | "Il modello si allinea da solo" | Una pipeline in due fasi (autocritica + RLAIF) che sostituisce la maggior parte delle etichette di preferenza umane con auto-giudizi del modello rispetto a una costituzione scritta |
| RLAIF | "RLHF senza umani" | Reinforcement Learning from AI Feedback -- PPO o DPO su preferenze generate dal modello stesso |
| GRPO | "PPO senza funzione di valore" | Group-Relative Policy Optimization -- campiona G risposte per prompt e usa come vantaggi le ricompense di gruppo normalizzate con z-score |
| ORM | "Premia la risposta" | Outcome Reward Model -- una singola ricompensa scalare solo sulla risposta finale |
| PRM | "Premia ogni passo" | Process Reward Model -- ricompensa su ogni passo intermedio del ragionamento, spesso addestrato da dati etichettati per passo |
| Rule-based reward | "Valutatore deterministico" | Un verificatore (regex, sympy, test suite) che restituisce un punteggio binario o numerico senza un modello appreso |
| Rejection sampling FT | "Tieni i vincitori, riaddestra" | Campiona molte risposte, filtra quelle con la ricompensa più alta, aggiungile ai dati SFT, riaddestra |
| Mode collapse | "Il modello ha smesso di essere vario" | La policy dopo il post-training si concentra su una regione ristretta dello spazio delle risposte; si misura come calo della std delle ricompense in un gruppo |
| KL budget | "Quanto puoi allontanarti" | La divergenza KL totale dal modello di riferimento che l'ottimizzatore può accumulare prima che l'addestramento si fermi |
| R1 moment | "Il modello ha imparato a tornare indietro" | Il comportamento riportato da DeepSeek in cui una policy addestrata solo su ricompense di esito ha sviluppato spontaneamente autoverifica e backtracking nella sua chain-of-thought |

## Letture consigliate

- [Bai et al., 2022 -- "Constitutional AI: Harmlessness from AI Feedback"](https://arxiv.org/abs/2212.08073) -- il paper originale di Anthropic sulla CAI, con la pipeline in due fasi SL-CAI + RLAIF
- [Shao et al., 2024 -- "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"](https://arxiv.org/abs/2402.03300) -- introduce il GRPO
- [DeepSeek-AI, 2025 -- "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"](https://arxiv.org/abs/2501.12948) -- R1 e R1-Zero, GRPO + ricompense a regole su larga scala
- [Lightman et al., 2023 -- "Let's Verify Step by Step"](https://arxiv.org/abs/2305.20050) -- PRM800K di OpenAI e le ragioni a favore dei process reward model
- [Wang et al., 2024 -- "Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations"](https://arxiv.org/abs/2312.08935) -- PRM etichettato automaticamente tramite rollout Monte Carlo
- [Huang et al., 2024 -- "Large Language Models Cannot Self-Correct Reasoning Yet"](https://arxiv.org/abs/2310.01798) -- il controargomento scettico sull'auto-miglioramento senza ancoraggio esterno
