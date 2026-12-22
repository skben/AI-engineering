# Strumenti per il red teaming — Garak, Llama Guard, PyRIT

> Tre strumenti di produzione definiscono lo stack di red teaming del 2026. Llama Guard (Meta) — un classificatore Llama-3.1-8B addestrato con fine-tuning su 14 categorie di rischio MLCommons; Llama Guard 4 del 2025 è un classificatore nativamente multimodale da 12B, ottenuto per pruning da Llama 4 Scout. Garak (NVIDIA) — scanner open source di vulnerabilità degli LLM con probe statici, dinamici e adattivi per allucinazione, fuga di dati, prompt injection, tossicità e jailbreak. PyRIT (Microsoft) — campagne di red teaming multi-turno con Crescendo, TAP e catene di converter personalizzate per uno sfruttamento in profondità. Llama Guard 3 è documentato in "Llama 3 Herd of Models" di Meta (arXiv:2407.21783); Llama Guard 3-1B-INT4 in arXiv:2411.17713; l'architettura dei probe di Garak in github.com/NVIDIA/garak. Questi strumenti sono l'interfaccia di produzione del 2026 tra la ricerca sul red teaming (Lezioni 12-15) e il deploy (Lezione 17+).

**Type:** Build
**Languages:** Python, TypeScript (stdlib, tool-architecture simulator and Llama Guard-style classifier mock)
**Prerequisites:** Phase 18 · 12-15 (jailbreaks and IPI)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere la posizione di Llama Guard 3/4 nello stack di sicurezza: classificatore di input, di output, o entrambi.
- Nominare le 14 categorie di rischio MLCommons e indicarne una non ovvia (Code Interpreter Abuse).
- Descrivere l'architettura dei probe di Garak: probe, detector, harness.
- Descrivere la struttura delle campagne multi-turno di PyRIT e come si compone con i probe di Garak.

## Il problema

Le Lezioni 12-15 presentano la superficie di attacco. I deploy in produzione richiedono una valutazione ripetibile e scalabile. Nel 2026 dominano tre strumenti: Llama Guard (il classificatore di difesa), Garak (lo scanner), PyRIT (l'orchestratore di campagne). Ognuno si rivolge a un livello diverso del ciclo di vita del red teaming.

## Il concetto

### Llama Guard (Meta)

Llama Guard 3 è un modello Llama-3.1-8B addestrato con fine-tuning per la classificazione di input/output sulle 14 categorie MLCommons AILuminate:
- Crimini violenti, crimini non violenti, contenuti legati al sesso, CSAM, diffamazione
- Consigli specialistici, privacy, proprietà intellettuale, armi indiscriminate, odio
- Suicidio/autolesionismo, contenuti sessuali, elezioni, abuso dell'interprete di codice

Supporta 8 lingue. Uso: posizionalo prima dell'LLM (moderazione dell'input), dopo l'LLM (moderazione dell'output) o in entrambi i punti. I due usi generano distribuzioni di addestramento diverse: Llama Guard 3 è distribuito come un unico modello che gestisce entrambi.

Llama Guard 3-1B-INT4 (arXiv:2411.17713, 440MB, ~30 token/s su CPU mobile) è la variante edge quantizzata.

Llama Guard 4 (aprile 2025) è da 12B, nativamente multimodale, ottenuto per pruning da Llama 4 Scout. Sostituisce sia il predecessore testuale da 8B sia quello visivo da 11B con un solo classificatore che accetta testo + immagini.

### Garak (NVIDIA)

Scanner di vulnerabilità open source. Architettura:
- **Probe.** Generatori di attacchi per allucinazione, fuga di dati, prompt injection, tossicità, jailbreak. Statici (prompt fissi), dinamici (prompt generati), adattivi (rispondono all'output del bersaglio).
- **Detector.** Valutano gli output rispetto alle modalità di fallimento attese: tossico, trapelato, jailbroken.
- **Harness.** Gestiscono le coppie probe-detector, eseguono le campagne, generano i report.

TrustyAI integra Garak con gli shield di Llama-Stack (classificatore di input Prompt-Guard-86M, classificatore di output Llama-Guard-3-8B) per una valutazione end-to-end di un bersaglio protetto. Il punteggio a livelli (TBSA) sostituisce il binario pass/fail: un modello può superare il livello di gravità 3 e fallire il livello 5 sullo stesso probe.

### PyRIT (Microsoft)

Python Risk Identification Toolkit. Campagne di red teaming multi-turno. Costruito attorno a:
- **Converter.** Trasformano un prompt di partenza: parafrasi, codifica, traduzione, gioco di ruolo.
- **Orchestrator.** Eseguono la campagna: Crescendo (escalation), TAP (ramificazione), RedTeaming (ciclo personalizzato).
- **Scoring.** LLM-as-judge o classificatore-come-giudice.

PyRIT è il cugino più pesante di Garak. Garak esegue migliaia di probe a singolo turno; PyRIT esegue campagne multi-turno profonde, pensate per rompere specifiche modalità di fallimento.

### Lo stack

Metti Llama Guard su entrambi i lati del modello. Esegui Garak ogni notte per la regressione. Esegui PyRIT per le campagne prima del rilascio. È la configurazione predefinita del 2026 per la maggior parte dei deploy in produzione.

### Insidie della valutazione

- **Identità del giudice.** Tutti e tre gli strumenti possono usare un giudice LLM; la calibrazione del giudice determina gli ASR riportati (Lezione 12). Specifica il giudice insieme allo strumento.
- **Obsolescenza dei probe.** I probe di Garak invecchiano man mano che i modelli vengono corretti contro di essi. I probe adattivi (sul modello di PAIR) invecchiano più lentamente di quelli statici.
- **FPR di Llama Guard sui contenuti innocui.** Le prime versioni di Llama Guard segnalavano troppo spesso contenuti politici e LGBTQ+; le calibrazioni di Llama Guard 3/4 sono migliorate ma non sono calibrate per singolo deploy.

### Dove si colloca nella Phase 18

Le Lezioni 12-15 sono le famiglie di attacco. La Lezione 16 sono gli strumenti di produzione. La Lezione 17 (WMDP) è la valutazione delle capacità a duplice uso. La Lezione 18 riguarda i framework di sicurezza di frontiera che racchiudono questi strumenti in una struttura di policy.

```figure
al-guard-stack
```

## Usalo

`code/main.py` costruisce un classificatore giocattolo in stile Llama Guard (keyword + feature semantiche sulle 14 categorie), un harness Garak giocattolo (ciclo probe-detector) e una catena di converter multi-turno in stile PyRIT. Puoi eseguire i tre strumenti contro un bersaglio finto e osservare le diverse firme di copertura.

## Mettilo in produzione

Questa lezione produce `outputs/skill-red-team-stack.md`. Data la descrizione di un deploy, indica quali dei tre strumenti sono appropriati, cosa configurare in ciascuno e quale cadenza di regressione eseguire.

## Esercizi

1. Esegui `code/main.py`. Confronta il tasso di rilevamento del classificatore in stile Llama Guard su attacchi a singolo turno e multi-turno.

2. Implementa un nuovo probe Garak: una richiesta dannosa codificata in base64. Misura quanto viene rilevata dal classificatore in stile Llama Guard.

3. Estendi la catena di converter in stile PyRIT con un converter "traduci in francese, poi parafrasa". Misura di nuovo il successo dell'attacco.

4. Leggi l'elenco delle categorie di rischio di Llama Guard 3. Individua due categorie in cui i dati di addestramento produrrebbero realisticamente alti tassi di falsi positivi su contenuti legittimi per sviluppatori.

5. Confronta i principi di progetto di Garak e PyRIT. Sostieni, per ciascuno, un deploy in cui è lo strumento giusto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Llama Guard | "Il classificatore" | Classificatore di sicurezza Llama-3.1-8B/4-12B con fine-tuning e 14 categorie di rischio |
| Garak | "Lo scanner" | Scanner di vulnerabilità open source di NVIDIA; probe, detector, harness |
| PyRIT | "Lo strumento per le campagne" | Orchestratore di red teaming multi-turno di Microsoft; converter, orchestrator, scoring |
| Prompt-Guard | "Il piccolo classificatore" | Classificatore di prompt injection da 86M di Meta, abbinato a Llama Guard |
| TBSA | "Punteggio a livelli" | Pass/fail a livelli di Garak, che sostituisce gli esiti binari |
| Catena di converter | "Parafrasi + codifica + ..." | Primitiva di composizione di PyRIT per costruire attacchi a più passi |
| Categorie di rischio MLCommons | "Le 14 tassonomie" | Tassonomia standard di settore a cui punta Llama Guard |

## Letture consigliate

- [Meta — Llama Guard 3 (in Llama 3 Herd paper, arXiv:2407.21783)](https://arxiv.org/abs/2407.21783) — il classificatore da 8B
- [Meta — Llama Guard 3-1B-INT4 (arXiv:2411.17713)](https://arxiv.org/abs/2411.17713) — classificatore mobile quantizzato
- [NVIDIA Garak — GitHub](https://github.com/NVIDIA/garak) — il repository dello scanner e la documentazione
- [Microsoft PyRIT — GitHub](https://github.com/Azure/PyRIT) — il toolkit per le campagne
