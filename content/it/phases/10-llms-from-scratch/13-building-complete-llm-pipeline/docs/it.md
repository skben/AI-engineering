# Costruire una pipeline LLM completa

> Tutto ciò che trovi nelle lezioni da 01 a 12 è una fase di un'unica pipeline. Questa lezione è l'impalcatura che trasforma quelle fasi in un'unica esecuzione end-to-end: tokenizzare, fare il pre-training, scalare, SFT, allineare, valutare, quantizzare, servire. Non addestrerai un modello da 70B su un portatile. Produrrai lo strato di orchestrazione, il manifest, il gate di valutazione e il piano di rollback che un team di frontiera del 2026 usa per decidere che cosa va rilasciato. È il progetto finale.

**Type:** Build
**Languages:** Python (stdlib), Rust
**Prerequisites:** All Phase 10 lessons 01-12
**Time:** ~120 minutes

## Obiettivi di apprendimento

- Comporre le dodici lezioni precedenti (due lezioni sul tokenizer, dati, pre-training, scaling, SFT, RLHF, DPO, CAI, eval, quantizzazione, inferenza) in un'unica specifica di pipeline riproducibile
- Definire il contratto sugli artefatti tra le fasi: che cosa consuma ogni fase, che cosa produce e come la fase successiva verifica l'input
- Costruire un orchestratore che traccia gli esperimenti, calcola l'hash degli artefatti e subordina le decisioni di rilascio a soglie di valutazione
- Progettare il piano di rollback: quali artefatti costa poco rieseguire, quali costano molto e quanto costa un checkpoint corrotto

## Il problema

Le lezioni precedenti funzionano tutte. Tokenizer addestrato. Piccolo GPT sottoposto a pre-training. Dataset SFT assemblato. Reward model addestrato. DPO eseguito. Valutazioni misurate. Pesi quantizzati esportati. Server di inferenza avviato. Ognuna è un notebook. Ognuna ha le sue convenzioni, i suoi percorsi di output, il suo seed.

Un addestramento di frontiera non è un notebook. Llama 3 405B ha richiesto 30 milioni di ore di H100 in circa 54 giorni. DeepSeek-V3 ha usato circa 2.8 milioni di ore di H800. In quel periodo, un solo checkpoint corrotto, una sola contaminazione dei dati, una sola regressione nelle valutazioni possono costare a un team una settimana di tempo reale e un mese di budget GPU. I team sopravvivono grazie all'igiene della pipeline: ogni fase ha un input deterministico, un output deterministico, un manifest, un hash e un gate.

Questo è il progetto finale. Non eseguirai la pipeline end-to-end su un portatile. Scriverai l'orchestratore che coordina le fasi, il manifest che descrive l'esecuzione, il verificatore che subordina il rilascio ai gate e il piano di replay che permette a una terza persona di rieseguire il tuo lavoro partendo da un solo file. Il codice è poco; la disciplina è tanta.

Lo schema scala da 100M a 1T di parametri senza cambiare. Gli stessi quattro componenti -- manifest, orchestratore, gate di valutazione, artifact store -- fanno girare Llama 3 e anche il tuo GPT amatoriale. La differenza sta nella dimensione dei numeri dentro la configurazione di ogni fase, non nella forma della pipeline.

## Il concetto

### Le dodici fasi

Ogni lezione della Fase 10 è una fase della pipeline. Ecco il grafo completo delle dipendenze.

```mermaid
graph TD
    S1["01 Tokenizer vocab"] --> S2["02 Trained tokenizer"]
    S2 --> S3["03 Sharded dataset"]
    S3 --> S4["04 Base model checkpoint"]
    S4 --> S5["05 Scaled training recipe"]
    S5 --> S6["06 SFT checkpoint"]
    S6 --> S7["07 Reward model + PPO policy"]
    S6 --> S8["08 DPO policy"]
    S7 --> S9["09 CAI / GRPO refined policy"]
    S8 --> S9
    S9 --> S10["10 Eval report"]
    S9 --> S11["11 Quantized weights"]
    S11 --> S12["12 Inference server"]
    S10 --> GATE["Ship gate"]
    S12 --> GATE

    style S1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style S4 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style S9 fill:#1a1a2e,stroke:#0f3460,color:#fff
    style GATE fill:#1a1a2e,stroke:#51cf66,color:#fff
```

Le fasi 07 e 08 possono girare in parallelo. Tutto il resto è una dipendenza rigida. Una modifica alla fase 02 (tokenizer) invalida ogni artefatto a valle. Una modifica alla fase 10 (eval) invalida soltanto la decisione di rilascio.

### Il manifest

Un manifest è un singolo file che descrive un'esecuzione in modo abbastanza completo da poterla rieseguire. Niente di ciò che la pipeline produce dovrebbe dipendere da uno stato che non è nel manifest. I campi sono noiosi e obbligatori.

```
pipeline_version: 1.2.3
seed: 42
git_commit: a1b2c3d4
stages:
  01_tokenizer:
    recipe: bpe_32k
    input_hash: sha256:...
    output_hash: sha256:...
    wall_clock_sec: 3600
    cost_usd: 12
```

L'hash di output della fase N è l'hash di input della fase N+1. Se c'è una qualunque deviazione, la pipeline si ferma. È così che si scopre presto la corruzione dei dati. È anche così che un collega su un altro continente verifica che il suo replay di una fase deterministica abbia prodotto lo stesso artefatto del tuo.

In pratica i team usano un piccolo schema YAML più un checker del manifest che fa il diff rispetto all'ultima esecuzione riuscita. Qualunque differenza fuori dai campi attesi (costo, tempo reale) è un campanello d'allarme.

### Tipizzazione degli artefatti

L'output di ogni fase è un artefatto tipizzato. Non un blob in una directory, non un pickle, ma un tipo con nome e con uno schema noto.

| Fase | Tipo di artefatto | Campi chiave |
|-------|--------------|-----------|
| 01-02 | Tokenizer | vocab.json, merges.txt, config.json, hash |
| 03 | Dataset | shards[], numero di righe, numero di token, statistiche di dedup |
| 04-05 | Checkpoint | weights.safetensors, config.json, stato dell'optimizer, numero di step |
| 06 | Modello SFT | checkpoint + ricetta SFT + mix di dati |
| 07 | Reward model | checkpoint RM + hash dei dati di preferenza |
| 08-09 | Policy | checkpoint + hash di riferimento + beta + budget KL consumato |
| 10 | Report di eval | punteggi dei benchmark + differenze di regressione + hash dei dati di eval |
| 11 | Modello quantizzato | pesi quantizzati + dati di calibrazione + delta di accuratezza rispetto a FP16 |
| 12 | Specifica del server | endpoint + hash del modello + config + hook di osservabilità |

La tipizzazione previene il guasto più comune: usare l'output della fase 08 come input della fase 06, cioè far passare un modello addestrato con DPO attraverso il percorso SFT. Artefatti tipizzati e firme di fase tipizzate trasformano questi errori in errori di compilazione, non in errori scoperti al quinto giorno.

### Il gate di valutazione

Rilasciare non significa "l'addestramento è finito". Rilasciare significa "l'addestramento è finito e il gate di valutazione è stato superato". Il gate si definisce prima che l'esecuzione parta.

```
gates:
  mmlu:      >= baseline + 0.5   # no regression
  humaneval: >= baseline + 1.0
  truthfulqa: >= baseline         # no drop
  safety_refusal_rate: <= 0.05
  kl_from_reference: <= 25.0
  cost_total_usd: <= 50000
```

Ogni gate è una soglia numerica. Niente gate del tipo "sembra buono". Niente approvazioni soggettive. Se tutti i gate passano, l'artefatto è marcato come rilasciabile. Se anche uno solo fallisce, l'esecuzione resta in attesa di un override esplicito da parte di un revisore con nome e cognome, che a sua volta viene registrato nel manifest.

Due gate evitano la maggior parte dei disastri. Un gate di *regressione* (il nuovo modello deve essere almeno buono quanto il precedente sui benchmark principali) intercetta i bug di addestramento. Un gate sul *budget KL* (la policy allineata non deve essersi allontanata dal suo riferimento più di X) intercetta l'allineamento "cotto troppo". Ogni pipeline di produzione li ha entrambi.

### L'orchestratore

Un piccolo pezzo di codice che legge il manifest, lancia le fasi, traccia gli artefatti e si ferma a ogni violazione del contratto. Non è Airflow. Non è Kubeflow. Per l'igiene della pipeline ti serve qualcosa di noioso che hai scritto tu.

Il compito dell'orchestratore è circoscritto:

1. Risolvere il DAG a partire dal manifest.
2. Per ogni fase, controllare se l'output atteso esiste già con l'hash corretto (in tal caso, saltarla).
3. Eseguire la fase, catturare stdout/stderr, misurare tempo reale e costo.
4. Verificare l'hash di output rispetto all'hash di input atteso dalla fase a valle.
5. In caso di errore, scrivere un manifest parziale con l'esatta fase che ha fallito e uscire con codice diverso da zero.

Sono 200 righe di Python. Somiglierà al file `code/main.py` di questa lezione. Sotto il cofano, la pipeline vera usa `torchrun` o `ray` per eseguire le singole fasi sui cluster, ma l'orchestratore in sé gira su una sola macchina.

### Tracciamento degli esperimenti e archiviazione degli artefatti

Due sistemi esterni sostengono la pipeline.

**Experiment tracker (wandb, neptune, mlflow).** Registra curve di loss, metriche di valutazione e telemetria di sistema per ogni fase. Il tracker è il posto dove andare quando devi confrontare l'esecuzione A con l'esecuzione B a tre settimane di distanza. I team quasi sempre usano un tracker ospitato: scrivere il proprio fa perdere tempo che dovrebbe andare all'addestramento.

**Artifact store (S3, R2, GCS).** Un object store immutabile per checkpoint, dataset, tokenizer e report di valutazione. Gli artefatti sono indirizzati per hash, non per nome di file. Un nome come `latest.pt` è una trappola; `ckpt-7b-step-20000-sha256:abc123.safetensors` è un contratto.

L'orchestratore scrive su entrambi. Il tracker serve alle persone che guardano i grafici. L'artifact store serve alla fase successiva che cerca i propri input.

### Calcolo dei costi

Un addestramento di frontiera ha un numero in dollari attaccato. La disciplina sul budget si applica in due punti.

**Stima pre-esecuzione.** Dal manifest si calcolano i FLOP attesi (per il pre-training: 6 x parametri x token), le ore GPU attese (FLOP / throughput di picco / utilizzo) e il costo in dollari alla tariffa di noleggio corrente. Se la stima supera il gate di budget, la pipeline rifiuta di partire.

**Tracciamento durante l'esecuzione.** Tempo reale e costo di ogni fase vengono registrati nel manifest. Dopo ogni fase si controlla il budget residuo. Se una fase è andata oltre, il gate della fase successiva viene valutato con il nuovo budget residuo. Non scopri di aver finito i soldi quando ti telefona l'investitore.

Il costo dichiarato di Llama 3 è stato di 61M di dollari. DeepSeek-V3 ha dichiarato 5.6M di dollari per l'esecuzione principale di pre-training. Il rapporto dipende in gran parte dall'efficienza hardware più il mixture-of-experts -- ma il costo specifico è visibile perché entrambi i team l'hanno tracciato per fase, non per esecuzione.

### Riproducibilità e determinismo

Non sono la stessa cosa. *Riproducibile* significa che lo stesso manifest, con lo stesso codice e la stessa infrastruttura, produce un checkpoint con metriche a valle equivalenti. *Deterministico* significa un output identico bit per bit.

L'addestramento moderno degli LLM è riproducibile ma non deterministico. L'ordine delle riduzioni nell'addestramento distribuito, il non-determinismo dei kernel GPU (cuBLAS, flash-attn) e gli arrotondamenti della precisione mista si sommano e producono float che differiscono a livello 1e-5 tra un'esecuzione e l'altra. Per le metriche finali va bene, perché non si muovono. È fatale se cerchi di fare debug con diff a livello di bit. La cura è registrare per ogni fase l'hash di input, l'hash di output e le metriche principali. In un replay, gli hash coincidono solo per le fasi deterministiche, come l'elaborazione dei dati e la tokenizzazione. Una fase di addestramento scrive nuovi pesi, quindi il suo hash di output cambia. Per queste fasi l'esecuzione è "riprodotta" quando le metriche principali coincidono, anche se i pesi non sono identici bit per bit.

```mermaid
graph LR
    M["Manifest v1.2.3"] --> O["Orchestrator"]
    O --> S["Stages 01 → 12"]
    S --> AS["Artifact Store\n(content-addressed)"]
    S --> ET["Experiment Tracker\n(metrics, curves)"]
    AS --> GATE["Eval Gate"]
    ET --> GATE
    GATE -->|pass| SHIP["Ship"]
    GATE -->|fail| ROLL["Rollback plan"]

    style M fill:#1a1a2e,stroke:#0f3460,color:#fff
    style GATE fill:#1a1a2e,stroke:#e94560,color:#fff
    style SHIP fill:#1a1a2e,stroke:#51cf66,color:#fff
    style ROLL fill:#1a1a2e,stroke:#c0392b,color:#fff
```

### Piano di rollback

Prima che l'esecuzione parta, scrivi che cosa succede se ogni fase fallisce. Tre categorie.

- **Poco costose da rieseguire** (ore): tokenizer, eval, quantizzazione, server di inferenza. Basta rieseguirle.
- **Medie** (giorni): SFT, DPO, CAI. Tieni il modello base; riesegui solo le fasi di allineamento.
- **Costose** (settimane e milioni di dollari): pre-training. Qui il piano di rollback non è "rieseguire". È "usare l'ultimo checkpoint buono e rieseguire le fasi a valle, più economiche, con dati rivisti".

Poiché le dipendenze tra fasi sono tipizzate e hashate, l'orchestratore può calcolare automaticamente l'insieme da annullare: invalidare la fase fallita più tutti i suoi discendenti. Un errore alla fase 06 (SFT) invalida 06, 07, 08, 09, 10, 11, 12. Un errore alla fase 11 (quantizzazione) invalida solo 11 e 12. Metterlo nero su bianco in anticipo evita di improvvisare mentre il team è esausto alle 4 del mattino.

### Ricette di produzione osservate nel 2026

La maggior parte dei team di frontiera è convergente sullo stesso scheletro.

- Tokenizer: BPE da 128k con byte fallback. Addestrato su una fetta piccola e bilanciata di dati multilingue.
- Pre-training: 10-20T di token, perlopiù web più codice più dati sintetici. Optimizer Muon o AdamW. FSDP2 o DeepSpeed ZeRO-3. Gradient checkpointing. Pesi in BF16, master in FP32.
- SFT: 500k-2M coppie di istruzioni, miste umane e sintetiche, con dedup rigoroso rispetto al set di eval.
- Allineamento: DPO oppure CAI + GRPO. RLHF solo dove il segnale di preferenza è troppo multidimensionale per DPO.
- Eval: MMLU-Pro, MATH, HumanEval+, GPQA, SWE-Bench Verified, LiveBench, più un set privato tenuto da parte che il pubblico non vede mai.
- Quantizzazione: GPTQ o AWQ a 4 bit per il serving, 8 bit per le valutazioni di sicurezza dove contano i delta di accuratezza.
- Serving: vLLM, TensorRT-LLM o soluzioni interne. Continuous batching. Speculative decoding. Eviction della KV cache.

I numeri cambiano ogni sei mesi. Lo scheletro no.

```figure
beam-search
```

## Costruiscilo

Il codice della lezione è un orchestratore e un checker del manifest, non dodici script di addestramento. Ogni fase è simulata con un segnaposto che produce un artefatto di output con la forma e l'hash corretti. Eseguire l'orchestratore end-to-end dimostra che l'impianto della pipeline funziona prima di bruciare soldi di GPU sulle fasi vere.

Vedi `code/main.py` per l'implementazione completa. I pezzi principali:

- Dataclass `Manifest`: versione della pipeline, seed, git commit, fasi, gate.
- Dataclass `Stage`: nome, tipo, input (hash), output (hash), tempo reale, costo.
- `Orchestrator.run()`: risolve il DAG, lancia le fasi, verifica gli hash, aggiorna il manifest.
- `EvalGate.check()`: legge le soglie, le confronta con l'ultimo report di eval, restituisce pass/fail.
- `ArtifactStore` (stub in memoria): put/get per hash, simula S3.
- `CostTracker`: per fase e cumulativo, si ferma quando supera il tetto.

La pipeline in `main.py` esegue dodici fasi segnaposto, produce un manifest e mette alla prova un gate di eval che fallisce, per mostrare che aspetto ha un'esecuzione bloccata. Sostituisci ogni segnaposto con lo script di addestramento vero della lezione corrispondente e hai lo scheletro che usa una vera pipeline di frontiera.

## Usalo

Il flusso di lavoro canonico ha tre comandi.

```bash
python code/main.py plan    # validate manifest, compute cost estimate, print DAG
python code/main.py run     # execute stages, writing to manifest.out.yaml
python code/main.py gate    # read manifest.out.yaml, apply eval gates, ship-or-hold
```

Il port in Rust esegue lo stesso passo `plan`:

```bash
rustc --edition 2021 -O code/main.rs -o /tmp/lesson && /tmp/lesson plan
```

Esegui sempre `plan` per primo. La maggior parte dei bug della pipeline emerge in fase di plan -- soglie dei gate mancanti, hash obsoleti, sforamenti di budget. Eseguire `plan` è gratis. Eseguire `run` è costoso. Risparmia soldi scoprendo i bug dal lato economico.

L'output di `gate` è `SHIP` oppure `HOLD: <motivo>`. Un'esecuzione bloccata non è un fallimento; è un punto di decisione. Un revisore con nome e cognome o fa l'override (e l'override viene registrato), oppure approva il rollback.

## Mettilo in produzione

Questa lezione produce `outputs/skill-llm-pipeline-reviewer.md`. Dagli un manifest di pipeline proposto e controlla tutti i contratti: tipizzazione delle fasi, catena di hash, gate, piano di rollback, stima dei costi. Si rifiuta di approvare un manifest con un gate di eval mancante, un budget KL illimitato o un'esecuzione che mescola dati di eval e di addestramento.

## Esercizi

1. Estendi l'orchestratore per supportare l'esecuzione parallela delle fasi 07 e 08. Usa il modulo stdlib `concurrent.futures`. Verifica che il manifest finale registri gli output di entrambe le fasi e che l'hash di input della fase 09 sia una combinazione deterministica di entrambi.

2. Aggiungi un gate di "controllo della contaminazione". Dati l'hash del dataset di eval e gli shard del dataset di addestramento, calcola la sovrapposizione (corrispondenza esatta di stringa o di 13-gram). Il gate fallisce se la sovrapposizione supera lo 0.1%. Dagli un set di addestramento contaminato e verifica che il gate blocchi l'esecuzione.

3. Implementa uno stimatore dei costi dai principi primi. Per la fase 04 (pre-training), stima i FLOP come 6 x parametri x token, assumi il 40% di MFU (model FLOPs utilization) su H100 a 989 TFLOPs in BF16, a 2.50 $/ora-GPU. Riporta la stima per un modello da 7B addestrato su 2T di token. Confrontala con i numeri pubblicati di Llama 2.

4. Costruisci un rollback parziale. Simula un errore alla fase 09 (CAI), poi riesegui le fasi da 09 a 12 lasciando in cache le fasi 01-08. L'orchestratore deve rilevare gli artefatti in cache tramite hash e saltarli. Misura il tempo reale risparmiato rispetto a una riesecuzione completa.

5. Aggiungi osservabilità. Emetti span OpenTelemetry per ogni fase, con attributi per parametri, token visti, loss e costo. Invia gli span a un collector locale. Il punto non sono le dashboard; il punto è che lo stato di salute di ogni fase sia tracciabile da un solo trace ID.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Manifest | "Il file della ricetta" | YAML o JSON che descrive versione della pipeline, seed, configurazione per fase e soglie dei gate — sufficiente a rieseguire un'esecuzione |
| Content-addressed | "Per hash, non per nome" | Artefatti archiviati secondo lo SHA-256 del loro contenuto, così non puoi mai confondere la versione A con la versione B |
| Eval gate | "I criteri di rilascio" | Soglie numeriche su metriche di benchmark e punteggi di sicurezza che devono essere superate prima che un artefatto sia marcato come rilasciabile |
| Budget KL | "Quanto si è spostato l'allineamento" | Un tetto sulla $\mathrm{KL}(\text{policy} \Vert \text{reference})$ cumulativa lungo le fasi di allineamento, applicato come gate |
| MFU | "Quanta GPU hai usato" | Model FLOPs Utilization — FLOP raggiunti divisi per il picco teorico. Il 40% è tipico alla scala di 70B, il 55% a 7B |
| Piano di rollback | "Cosa facciamo quando si rompe" | Insieme di azioni scritte in anticipo per ogni fase in caso di errore: rieseguire, ripiegare, riaddestrare con input rivisti |
| Orchestratore | "Il direttore d'orchestra" | Il processo che legge il manifest, lancia le fasi, verifica gli hash e si ferma a ogni violazione del contratto |
| Artifact store | "S3 versionato per i pesi" | Object store immutabile e content-addressed — unica fonte di verità per checkpoint, dataset e report di eval |
| Riproducibile | "Stesse metriche nel replay" | Pesi diversi a livello di bit ma metriche a valle equivalenti — l'obiettivo realistico per l'addestramento distribuito degli LLM |
| Cost gate | "Non puoi superare X" | Stima dei costi pre-esecuzione più tracker durante l'esecuzione — la pipeline rifiuta di partire se la stima supera il budget |

## Letture consigliate

- [Dubey et al., 2024 -- "The Llama 3 Herd of Models"](https://arxiv.org/abs/2407.21783) -- la descrizione pubblica più dettagliata di una pipeline di frontiera, con dati, addestramento, allineamento ed eval
- [DeepSeek-AI, 2024 -- "DeepSeek-V3 Technical Report"](https://arxiv.org/abs/2412.19437) -- pipeline orientata all'efficienza, a circa 1/10 del costo di un addestramento della classe di Llama 3
- [Kaplan et al., 2020 -- "Scaling Laws for Neural Language Models"](https://arxiv.org/abs/2001.08361) -- la relazione originale di scaling tra compute, dati e parametri
- [Hoffmann et al., 2022 -- "Training Compute-Optimal Large Language Models (Chinchilla)"](https://arxiv.org/abs/2203.15556) -- la correzione a Kaplan che ha ricalibrato i budget di dati moderni
- [Documentazione di PyTorch FSDP2](https://pytorch.org/docs/stable/fsdp.html) -- il primitivo di addestramento distribuito che sostituisce FSDP1 in PyTorch 2.4+
- [Weights & Biases LLM Reports](https://wandb.ai/site/solutions/llms/) -- manifest reali e output di experiment tracker per esecuzioni di LLM open source, utili come modelli da copiare
