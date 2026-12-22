# Mitigare il cold start negli LLM serverless

> Un modello grande impiega minuti per passare da freddo a operativo: un modello 70B su un nodo nuovo richiede circa 3-8 minuti prima del primo token. In un vero mondo serverless non è un riscaldamento: è un'interruzione di servizio. Le mitigazioni agiscono su cinque livelli: immagini di nodo pre-popolate (Bottlerocket su AWS, architettura a doppio volume), streaming del modello (NVIDIA Run:ai Model Streamer, nativo in vLLM), snapshot della memoria GPU (checkpoint di Modal, riavvio fino a 10x più veloce), warm pool (`min_workers=1`), caricamento a livelli (la pipeline NVMe→DRAM→HBM di ServerlessLLM, riduzione della latenza di 10-200x), più un sesto pattern bonus, la live migration, che sposta i token di input (KB) invece della KV cache (GB). Modal pubblica cold start di 2-4s come limite inferiore; Baseten 5-10s di default, sotto il secondo con il pre-warming. In questa lezione impari a misurare, pianificare e impilare i cinque livelli.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy cold-start path simulator)
**Prerequisites:** Phase 17 · 02 (Inference Platform Economics), Phase 17 · 03 (GPU Autoscaling)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Elenca i cinque livelli di mitigazione del cold start e nomina uno strumento o pattern per ciascuno.
- Calcola il tempo totale di cold start come somma di (provisioning del nodo) + (download dei pesi) + (caricamento dei pesi in HBM) + (inizializzazione del motore) per un modello 70B.
- Spiega perché la live migration trasferisce i token di input (KB) e non la KV cache (GB) e qual è la penalità (ricalcolo).
- Nomina il compromesso del warm pool (pagare una GPU inattiva o accettare la coda del cold start) e la soglia di SLA oltre la quale `min_workers > 0` diventa obbligatorio.

## Il problema

Il tuo endpoint LLM serverless scala a zero durante la notte. Alle 8 del mattino il traffico esplode. La prima richiesta attende mentre:

1. Karpenter fa il provisioning di un nodo GPU: 45-60s.
2. Il container scarica un'immagine da 30 GB con i pesi: 120-300s.
3. Il motore carica i pesi in HBM: 45-120s a seconda della dimensione del modello e della velocità dello storage.
4. vLLM o TRT-LLM inizializza i CUDA graph, il pool della KV cache, il tokenizer: 10-30s.

Totale: 220-510s (circa 3-8 minuti) prima che torni un solo token. Il tuo SLA è 2s. Rilasci un warm pool (`min_workers=1`) e il problema sembra svanire, ma ora paghi una GPU inattiva 24 ore su 24, 7 giorni su 7. Se il tuo servizio ha 5 prodotti, ciascuno con una replica calda, sono 5 × 24 × 30 = 3,600 ore-GPU al mese, che un solo utente chiami o no.

Mitigare il cold start serve a mantenere l'economia del serverless approssimando la latenza di un sistema sempre acceso.

## Il concetto

### Livello 1: immagini di nodo pre-popolate (Bottlerocket)

Su AWS, l'architettura a doppio volume di Bottlerocket separa il sistema operativo dai dati. Fai lo snapshot del volume dati con la tua immagine container già scaricata; indica l'ID dello snapshot nel tuo `EC2NodeClass`. I nuovi nodi si avviano con i pesi già sull'NVMe locale: il passo 2 e parte del 3 spariscono. Funziona nativamente con Karpenter. Risparmio tipico: 2-4 minuti per cold start sui modelli grandi.

Equivalente su GCP: immagini VM personalizzate con i layer del container pre-integrati. Su Azure: snapshot di managed disk con lo stesso pattern.

### Livello 2: streaming del modello (Run:ai Model Streamer)

Invece di caricare l'intero file prima di rispondere alla prima richiesta, fai lo streaming dei pesi nella memoria GPU layer per layer e inizi a elaborare appena il primo blocco transformer è residente. Il NVIDIA Run:ai Model Streamer è nativo in vLLM 2026. Funziona con S3, GCS e NVMe locale. Dimezza all'incirca il tempo di caricamento dei pesi nei modelli grandi sovrapponendo l'I/O con la preparazione del calcolo.

### Livello 3: snapshot della memoria GPU (Modal)

Modal prende un checkpoint dello stato della GPU (pesi, CUDA graph, regione della KV cache) dopo il primo caricamento. I riavvii successivi deserializzano direttamente in HBM: 10x più veloce che reinizializzare. È la cosa più vicina a "avviare una GPU calda in 2 secondi". Compromesso: gli snapshot sono legati alla topologia della GPU, quindi se Karpenter ti sposta su uno SKU diverso devi rifare il checkpoint.

### Livello 4: warm pool (min_workers=1)

La mitigazione più semplice: tieni sempre pronta una replica. Il costo è la tariffa oraria di una GPU 24 ore su 24, 7 giorni su 7. L'aritmetica è brutale sui modelli piccoli (paghi $0.85-$1.50/ora per evitare un cold start di 30s) e benevola con quelli grandi (paghi $4/ora per evitare un cold start di 5 minuti). La soglia di SLA oltre cui i warm pool diventano obbligatori: tipicamente TTFT P99 < 60s su un modello 70B+.

### Livello 5: caricamento a livelli (ServerlessLLM)

ServerlessLLM tratta lo storage come una gerarchia: NVMe (veloce ma grande), DRAM (media ma a livelli), HBM (minuscola ma istantanea). I pesi sono pre-caricati in DRAM; il caricamento on demand in HBM avviene al bisogno. Il paper riporta una riduzione della latenza di 10-200x nei cold load rispetto al passaggio ingenuo da disco a HBM. L'adozione in produzione è agli inizi, ma esistono integrazioni con vLLM.

### Livello 6: live migration (pattern bonus)

Quando un nodo diventa indisponibile (eviction di una spot, drain di un nodo), il pattern tradizionale è fare il cold start di un'altra replica e svuotare la coda delle richieste. La live migration sposta i token di input (kilobyte) verso una destinazione che ha già il modello caricato e ricalcola lì la KV cache. Il ricalcolo costa meno che trasferire GB di KV cache sulla rete. Applicabile ai deployment disaggregati.

### L'aritmetica del warm pool

Per un servizio con SLA di TTFT P99 di 2s, la domanda non è "warm pool sì/no" ma "quante repliche calde e a quali percorsi assegnarle".

- Percorsi interattivi di alto valore (chat dal vivo, agent vocale): `min_workers=1-2`.
- Percorsi batch in background (classificazione notturna): si accetta lo scale-to-zero, un cold start di 5-10 minuti è tollerabile.
- Livello premium: `min_workers` per tenant con capacità dedicata.

### Misura prima di ottimizzare

Anatomia del cold start di un modello 70B su un nodo nuovo (a titolo illustrativo):

| Fase | Tempo | Mitigazione |
|-------|------|-----------|
| Provisioning del nodo | 50s | Bottlerocket + immagine pre-popolata, warm pool |
| Pull dell'immagine | 180s | Volume dati pre-popolato (eliminato) |
| Pesi in HBM | 75s | Model streamer (dimezza); snapshot GPU (elimina) |
| Inizializzazione del motore | 20s | Cache persistente dei CUDA graph |
| Primo forward | 3s | Latenza minima intrinseca |
| **Totale a freddo** | **328s** | |
| **Totale con mitigazioni** | **~15s** | Riduzione di 22x |

### Numeri da ricordare

- Cold start di Modal: 2-4s (con snapshot GPU).
- Cold start di default di Baseten: 5-10s; sotto il secondo con il pre-warming.
- Cold start grezzo di un 70B: 3-8 minuti.
- Run:ai Model Streamer: accelerazione di ~2x nel caricamento dei pesi.
- Caricamento a livelli di ServerlessLLM: riduzione della latenza di 10-200x (numeri del paper).

```figure
cold-start-pipeline
```

## Usalo

`code/main.py` modella un percorso di cold start con e senza ciascuna mitigazione. Riporta il tempo totale di cold start, il costo del warm pool e il tasso di richieste di pareggio oltre il quale il warm pool si ripaga da solo.

## Mettilo in produzione

Questa lezione produce `outputs/skill-cold-start-planner.md`. Dati SLA, dimensione del modello e andamento del traffico, sceglie quali mitigazioni impilare.

## Esercizi

1. Esegui `code/main.py`. Calcola il tasso di richieste di pareggio oltre il quale una replica calda costa meno che pagare la tassa del cold start tramite richieste scartate rispetto all'SLO.
2. Rilasci un modello 13B con SLA di TTFT P99 di 3s. Scegli lo stack minimo di mitigazioni (meno livelli possibili) che lo raggiunge.
3. Il pre-seeding di Bottlerocket elimina il pull dell'immagine, ma i pesi vengono comunque caricati dallo snapshot in HBM. Calcola il tempo reale per un modello 70B se l'NVMe supportato dallo snapshot legge a 7 GB/s.
4. Il tuo provider serverless offre gli snapshot GPU (Modal) e il tuo team rifiuta perché "gli snapshot espongono PII". Argomenta entrambe le posizioni: qual è il rischio realistico e qual è la mitigazione (snapshot effimeri, cifratura, isolamento dei namespace)?
5. Progetta una policy di warm pool a livelli: quante repliche calde per utenti paganti, utenti in prova e carichi batch? Mostra i calcoli.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Cold start | "La grande pausa" | Tempo dalla richiesta al primo token su una replica nuova |
| Warm pool | "Minimo sempre acceso" | `min_workers >= 1` per tenere pronta almeno una replica |
| Pre-seeded image | "AMI pre-confezionata" | Immagine di nodo con i pesi del container già residenti |
| Bottlerocket | "Il sistema operativo dei nodi AWS" | Sistema operativo AWS ottimizzato per container con supporto agli snapshot a doppio volume |
| Model streamer | "Caricamento in streaming" | Sovrappone l'I/O dei pesi con la preparazione del calcolo |
| GPU snapshot | "Checkpoint su HBM" | Serializza lo stato della GPU dopo il caricamento; deserializza al riavvio |
| Tiered loading | "NVMe + DRAM + HBM" | Gerarchia di livelli di storage; caricamento on demand |
| Live migration | "Sposta i token" | Trasferisce l'input (KB), ricalcola la KV sulla destinazione |
| `min_workers` | "Repliche calde" | Numero minimo di keep-alive serverless |
| Scale-to-zero | "Serverless totale" | Nessun costo da inattivo; si accetta l'intera tassa del cold start |

## Letture consigliate

- [Modal — Cold start performance](https://modal.com/docs/guide/cold-start) — benchmark pubblicati da Modal e architettura dei checkpoint.
- [AWS Bottlerocket](https://github.com/bottlerocket-os/bottlerocket) — pattern dello snapshot del volume dati pre-popolato.
- [NVIDIA Run:ai Model Streamer](https://github.com/run-ai/runai-model-streamer) — sovrappone il caricamento dei pesi con la preparazione del calcolo.
- [Baseten — Cold starts](https://docs.baseten.co/deployment/autoscaling/cold-starts) — playbook di pre-warming.
- [ServerlessLLM paper (USENIX OSDI'24)](https://www.usenix.org/conference/osdi24/presentation/fu) — design del caricamento a livelli.
- [NVIDIA — Disaggregated LLM Inference on Kubernetes](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/) — live migration per deployment disaggregati.
