# Autoscaling delle GPU su Kubernetes — Karpenter, KAI Scheduler, gang scheduling

> Tre livelli, non uno. Karpenter effettua il provisioning dinamico dei nodi (sotto il minuto, 40% più veloce del Cluster Autoscaler). KAI Scheduler gestisce il gang scheduling, la consapevolezza della topologia e le code gerarchiche — evita la trappola dell'allocazione parziale 7-su-8, in cui sette nodi aspettano e bruciano soldi per una GPU mancante. Gli autoscaler a livello applicativo (NVIDIA Dynamo Planner, llm-d Workload Variant Autoscaler) scalano su segnali specifici dell'inferenza — profondità della coda, utilizzo della KV cache — non sulla CPU o sul duty cycle DCGM. La classica trappola dell'HPA è che `DCGM_FI_DEV_GPU_UTIL` è una misura di duty cycle: il 100% può significare 10 richieste o 100. vLLM pre-alloca la memoria della KV cache, quindi la memoria non fa mai scattare lo scale-down. Questa lezione ti insegna a comporre i tre livelli e a evitare la policy di default di Karpenter `WhenEmptyOrUnderutilized`, che termina i job GPU in esecuzione nel mezzo dell'inferenza.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, toy queue-depth autoscaler simulator)
**Prerequisites:** Phase 17 · 02 (Inference Platform Economics), Phase 17 · 04 (Serving Engine Internals)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Disegna i tre livelli di autoscaling (provisioning dei nodi, gang scheduling, livello applicativo) e nomina lo strumento usato a ciascun livello.
- Spiega perché `DCGM_FI_DEV_GPU_UTIL` è il segnale HPA sbagliato per vLLM e nomina due sostituti (profondità della coda, utilizzo della KV cache).
- Descrivi il gang scheduling e la modalità di fallimento dell'allocazione parziale che KAI Scheduler previene (7 GPU su 8 inattive).
- Nomina la policy di consolidamento di Karpenter (`WhenEmptyOrUnderutilized`) che termina i job GPU in esecuzione e indica l'alternativa sicura del 2026.

## Il problema

Il tuo team rilascia un servizio di serving LLM su Kubernetes. Configuri l'HPA con `DCGM_FI_DEV_GPU_UTIL` come segnale. Il servizio resta al 100% di utilizzo durante l'orario di lavoro. L'HPA non scala mai in su — pensa già che tu sia pieno. Aggiungi una replica a mano; il TTFT scende. L'HPA continua a non scalare. Il segnale ti sta mentendo.

Separatamente, usi il Cluster Autoscaler per i nodi. Un prompt da 1M token arriva alle 2 di notte; il cluster impiega 3 minuti a fare il provisioning di un nodo e la richiesta va in timeout.

Ancora separatamente, fai il deploy di un modello 70B che richiede 8 GPU su 2 nodi. Il cluster ha 7 GPU libere, sparse su 3 nodi, e ne serve 1 in più. Il Cluster Autoscaler fa il provisioning di un nodo per la GPU mancante. Le 7 GPU riservate restano inattive per 4 minuti bruciando soldi mentre Kubernetes avvia l'ultima GPU.

Tre livelli, tre modalità di fallimento diverse. L'autoscaling GPU-aware nel 2026 non significa «attiva l'HPA». Significa comporre provisioning dei nodi, gang scheduling e autoscaling su segnali applicativi.

## Il concetto

### Livello 1 — provisioning dei nodi (Karpenter)

Karpenter osserva i pod in pending e fa il provisioning dei nodi in ~45-60 secondi (il Cluster Autoscaler impiega tipicamente 90-120 secondi per i nodi GPU). Sceglie i tipi di istanza dinamicamente in base al vincolo del `NodePool` — se il tuo pod ha bisogno di 8 H100 e il cluster non ha un nodo corrispondente, Karpenter ne crea uno direttamente invece di scalare un gruppo esistente.

**La trappola del consolidamento**: il `consolidationPolicy: WhenEmptyOrUnderutilized` di default di Karpenter è pericoloso per i pool GPU. Terminerà un nodo GPU in esecuzione per migrare i pod su un'istanza più economica e di dimensione adeguata. Per i carichi di inferenza significa sfrattare le richieste in corso e ricaricare un modello 70B sul nuovo nodo. La perdita è di minuti di capacità più richieste fallite.

Impostazione sicura per i pool GPU:

```yaml
disruption:
  consolidationPolicy: WhenEmpty
  consolidateAfter: 1h
```

Permette a Karpenter di consolidare i nodi davvero vuoti dopo un'ora, ma non sfratta mai un job in esecuzione.

### Livello 2 — gang scheduling (KAI Scheduler)

KAI Scheduler (progetto «Karp», poi rinominato) gestisce ciò che il kube-scheduler di default non fa:

**Gang scheduling** — schedulazione tutto-o-niente. Un pod di inferenza distribuita che richiede 8 GPU o parte con tutte e 8 insieme o non parte affatto. Senza questo, cadi nella trappola dell'allocazione parziale: 7 pod su 8 partono, aspettano all'infinito, bruciano soldi.

**Consapevolezza della topologia** — sa quali GPU condividono NVLink, quali stanno nello stesso rack, quali hanno InfiniBand tra loro. Posiziona i pod di conseguenza. Un carico tensor-parallel DeepSeek-V3 67B deve restare in un unico dominio NVLink; KAI Scheduler lo rispetta.

**Code gerarchiche** — più team competono per lo stesso pool di GPU con priorità e quota. Il carico di produzione del Team A viene prelazionato dal job di training del Team B solo se le regole di priorità lo consentono.

KAI è distribuito accanto a kube-scheduler come scheduler secondario; annoti i carichi di lavoro per usarlo. Ray e vLLM production-stack lo integrano entrambi.

### Livello 3 — segnali a livello applicativo

**La trappola dell'HPA**: `DCGM_FI_DEV_GPU_UTIL` è una metrica di duty cycle — misura se la GPU stava lavorando a ogni intervallo di campionamento. Un utilizzo del 100% può significare 10 richieste concorrenti o 100; la GPU era occupata in entrambi i casi. Scalare sul duty cycle significa scalare alla cieca.

Peggio ancora, vLLM e motori simili pre-allocano la memoria della KV cache (fino a `--gpu-memory-utilization`). L'uso di memoria resta intorno al 90% anche con una sola richiesta. Un HPA basato sulla memoria non scala mai in giù.

**Segnali sostitutivi del 2026**:

- Profondità della coda (numero di richieste in attesa di prefill).
- Utilizzo della KV cache (quale frazione dei blocchi è allocata a sequenze attive).
- TTFT P99 per replica (il tuo segnale di SLA).
- Goodput (richieste che rispettano tutti gli SLO al secondo).

NVIDIA Dynamo Planner e llm-d Workload Variant Autoscaler consumano questi segnali e scalano le repliche. Sostituiscono del tutto l'HPA per il serving di LLM.

### Cosa usare e quando

| Decisione di scaling | Strumento |
|----------------|------|
| Aggiungere/rimuovere nodi | Karpenter |
| Schedulare job multi-GPU | KAI Scheduler |
| Aggiungere/rimuovere repliche | Dynamo Planner / llm-d WVA (o HPA custom sulla profondità della coda) |
| Scegliere il tipo di GPU | Karpenter NodePool |
| Prelazione dei carichi a bassa priorità | Code di KAI Scheduler |

### Il prefill/decode disaggregato complica tutto

Se esegui prefill/decode disaggregato (Phase 17 · 17), hai due classi di pod con trigger di scaling diversi: i pod di prefill scalano sulla profondità della coda, i pod di decode sulla pressione della KV cache. llm-d li espone come `Services` separati con HPA per ruolo. Non provare a mettere un singolo HPA davanti a entrambi.

### Anche il cold start conta qui

La mitigazione del cold start (Phase 17 · 10) è il punto in cui il tempo di provisioning dei nodi diventa visibile all'utente. Il warm-up di 45-60 secondi di Karpenter più un caricamento del modello da 20GB più l'inizializzazione del motore significa che una richiesta da zero impiega 2-5 minuti. Mantieni un warm pool (`min_workers=1`) per i percorsi critici per gli SLO, oppure usa il checkpointing in stile Modal a livello applicativo.

### Numeri da ricordare

- Provisioning dei nodi con Karpenter: ~45-60s contro ~90-120s del Cluster Autoscaler (nodi GPU).
- KAI Scheduler previene lo spreco da allocazione parziale — la trappola 7-su-8.
- `DCGM_FI_DEV_GPU_UTIL` come segnale HPA: inadatto; usa la profondità della coda o l'utilizzo della KV.
- Karpenter `WhenEmptyOrUnderutilized`: termina i job GPU in esecuzione. Per l'inferenza usa `WhenEmpty + consolidateAfter: 1h`.

```figure
autoscaling
```

## Usalo

`code/main.py` simula un autoscaler a tre livelli su un carico GPU a raffiche. Confronta l'HPA ingenuo (duty cycle), l'HPA sulla profondità della coda e lo scaling con gang scheduling KAI. Riporta richieste non soddisfatte, minuti di GPU inattive e un punteggio composito.

## Mettilo in produzione

Questa lezione produce `outputs/skill-gpu-autoscaler-plan.md`. Date la topologia del cluster, la forma del carico e l'SLO, progetta un piano di autoscaling a tre livelli.

## Esercizi

1. Esegui `code/main.py`. Con un carico a raffiche, quante richieste scarta l'HPA ingenuo sul duty cycle che l'HPA sulla profondità della coda intercetta? Da dove viene la differenza?
2. Progetta un Karpenter NodePool per un cluster che serve Llama 3.3 70B FP8 su H100 SXM5. Specifica `capacity-type`, `disruption.consolidationPolicy`, `consolidateAfter` e un taint che tenga i carichi non-GPU lontani da questi nodi.
3. Il tuo team segnala che i deployment restano bloccati in Pending perché «GPU disponibili ma il pod non viene schedulato». Fai la diagnosi — è Karpenter, kube-scheduler o KAI Scheduler? Quali metriche lo confermano?
4. Scegli un segnale per scalare i pod di prefill disaggregato e un segnale diverso per i pod di decode. Giustifica entrambi.
5. Calcola il costo della trappola di consolidamento `WhenEmptyOrUnderutilized` su un servizio di produzione 24x7 che registra in media 60 eventi di richieste scartate al giorno con TTFT P99 > 10s.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| Karpenter | «il provisioner di nodi» | Autoscaler di nodi per Kubernetes; provisioning sotto il minuto |
| Cluster Autoscaler | «il vecchio scaler» | Predecessore degli autoscaler di nodi Kubernetes; più lento, basato su gruppi |
| KAI Scheduler | «lo scheduler per GPU» | Scheduler secondario per gang + topologia + code |
| Gang scheduling | «tutto o niente» | Schedula N pod in modo atomico o rimanda tutti |
| Topology awareness | «consapevole del rack» | Posiziona i pod in base a NVLink/IB/rack |
| `DCGM_FI_DEV_GPU_UTIL` | «utilizzo GPU» | Metrica di duty cycle; NON è un segnale di scaling per gli LLM |
| Queue depth | «richieste in attesa» | Segnale HPA corretto per lo scaling legato al prefill |
| KV cache utilization | «pressione sulla memoria» | Segnale HPA corretto per lo scaling legato al decode |
| Consolidation | «consolidamento di Karpenter» | Terminazione di nodi verso un tipo di istanza più economico |
| `WhenEmpty + 1h` | «consolidamento sicuro» | Policy che non sfratta i job GPU in esecuzione |

## Letture consigliate

- [KAI Scheduler GitHub](https://github.com/kai-scheduler/KAI-Scheduler) — documenti di design ed esempi di configurazione.
- [Karpenter Disruption Controls](https://karpenter.sh/docs/concepts/disruption/) — semantica della policy di consolidamento e default sicuri per le GPU.
- [NVIDIA — Disaggregated LLM Inference on Kubernetes](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/) — segnali di scaling di Dynamo Planner.
- [Ray docs — KAI Scheduler for RayClusters](https://docs.ray.io/en/latest/cluster/kubernetes/k8s-ecosystem/kai-scheduler.html) — pattern di integrazione con Ray.
- [AWS EKS Compute and Autoscaling Best Practices](https://docs.aws.amazon.com/eks/latest/best-practices/aiml-compute.html) — indicazioni specifiche per Kubernetes gestito.
- [llm-d GitHub](https://github.com/llm-d/llm-d) — design del Workload Variant Autoscaler.
