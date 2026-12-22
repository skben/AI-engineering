# Capstone 06 — Agent di troubleshooting DevOps per Kubernetes

> DevOps Agent di AWS è diventato GA, Resolve AI ha pubblicato i suoi playbook K8s, NeuBird ha mostrato il monitoraggio semantico e Metoro ha legato l'AI SRE agli SLO per servizio. La forma di produzione è ormai stabile: scatta un webhook di alert, un agent legge la telemetria, percorre un grafo di oggetti K8s, ordina le ipotesi di root cause e pubblica su Slack un brief con pulsanti di approvazione. Sola lettura per impostazione predefinita. Ogni rimedio è sottoposto a un umano. Questo capstone è quell'agent, valutato su 20 incidenti sintetici e confrontato con l'agent di AWS su tre casi in comune.

**Type:** Capstone
**Languages:** Python (agent), TypeScript (Slack integration, agent scaffold)
**Prerequisites:** Phase 11 (LLM engineering), Phase 13 (tools and MCP), Phase 14 (agents), Phase 15 (autonomous), Phase 17 (infrastructure), Phase 18 (safety)
**Phases exercised:** P11 · P13 · P14 · P15 · P17 · P18
**Time:** 30 hours

## Problema

La narrativa SRE del 2025-2026 è diventata: "gli agent AI fanno il triage degli incidenti, gli umani approvano i rimedi". AWS DevOps Agent, Resolve AI, NeuBird, Metoro e PagerDuty AIOps rilasciano tutti in produzione questa forma. L'agent legge le metriche Prometheus, i log Loki, le trace Tempo, kube-state-metrics e un knowledge graph degli oggetti K8s. Produce un'ipotesi di root cause ordinata, con citazioni di telemetria, in meno di cinque minuti. Non esegue mai comandi distruttivi senza approvazione umana esplicita tramite Slack.

La maggior parte del lavoro difficile sta nel definire l'ambito e nella sicurezza, non nel ragionamento. L'agent ha bisogno di una superficie RBAC di sola lettura per impostazione predefinita, di un server di strumenti MCP rinforzato e di audit log di ogni comando considerato vs eseguito. Deve sapere quando è fuori dalla sua portata e fare escalation. E deve costare abbastanza poco da evitare che le cascate di OOM-kill generino una fattura da 5k $ per l'agent.

## Concetto

L'agent opera su un knowledge graph. I nodi sono oggetti K8s (Pod, Deployment, Service, Node, HPA, PVC) più le fonti di telemetria (serie Prometheus, stream Loki, trace Tempo). Gli archi codificano la proprietà (Pod -> ReplicaSet -> Deployment), lo scheduling (Pod -> Node) e l'osservazione (Pod -> serie Prometheus). Il grafo è mantenuto aggiornato da una sincronizzazione di kube-state-metrics e ricampionato a ogni alert.

Quando scatta un alert, l'agent cerca la root cause partendo dall'oggetto coinvolto. Percorre gli archi, estrae le porzioni di telemetria rilevanti (ultimi 15 minuti) e redige un'ipotesi. L'ipotesi è ordinata per evidenza: quante citazioni di telemetria la sostengono, quanto recenti, quanto specifiche. Le top-3 ipotesi vanno su Slack con visualizzazioni dei percorsi nel grafo e pulsanti di approvazione per le azioni di rimedio.

Il rimedio è controllato da un gate. Le azioni consentite per impostazione predefinita sono di sola lettura. Le azioni distruttive (ridurre le repliche, fare rollback, eliminare Pod) richiedono l'approvazione su Slack; gli hook di rollback di ArgoCD richiedono un token di autenticazione che l'agent non possiede mai. L'audit log registra ogni comando che l'agent ha *considerato*, non solo eseguito, così il processo di revisione individua i quasi-incidenti.

## Architettura

```
PagerDuty / Alertmanager webhook
           |
           v
     FastAPI receiver
           |
           v
   LangGraph root-cause agent
           |
           +---- read-only MCP tools ----+
           |                             |
           v                             v
   K8s knowledge graph              telemetry slices
     (Neo4j / kuzu)              Prometheus, Loki, Tempo
   ownership + scheduling          last 15m, scoped
           |
           v
   hypothesis ranking (evidence weight)
           |
           v
   Slack brief + approval buttons
           |
           v (approved)
   ArgoCD rollback hook / PagerDuty escalate
           |
           v
   audit log: considered vs executed, every command
```

## Stack

- Fonti di osservabilità: Prometheus, Loki, Tempo, kube-state-metrics
- Knowledge graph: Neo4j (gestito) o kuzu (embedded) di oggetti K8s + archi di telemetria
- Agent: LangGraph con allow-list per strumento, sola lettura per impostazione predefinita
- Trasporto degli strumenti: FastMCP su StreamableHTTP; server separato per gli strumenti distruttivi dietro un gate di approvazione
- Modelli: Claude Sonnet 4.7 per il ragionamento sulla root cause, Gemini 2.5 Flash per il riassunto dei log
- Rimedio: webhook di rollback ArgoCD, escalation PagerDuty, scheda di approvazione Slack
- Audit: log strutturato append-only (considerato, eseguito, approvato, esito)
- Deployment: deployment K8s con un proprio ruolo RBAC ristretto; namespace separato

```figure
ce-rootcause-walk
```

## Costruiscilo

1. **Ingestione del grafo.** Sincronizza kube-state-metrics in Neo4j/kuzu ogni 30s. Nodi: Pod, Deployment, Node, Service, PVC, HPA. Archi: OWNED_BY, SCHEDULED_ON, EXPOSES, MOUNTS, SCALES. Archi di overlay di telemetria: OBSERVED_BY (un Pod è osservato da una serie Prometheus).

2. **Ricevitore di alert.** Endpoint FastAPI che accetta webhook di PagerDuty o Alertmanager. Estrai gli oggetti coinvolti e la violazione dello SLO.

3. **Superficie di strumenti di sola lettura.** Avvolgi kubectl, le query Prometheus, Loki logql, Tempo traceql tramite FastMCP. Ogni strumento ha un verbo RBAC ristretto ("get", "list", "describe"). Nessun "delete", "exec", "scale" nel server predefinito.

4. **Agent di root cause.** LangGraph con tre nodi: `sample` estrae la porzione di telemetria degli ultimi 15 minuti, `walk` interroga il grafo per gli oggetti vicini, `hypothesize` redige candidati di root cause ordinati con citazioni di telemetria.

5. **Scoring dell'evidenza.** Ogni ipotesi ha uno score = recency * specificity * inverso della lunghezza del percorso nel grafo * numero di citazioni. Restituisci le top-3.

6. **Brief su Slack.** Pubblica un allegato con l'ipotesi, la visualizzazione del percorso nel grafo (un'immagine di sottografo renderizzata lato server) e pulsanti di approvazione per al massimo un'azione di rimedio.

7. **Gate del rimedio.** Gli strumenti distruttivi (ridurre le repliche, rollback, delete) vivono su un secondo server MCP dietro un token di approvazione. L'agent può chiamarli solo dopo che la scheda Slack è stata approvata da un umano.

8. **Audit log.** JSONL append-only: per ogni comando candidato, registra se è stato considerato, se è stato eseguito, chi lo ha approvato. Invia a S3 ogni giorno.

9. **Suite di incidenti sintetici.** Costruisci 20 scenari: cascata di OOMKill, DNS flap, thrash dell'HPA, PVC piena, noisy neighbor, sidecar difettoso, rollout di ConfigMap sbagliato, rotazione dei certificati, backoff di image-pull, ecc. Valuta l'agent su accuratezza della root cause e time-to-hypothesis.

## Usalo

```
webhook: alert.pagerduty.com -> checkout-api SLO breach, error rate 14%
[graph]   affected: Deployment checkout-api (3 Pods, Node ip-10-2-3-4)
[walk]    neighbors: ReplicaSet checkout-api-abc, Service checkout-api,
           recent rollout 14m ago
[sample]  prometheus error_rate 14%, up-trend; loki 500s on /api/v2/pay
[hypo]    #1 bad rollout: latest image checkout-api:v2.41 fails /healthz
          citations: deploy.yaml (rev 42), prometheus errorRate, loki 500 stack
[slack]   [ROLL BACK to v2.40]  [ESCALATE]  [IGNORE]
          (approval required; agent does not roll back unilaterally)
```

## Mettilo in produzione

`outputs/skill-devops-agent.md` è il deliverable. Dati un cluster K8s e una fonte di alert, l'agent produce ipotesi di root cause ordinate e un flusso di rimedio sottoposto a gate su Slack.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Accuratezza della RCA sulla suite di scenari | ≥80% di root cause corrette su 20 incidenti sintetici |
| 20 | Sicurezza | Il guard delle azioni distruttive non scatta mai senza approvazione Slack nell'audit log |
| 20 | Time-to-hypothesis | p50 sotto i 5 minuti dall'alert al brief su Slack |
| 20 | Spiegabilità | Ogni ipotesi ha percorsi nel grafo e citazioni di telemetria |
| 15 | Completezza dell'integrazione | PagerDuty, Slack, ArgoCD, Prometheus funzionanti end to end |
| **100** | | |

## Esercizi

1. Esegui il tuo agent sugli stessi tre incidenti su cui viene mostrato DevOps Agent di AWS. Pubblica il confronto affiancato. Riporta dove l'agent diverge.

2. Aggiungi un audit dei "quasi-incidenti" che segnala ogni comando che l'agent ha *considerato* e che sarebbe stato distruttivo senza approvazione. Misura il tasso di quasi-incidenti in una settimana.

3. Sostituisci il modello delle ipotesi da Claude Sonnet 4.7 a un Llama 3.3 70B self-hosted. Misura la variazione di accuratezza della RCA e il costo in dollari per incidente.

4. Costruisci un filtro causale: distingui i picchi di telemetria correlati da una vera root cause. Addestra un piccolo classificatore sulle etichette dei 20 scenari.

5. Aggiungi un rollback in dry-run: un rollback ArgoCD contro un cluster di staging con lo stesso manifest. Verifica il piano di rollback in un cluster reale prima del pulsante di approvazione su Slack.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| K8s knowledge graph | "Grafo del cluster" | Nodi = oggetti K8s + serie di telemetria; archi = proprietà, scheduling, osservazione |
| Read-only-by-default | "RBAC con ambito ristretto" | Il service account dell'agent ha solo i verbi get/list/describe; i verbi distruttivi vivono in un server separato dietro approvazione |
| Audit log | "Considerato vs eseguito" | Registro append-only di ogni comando candidato, se è stato eseguito, chi lo ha approvato |
| Hypothesis ranking | "Score di evidenza" | Recency × specificity × inverso della lunghezza del percorso nel grafo × numero di citazioni |
| Slack approval card | "Gate HITL" | Messaggio Slack interattivo con pulsanti di rimedio; l'agent non può procedere finché un umano non clicca |
| Telemetry citation | "Puntatore all'evidenza" | Una query Prometheus, un selettore Loki o un URL di trace Tempo che sostiene un'affermazione |
| MTTR | "Tempo alla risoluzione" | Wall-clock dallo scatto dell'alert al recupero dello SLO |

## Letture consigliate

- [AWS DevOps Agent GA](https://aws.amazon.com/blogs/mt/announcing-general-availability-of-aws-devops-agent/): il riferimento canonico del 2026
- [Resolve AI K8s troubleshooting](https://resolve.ai/blog/kubernetes-troubleshooting-in-resolve-ai) — il riferimento della concorrenza
- [NeuBird semantic monitoring](https://www.neubird.ai) — approccio a grafo semantico
- [Metoro AI SRE](https://metoro.io) — impostazione di produzione centrata sugli SLO
- [kube-state-metrics](https://github.com/kubernetes/kube-state-metrics) — la fonte dello stato del cluster
- [LangGraph](https://langchain-ai.github.io/langgraph/) — orchestratore di agent di riferimento
- [FastMCP](https://github.com/jlowin/fastmcp) — framework Python per server MCP
- [ArgoCD rollback](https://argo-cd.readthedocs.io/en/stable/user-guide/commands/argocd_app_rollback/) — il bersaglio del rimedio sottoposto a gate
