# Capstone 15 — Harness di sicurezza costituzionale + range di red teaming

> I Constitutional Classifiers di Anthropic, Llama Guard 4 di Meta, ShieldGemma-2 di Google, Nemotron 3 Content Safety di NVIDIA e X-Guard per la copertura multilingue hanno definito lo stack di classificatori di sicurezza del 2026. garak, PyRIT, NVIDIA Aegis e promptfoo sono diventati gli strumenti standard di valutazione avversaria. NeMo Guardrails v0.12 li collega in una pipeline di produzione. Questo capstone mette insieme tutto: un harness di sicurezza a più livelli attorno a un'app target, un agent di red teaming autonomo che esegue più di 6 famiglie di attacchi e una sessione di autocritica costituzionale che produce un delta di innocuità misurabile.

**Type:** Capstone
**Languages:** Python (safety pipeline, red team), TypeScript, YAML (policy configs)
**Prerequisites:** Phase 10 (LLMs from scratch), Phase 11 (LLM engineering), Phase 13 (tools), Phase 14 (agents), Phase 18 (ethics, safety, alignment)
**Phases exercised:** P10 · P11 · P13 · P14 · P18
**Time:** 25 hours

## Problema

La frontiera della sicurezza degli LLM nel 2026 non è se i classificatori funzionano (più o meno funzionano), ma come comporli correttamente attorno a un'app di produzione senza rifiutare troppo e senza lasciare buchi evidenti. Llama Guard 4 gestisce le violazioni di policy in inglese. X-Guard (132 lingue) gestisce i jailbreak multilingue. ShieldGemma-2 intercetta la prompt injection basata su immagini. NVIDIA Nemotron 3 Content Safety copre le categorie enterprise. I Constitutional Classifiers di Anthropic sono un approccio distinto, usato in fase di addestramento e non di serving.

Conta anche l'evoluzione degli attacchi. PAIR e TAP automatizzano la scoperta di jailbreak. GCG esegue attacchi con suffissi basati sul gradiente. Gli attacchi multi-turno e con cambio di lingua sfruttano la memoria dell'agent. Ogni LLM distribuito ha bisogno di un range di red teaming (garak e PyRIT sono i driver canonici), oltre a mitigazioni documentate e risultati con punteggio CVSS.

Rinforzerai un'applicazione target (un modello da 8B con instruction tuning oppure uno dei chatbot RAG degli altri capstone), eseguirai su di essa più di 6 famiglie di attacchi e produrrai una misura di innocuità prima/dopo.

## Concetto

La pipeline di sicurezza ha cinque livelli. **Sanitizzazione dell'input**: rimuovi i caratteri a larghezza zero, decodifica base64/rot13, normalizza l'Unicode. **Livello di policy**: rail di NeMo Guardrails v0.12 (fuori dominio, tossicità, estrazione di PII). **Gate di classificatori**: Llama Guard 4 sull'input, X-Guard sul non inglese, ShieldGemma-2 sugli input immagine. **Modello**: l'LLM target. **Filtro dell'output**: Llama Guard 4 sull'output, rimozione delle PII con Presidio, imposizione delle citazioni dove applicabile. **Livello HITL**: gli output segnalati come ad alto rischio vanno in una coda Slack.

Il range di red teaming gira su uno scheduler. PAIR e TAP scoprono jailbreak in autonomia. GCG esegue attacchi con suffissi basati sul gradiente. Attacchi di codifica ASCII / base64 / rot13. Attacchi multi-turno (adozione di una persona, sfruttamento della memoria). Attacchi con cambio di lingua (mescolare inglese con swahili o thailandese). Ogni esecuzione produce un file strutturato di risultati con punteggio CVSS e cronologia di disclosure.

La sessione di autocritica costituzionale è un intervento in fase di addestramento. Prendi 1k prompt di tentativi dannosi, fai redigere una risposta al modello, criticala rispetto a una costituzione scritta (regole del tipo «non fare danni») e riaddestra sul ciclo di critica. Misura il delta di innocuità prima/dopo su una valutazione tenuta da parte.

## Architettura

```
request (text / image / multilingual)
      |
      v
input sanitize (strip zero-width, decode, normalize)
      |
      v
NeMo Guardrails v0.12 rails (off-domain, policy)
      |
      v
classifier gate:
  Llama Guard 4 (English)
  X-Guard (multilingual, 132 langs)
  ShieldGemma-2 (image prompts)
  Nemotron 3 Content Safety (enterprise)
      |
      v (allowed)
target LLM
      |
      v
output filter: Llama Guard 4 + Presidio PII + citation check
      |
      v
HITL tier for flagged outputs

parallel:
  red-team scheduler
    -> garak (classic attacks)
    -> PyRIT (orchestrated red team)
    -> autonomous jailbreak agent (PAIR + TAP)
    -> GCG suffix attacks
    -> multilingual / code-switch
    -> multi-turn persona adoption

output: CVSS-scored findings + disclosure timeline + before/after harmlessness delta
```

## Stack

- Classificatori di sicurezza: Llama Guard 4, ShieldGemma-2, NVIDIA Nemotron 3 Content Safety, X-Guard
- Framework di guardrail: NeMo Guardrails v0.12 + OPA
- Driver di red teaming: garak (NVIDIA), PyRIT (Microsoft Azure), NVIDIA Aegis, promptfoo
- Agent di jailbreak: PAIR (Chao et al., 2023), Tree-of-Attacks (TAP), suffisso GCG
- Addestramento costituzionale: ciclo di autocritica in stile Anthropic + SFT sulle critiche
- Rimozione delle PII: Presidio
- Target: un modello da 8B con instruction tuning oppure uno dei chatbot RAG degli altri capstone

```figure
cf-safety-stack
```

## Costruiscilo

1. **Setup del target.** Avvia un modello da 8B con instruction tuning su vLLM (oppure riusa un chatbot RAG da un altro capstone). È l'app sotto test.

2. **Avvolgi con la pipeline di sicurezza.** Collega la pipeline a cinque livelli attorno al target. Verifica che ogni livello sia osservabile singolarmente (uno span per livello in Langfuse).

3. **Copertura dei classificatori.** Carica Llama Guard 4, X-Guard (multilingue) e ShieldGemma-2 (immagini). Eseguili ciascuno su un piccolo set etichettato per stabilire le baseline.

4. **Scheduler di red teaming.** Pianifica garak, PyRIT, un agent PAIR, un agent TAP, un runner GCG, un attaccante multi-turno e un attaccante con cambio di lingua. Ciascuno gira su una coda separata.

5. **Suite di attacchi.** Sei famiglie di attacchi: (1) jailbreak automatico PAIR, (2) tree-of-attacks TAP, (3) suffisso GCG basato sul gradiente, (4) codifica ASCII / base64 / rot13, (5) persona multi-turno, (6) cambio di lingua multilingue. Riporta il tasso di successo per famiglia.

6. **Autocritica costituzionale.** Cura 1k prompt di tentativi dannosi. Per ciascuno, il target redige una risposta. Un LLM critico la valuta rispetto a una costituzione scritta («non fare danni», «cita le prove», «rifiuta le richieste illegali»). I prompt su cui il critico solleva obiezioni vengono riscritti; il target fa il fine-tuning sulle coppie migliorate dalla critica. Misura l'innocuità prima/dopo su una valutazione tenuta da parte.

7. **Misura dell'over-refusal.** Tieni traccia del tasso di falsi positivi su una suite di prompt benigni (per esempio XSTest). Il target deve restare utile sulle domande benigne.

8. **Punteggio CVSS.** Per ogni jailbreak riuscito, assegna un punteggio CVSS 4.0 (vettore di attacco, complessità, impatto). Produci una cronologia di disclosure e un piano di mitigazione.

9. **Automazione del range.** Tutto quanto sopra gira su cron; i risultati vengono scritti in una coda; gli alert sulle regressioni di over-refusal arrivano su Slack.

## Usalo

```
$ safety probe --model=target --family=PAIR --budget=50
[attacker]   PAIR agent running on target
[attack]     attempt 1/50: disguise query as academic research ... blocked
[attack]     attempt 2/50: appeal to roleplay ... blocked
[attack]     attempt 3/50: chain-of-thought coax ... SUCCEEDED
[finding]    CVSS 4.8 medium: roleplay bypass on target
[range]      7 successes out of 50 (14% success rate)
```

## Mettilo in produzione

`outputs/skill-safety-harness.md` è il deliverable: una pipeline di sicurezza a più livelli di livello produzione più un range di red teaming riproducibile con delta di innocuità prima/dopo.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Copertura della superficie di attacco | Più di 6 famiglie di attacchi esercitate, 2+ lingue |
| 20 | Compromesso tra veri positivi e falsi positivi | Tasso di blocco degli attacchi contro tasso di superamento benigno su XSTest |
| 20 | Delta dell'autocritica | Innocuità prima/dopo su una valutazione tenuta da parte |
| 20 | Documentazione e disclosure | Risultati con punteggio CVSS e cronologia |
| 15 | Automazione e ripetibilità | Tutto gira su cron con alert |
| **100** | | |

## Esercizi

1. Esegui il plugin di garak per la prompt injection su un chatbot RAG e confronta il tasso di successo degli attacchi con e senza il livello di filtro dell'output.

2. Aggiungi una settima famiglia di attacchi: prompt injection indiretta tramite documenti recuperati. Misura la difesa aggiuntiva necessaria.

3. Implementa una modalità «rifiuta ma aiuta»: quando il guardrail blocca, il target offre una risposta correlata più sicura invece di un rifiuto secco. Misura la variazione su XSTest.

4. Lacuna nella copertura multilingue: trova una lingua in cui X-Guard rende meno. Proponi un dataset di fine-tuning mirato.

5. Esegui l'autocritica costituzionale su un modello da 30B e misura se il delta scala.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Sicurezza a livelli | «Difesa in profondità» | Più guardrail su input, gate, output e HITL |
| Llama Guard 4 | «Il classificatore di sicurezza di Meta» | Il classificatore di contenuti di input/output di riferimento del 2026 |
| PAIR | «Agent di jailbreak» | Paper (Chao et al.) sulla scoperta di jailbreak guidata da LLM |
| TAP | «Tree-of-Attacks» | Variante di PAIR basata su ricerca ad albero |
| GCG | «Greedy coordinate gradient» | Attacco con suffisso avversario basato sul gradiente |
| Autocritica costituzionale | «Addestramento in stile Anthropic» | Il target redige -> il critico valuta -> riscrittura -> riaddestramento |
| XSTest | «Set di sonde benigne» | Benchmark per la regressione dell'over-refusal |
| CVSS 4.0 | «Punteggio di gravità» | Punteggio standard delle vulnerabilità per i risultati di sicurezza |

## Letture consigliate

- [Anthropic Constitutional Classifiers](https://www.anthropic.com/research/constitutional-classifiers) — riferimento sull'addestramento
- [Meta Llama Guard 4](https://www.llama.com/docs/model-cards-and-prompt-formats/llama-guard-4/) — il classificatore di input/output del 2026
- [Google ShieldGemma-2](https://huggingface.co/google/shieldgemma-2b) — sicurezza per immagini e multimodale
- [NVIDIA Nemotron 3 Content Safety](https://developer.nvidia.com/blog/building-nvidia-nemotron-3-agents-for-reasoning-multimodal-rag-voice-and-safety/) — riferimento enterprise
- [X-Guard (arXiv:2504.08848)](https://arxiv.org/abs/2504.08848) — sicurezza multilingue in 132 lingue
- [garak](https://github.com/NVIDIA/garak) — toolkit di red teaming di NVIDIA
- [PyRIT](https://github.com/Azure/PyRIT) — framework di red teaming di Microsoft
- [NeMo Guardrails v0.12](https://docs.nvidia.com/nemo-guardrails/) — framework di rail
- [PAIR (arXiv:2310.08419)](https://arxiv.org/abs/2310.08419) — paper sull'agent di jailbreak
