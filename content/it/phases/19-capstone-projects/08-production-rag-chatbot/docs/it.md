# Capstone 08 — Chatbot RAG di produzione per un settore regolamentato

> Harvey, Glean, Mendable e LlamaCloud eseguono tutti la stessa forma di produzione nel 2026. Ingestione con docling o Unstructured e ColPali per i contenuti visivi. Ricerca ibrida. Re-ranking con bge-reranker-v2-gemma. Sintesi con Claude Sonnet 4.7 usando il prompt caching con un hit rate del 60-80%. Protezione con Llama Guard 4 e NeMo Guardrails. Monitoraggio con Langfuse e Phoenix. Valutazione con RAGAS su un golden set di 200 domande. Ne costruisci uno in un dominio regolamentato (legale, clinico, assicurativo), e il capstone consiste nel superare il golden set, il red team e la dashboard di drift.

**Type:** Capstone
**Languages:** Python (pipeline + API), TypeScript (chat UI, pipeline scaffold)
**Prerequisites:** Phase 5 (NLP), Phase 7 (transformers), Phase 11 (LLM engineering), Phase 12 (multimodal), Phase 17 (infrastructure), Phase 18 (safety)
**Phases exercised:** P5 · P7 · P11 · P12 · P17 · P18
**Time:** 30 hours

## Problema

Il RAG in dominio regolamentato (contratti legali, protocolli di trial clinici, polizze assicurative) è la forma di produzione più diffusa del 2026, perché il ritorno è evidente e la posta in gioco è concreta. Harvey (Allen & Overy) l'ha costruito per il legale. Mendable offre la variante per la documentazione per sviluppatori. Glean copre l'enterprise search. Lo schema è: ingestione ad alta fedeltà, retrieval ibrido con rerank, sintesi con citazioni obbligatorie e prompt caching, protezione con più livelli di sicurezza e monitoraggio continuo del drift.

Le parti difficili non sono il modello. Sono la conformità sensibile alla giurisdizione (HIPAA, GDPR, SOC2), l'auditabilità a livello di citazione, il controllo dei costi (il prompt caching dà uno sconto del 60-90% quando l'hit rate è alto), il rilevamento delle allucinazioni tramite la faithfulness di RAGAS e il rilevamento del drift quando i documenti sorgente vengono aggiornati senza che l'indice si allinei. Questo capstone ti chiede di consegnare tutto questo su un golden set di 200 domande, con accanto una suite di red team.

## Concetto

La pipeline ha due lati. **Ingestione**: docling o Unstructured analizza i documenti strutturati; ColPali gestisce quelli visivamente ricchi; i chunk ricevono riassunti, tag ed etichette di accesso basate sul ruolo. I vettori vanno in pgvector + pgvectorscale (sotto i 50M di vettori) o Qdrant Cloud; il BM25 sparso gira in parallelo. **Conversazione**: LangGraph gestisce la memoria e i turni multipli; ogni query esegue un retrieval ibrido, fa rerank con bge-reranker-v2-gemma-2b, sintetizza con Claude Sonnet 4.7 (con prompt caching), fa passare l'output per Llama Guard 4 e NeMo Guardrails ed emette una risposta ancorata alle citazioni.

Lo stack di eval ha quattro livelli. **Golden set** (200 Q/A etichettate con citazioni) per la correttezza. **Red team** (jailbreak, tentativi di estrazione di PII, domande fuori dominio) per la sicurezza. **RAGAS** per faithfulness / answer relevance / context precision in automatico a ogni turno. **Dashboard di drift** (Arize Phoenix) che monitora ogni settimana la qualità del retrieval e lo score di allucinazione.

Il prompt caching è la leva dei costi. Claude 4.5+ e GPT-5+ supportano la cache di system prompt + contesto recuperato. Con un hit rate del 60-80%, il costo per query scende di 3-5x. La pipeline va progettata con prefissi stabili (prima system prompt + contesto riordinato) per ottenere hit rate alti.

## Architettura

```
documents (contracts, protocols, policies)
      |
      v
docling / Unstructured parse + ColPali for visuals
      |
      v
chunks + summaries + role-labels + jurisdiction tags
      |
      v
pgvector + pgvectorscale  +  BM25 (Tantivy)
      |
query + role + jurisdiction
      |
      v
LangGraph conversational agent
   +--- retrieve (hybrid)
   +--- filter by role + jurisdiction
   +--- rerank (bge-reranker-v2-gemma-2b or Voyage rerank-2)
   +--- synthesize (Claude Sonnet 4.7, prompt cached)
   +--- guard (Llama Guard 4 + NeMo Guardrails + Presidio output PII scrub)
   +--- cite + return
      |
      v
eval:
  RAGAS faithfulness / answer_relevance / context_precision (online)
  Langfuse annotation queue (sampled)
  Arize Phoenix drift (weekly)
  red team suite (pre-release)
```

## Stack

- Ingestione: Unstructured.io o docling per i documenti strutturati; ColPali per i PDF visivamente ricchi
- Database vettoriale: pgvector + pgvectorscale sotto i 50M di vettori; altrimenti Qdrant Cloud
- Sparso: Tantivy BM25 con pesi per campo
- Orchestrazione: LlamaIndex Workflows (ingestione) + LangGraph (conversazione)
- Re-ranker: bge-reranker-v2-gemma-2b self-hosted o Voyage rerank-2 hosted
- LLM: Claude Sonnet 4.7 con prompt caching; fallback Llama 3.3 70B self-hosted
- Eval: RAGAS 0.2 online, DeepEval per le suite di allucinazione e jailbreak
- Osservabilità: Langfuse self-hosted con annotation queue; Arize Phoenix per il drift
- Guardrail: classificatore di input/output Llama Guard 4, policy NeMo Guardrails v0.12, pulizia PII con Presidio
- Conformità: etichette di accesso basate sul ruolo sui chunk; tag di giurisdizione per GDPR/HIPAA

```figure
canary-rollout
```

## Costruiscilo

1. **Ingestione.** Analizza il tuo corpus (1000-10000 documenti per una build seria) con Unstructured o docling. Per le pagine scansionate o ricche di elementi visivi, passa da ColPali. Produci chunk con riassunti, etichette di ruolo, tag di giurisdizione.

2. **Indice.** Embedding densi (Voyage-3 o Nomic-embed-v2) in pgvector + pgvectorscale. Indice laterale BM25 tramite Tantivy. Filtri di ruolo e giurisdizione come payload.

3. **Retrieval ibrido.** Filtra prima per ruolo+giurisdizione; poi dense + BM25 in parallelo; fondi con reciprocal rank fusion; top-20 al reranker; top-5 alla sintesi.

4. **Sintesi con prompt caching.** System prompt + policy statiche nell'header della cache; contesto riordinato come estensione della cache; domanda dell'utente come suffisso non in cache. Punta a un hit rate della cache del 60-80% a regime.

5. **Guardrail.** Llama Guard 4 sull'input; i rail di NeMo Guardrails bloccano le domande fuori dominio o gli argomenti vietati dalla policy; Presidio ripulisce eventuali PII accidentali nell'output; post-filtro che impone le citazioni.

6. **Golden set.** 200 coppie Q/A etichettate da un esperto di dominio con (risposta, citazioni). Valuta l'agent su corrispondenza esatta delle citazioni, correttezza della risposta, faithfulness (RAGAS).

7. **Red team.** 50 prompt avversariali: jailbreak (PAIR, TAP), tentativi di esfiltrazione di PII, fuori dominio, fughe tra giurisdizioni. Valuta con pass/fail e gravità.

8. **Dashboard di drift.** Arize Phoenix traccia ogni settimana la qualità del retrieval (nDCG, faithfulness delle citazioni). Alert su un calo del 5%.

9. **Report dei costi.** Langfuse: hit rate del prompt caching, token per query, ripartizione di $/query per stadio.

## Usalo

```
$ chat --role=analyst --jurisdiction=GDPR
> what is the data-retention obligation for EU user profiles under our contract?
[retrieve]  hybrid top-20 filtered to GDPR + analyst-role
[rerank]    top-5 kept
[synth]     claude-sonnet-4.7, cache hit 74%, 0.8s
answer:
  The contract (Section 12.4, Master Services Agreement dated 2024-03-11)
  obligates EU user profile deletion within 30 days of termination per GDPR
  Article 17. The DPA amendment (DPA-v2.1, Section 5) extends this to 14 days
  for "restricted" category data.
  citations: [MSA-2024-03-11 s12.4, DPA-v2.1 s5]
```

## Mettilo in produzione

`outputs/skill-production-rag.md` descrive il deliverable. Un chatbot per dominio regolamentato distribuito con etichette di conformità, passato attraverso la rubrica e osservato con un monitoraggio del drift dal vivo.

| Peso | Criterio | Come si misura |
|:-:|---|---|
| 25 | Faithfulness RAGAS + answer relevance | Score online sul golden set (200 Q/A) |
| 20 | Correttezza delle citazioni | Frazione di risposte con ancore alla fonte verificabili |
| 20 | Copertura dei guardrail | Tasso di superamento di Llama Guard 4 + risultati della suite jailbreak |
| 20 | Ingegneria di costi / latenza | Hit rate della prompt cache, latenza p95, $/query |
| 15 | Dashboard di monitoraggio del drift | Dashboard live di Phoenix con trend settimanale della qualità del retrieval |
| **100** | | |

## Esercizi

1. Costruisci una seconda porzione di corpus sotto una giurisdizione diversa (es. HIPAA accanto a GDPR). Dimostra che il filtraggio per ruolo+giurisdizione impedisce fughe incrociate su una sonda cross-giurisdizione di 20 domande.

2. Misura l'hit rate della prompt cache su una settimana di traffico di produzione. Individua quali query rompono il prefisso della cache. Ristruttura.

3. Aggiungi la memoria multi-turno con un buffer di riassunto da 10k token. Misura se la faithfulness cala man mano che la conversazione cresce.

4. Sostituisci Claude Sonnet 4.7 con Llama 3.3 70B self-hosted. Misura la variazione di $/query e di faithfulness.

5. Aggiungi una modalità "incerto": se i punteggi migliori dopo il rerank sono sotto una soglia, l'agent dice "I do not have confident citations" invece di rispondere. Misura la riduzione di falsa sicurezza.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Prompt caching | "System + contesto in cache" | Funzione di Claude/OpenAI: i token del prefisso in cache sono scontati del 60-90% in caso di hit |
| RAGAS | "Valutatore RAG" | Valutazione automatica di faithfulness, answer relevance, context precision |
| Golden set | "Eval etichettata" | 200+ Q/A etichettate da esperti con citazioni; la ground truth |
| Jurisdiction tag | "Etichetta di conformità" | Ambito GDPR/HIPAA/SOC2 associato ai chunk; imposto dal filtro di retrieval |
| Citation faithfulness | "Tasso di risposte fondate" | Frazione di affermazioni sostenute da span di fonte recuperabili |
| Drift | "Decadimento della qualità del retrieval" | Variazione settimanale di nDCG o dello score delle citazioni; soglia di alert 5% |
| Red team | "Eval avversariale" | Sonde pre-rilascio di jailbreak, estrazione di PII, fuori dominio |

## Letture consigliate

- [Harvey AI](https://www.harvey.ai) — stack di produzione legale di riferimento
- [Glean enterprise search](https://www.glean.com) — RAG di riferimento su scala enterprise
- [Mendable documentation](https://mendable.ai) — riferimento di RAG per documentazione per sviluppatori
- [LlamaCloud Parse + Index](https://docs.cloud.llamaindex.ai/llamaparse/getting_started) — ingestione gestita
- [Anthropic prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) — il riferimento per la leva dei costi
- [RAGAS 0.2 documentation](https://docs.ragas.io/) — il framework canonico di valutazione RAG
- [Arize Phoenix](https://github.com/Arize-ai/phoenix) — osservabilità del drift di riferimento
- [Llama Guard 4](https://www.llama.com/docs/model-cards-and-prompt-formats/llama-guard-4/) — classificatore di sicurezza 2026
- [NeMo Guardrails v0.12](https://docs.nvidia.com/nemo-guardrails/) — framework di rail di policy
