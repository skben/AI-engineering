# Entity linking e disambiguazione

> La NER ha trovato "Paris". L'entity linking decide: Parigi, Francia? Paris Hilton? Paris, Texas? Paride (il principe troiano)? Senza linking, il tuo knowledge graph resta ambiguo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 06 (NER), Phase 5 · 24 (Coreference Resolution)
**Time:** ~60 minutes

## Il problema

Una frase dice: "Jordan beat the press." La tua NER etichetta "Jordan" come PERSON. Bene. Ma *quale* Jordan?

- Michael Jordan (basket)?
- Michael B. Jordan (attore)?
- Michael I. Jordan (professore di ML a Berkeley — sì, questa confusione esiste davvero nei paper di ML)?
- Giordania (il paese)?
- Jordan (nome proprio ebraico)?

L'entity linking (EL) riconduce ogni menzione a una voce univoca in una knowledge base: Wikidata, Wikipedia, DBpedia o la KB del tuo dominio. Due sotto-task:

1. **Generazione dei candidati.** Data "Jordan", quali voci della KB sono plausibili?
2. **Disambiguazione.** Dato il contesto, quale candidato è quello giusto?

Entrambi i passi si possono apprendere. Entrambi hanno benchmark. La pipeline combinata è stabile da un decennio: cambia la qualità del disambiguatore.

## Il concetto

![Pipeline di entity linking: menzione → candidati → entità disambiguata](../assets/entity-linking.svg)

**Generazione dei candidati.** Data la forma superficiale della menzione ("Jordan"), cerca i candidati in un indice di alias. I dizionari di alias di Wikipedia coprono la maggior parte delle entità nominate: "JFK" → John F. Kennedy, Jacqueline Kennedy, l'aeroporto JFK, JFK (il film). Un indice tipico restituisce 10-30 candidati per menzione.

**Disambiguazione: tre approcci.**

1. **Prior + contesto (Milne & Witten, 2008).** `P(entity | mention) × context-similarity(entity, text)`. Funziona bene, è veloce, non richiede addestramento.
2. **Basato su embedding (ESS / REL / Blink).** Codifica menzione + contesto. Codifica la descrizione di ogni candidato. Scegli il coseno massimo. Il default nel 2020-2024.
3. **Generativo (GENRE, 2021; basato su LLM, 2023+).** Decodifica il nome canonico dell'entità token per token. È vincolato a un trie di nomi di entità validi, così l'output è garantito essere un id valido della KB.

**End-to-end contro pipeline.** I modelli moderni (ELQ, BLINK, ExtEnD, GENRE) eseguono NER + generazione dei candidati + disambiguazione in un solo passaggio. In produzione dominano ancora i sistemi a pipeline, perché puoi sostituire i singoli componenti.

### Le due misure

- **Recall delle menzioni (generazione dei candidati).** Frazione delle menzioni gold in cui la voce corretta della KB compare nella lista dei candidati. È il limite inferiore per tutta la pipeline.
- **Accuratezza / F1 di disambiguazione.** Dati i candidati corretti, quanto spesso il top-1 è giusto.

Riporta sempre entrambe. Un sistema con il 99% di disambiguazione su una recall dei candidati dell'80% è una pipeline all'80%.

```figure
gx-entity-linking
```

## Costruiscilo

### Passo 1: costruisci un indice di alias dai redirect di Wikipedia

```python
alias_to_entities = {
    "jordan": ["Q41421 (Michael Jordan)", "Q810 (Jordan, country)", "Q254110 (Michael B. Jordan)"],
    "paris":  ["Q90 (Paris, France)", "Q663094 (Paris, Texas)", "Q55411 (Paris Hilton)"],
    "apple":  ["Q312 (Apple Inc.)", "Q89 (apple, fruit)"],
}
```

Dati di alias di Wikipedia: ~18M coppie (alias, entità). Scaricali dai dump di Wikidata. Memorizzali come indice invertito.

### Passo 2: disambiguazione basata sul contesto

```python
def disambiguate(mention, context, alias_index, entity_desc):
    candidates = alias_index.get(mention.lower(), [])
    if not candidates:
        return None, 0.0
    context_words = set(tokenize(context))
    best, best_score = None, -1
    for entity_id in candidates:
        desc_words = set(tokenize(entity_desc[entity_id]))
        union = len(context_words | desc_words)
        score = len(context_words & desc_words) / union if union else 0.0
        if score > best_score:
            best, best_score = entity_id, score
    return best, best_score
```

La sovrapposizione di Jaccard è un giocattolo. Sostituiscila con la similarità del coseno sugli embedding (vedi il passo 2 di `code/main.py` per la versione con transformer).

### Passo 3: basato su embedding (stile BLINK)

```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed_mention(text, mention_span):
    start, end = mention_span
    marked = f"{text[:start]} [MENTION] {text[start:end]} [/MENTION] {text[end:]}"
    return encoder.encode([marked], normalize_embeddings=True)[0]

def embed_entity(entity_id, description):
    return encoder.encode([f"{entity_id}: {description}"], normalize_embeddings=True)[0]
```

In fase di indicizzazione, calcoli l'embedding di ogni entità della KB una sola volta. In fase di query, calcoli una volta l'embedding di menzione + contesto, fai il prodotto scalare con l'insieme dei candidati e scegli il massimo.

### Passo 4: entity linking generativo (concetto)

GENRE decodifica il titolo Wikipedia dell'entità carattere per carattere. La decodifica vincolata (vedi la lezione 20) garantisce che in output possano uscire solo titoli validi. Integrazione stretta con un trie basato sulla KB. Il discendente moderno è REL-GEN, insieme all'EL tramite prompt a un LLM con output strutturato.

```python
prompt = f"""Text: {text}
Mention: {mention}
List the best Wikipedia title for this mention.
Respond with JSON: {{"title": "..."}}"""
```

Combinata con una whitelist (`choice` di Outlines), questa è la pipeline di EL più semplice da mettere in produzione nel 2026.

### Passo 5: valuta su AIDA-CoNLL

AIDA-CoNLL è il benchmark standard di EL: 1,393 articoli Reuters, 34k menzioni, entità di Wikipedia. Riporta l'accuratezza in-KB (`P@1`) e il tasso di rilevamento NIL fuori dalla KB.

## Insidie

- **Gestione dei NIL.** Alcune menzioni non sono nella KB (entità emergenti, persone poco note). I sistemi devono predire NIL invece di indovinare l'entità sbagliata. Si misura a parte.
- **Errori sui confini delle menzioni.** La NER a monte perde span parziali ("Bank of America" etichettato solo come "Bank"). La recall dell'EL cala.
- **Bias di popolarità.** I sistemi addestrati predicono troppo le entità frequenti. Una menzione di "Michael I. Jordan" in un paper di ML viene spesso collegata al Jordan del basket.
- **EL cross-lingua.** Mappare menzioni in un testo cinese su entità della Wikipedia inglese. Richiede un encoder multilingue o un passo di traduzione.
- **KB non aggiornata.** Nuove aziende, eventi e persone non sono nel dump di Wikipedia dell'anno scorso. Le pipeline in produzione hanno bisogno di un ciclo di aggiornamento.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Inglese generico + Wikipedia | BLINK o REL |
| Cross-lingua, KB = Wikipedia | mGENRE |
| Adatto agli LLM, poche menzioni al giorno | Prompt a Claude/GPT-4 con lista di candidati + JSON vincolato |
| KB di dominio (medica, legale) | BERT personalizzato con retrieval consapevole della KB + fine-tuning su un set di dominio in stile AIDA |
| Latenza estremamente bassa | Solo prior a corrispondenza esatta (baseline Milne-Witten) |
| SOTA di ricerca | GENRE / ExtEnD / LLM-EL generativo |

Il pattern che va in produzione nel 2026: NER → coref → EL su ogni menzione → collassa i cluster in un'entità canonica per cluster. Output: un id della KB per ogni entità del documento, non uno per menzione.

## Mettilo in produzione

Salva come `outputs/skill-entity-linker.md`:

```markdown
---
name: entity-linker
description: Design an entity linking pipeline — KB, candidate generator, disambiguator, evaluation.
version: 1.0.0
phase: 5
lesson: 25
tags: [nlp, entity-linking, knowledge-graph]
---

Given a use case (domain KB, language, volume, latency budget), output:

1. Knowledge base. Wikidata / Wikipedia / custom KB. Version date. Refresh cadence.
2. Candidate generator. Alias-index, embedding, or hybrid. Target mention recall @ K.
3. Disambiguator. Prior + context, embedding-based, generative, or LLM-prompted.
4. NIL strategy. Threshold on top score, classifier, or explicit NIL candidate.
5. Evaluation. Mention recall @ 30, top-1 accuracy, NIL-detection F1 on held-out set.

Refuse any EL pipeline without a mention-recall baseline (you cannot evaluate a disambiguator without knowing candidate gen surfaced the right entity). Refuse any pipeline using LLM-prompted EL without constrained output to valid KB ids. Flag systems where popularity bias affects minority entities (e.g. name-clashes) without domain fine-tuning.
```

## Esercizi

1. **Facile.** Implementa il disambiguatore prior+contesto in `code/main.py` su 10 menzioni ambigue (Paris, Jordan, Apple). Etichetta a mano l'entità corretta. Misura l'accuratezza.
2. **Medio.** Codifica 50 menzioni ambigue con un sentence transformer. Calcola l'embedding della descrizione di ogni candidato. Confronta la disambiguazione basata su embedding con la sovrapposizione di contesto di Jaccard.
3. **Difficile.** Costruisci una KB di dominio da 1k entità (per esempio dipendenti + prodotti della tua azienda). Implementa NER + EL end-to-end. Misura precision e recall su 100 frasi tenute da parte.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Entity linking (EL) | Collegare a Wikipedia | Mappare una menzione su una voce univoca della KB. |
| Generazione dei candidati | Chi potrebbe essere? | Restituire una rosa di voci plausibili della KB per una menzione. |
| Disambiguazione | Scegliere quello giusto | Dare uno score ai candidati usando il contesto e scegliere il vincitore. |
| Indice di alias | La tabella di lookup | Mappa da forma superficiale → entità candidate. |
| NIL | Non è nella KB | Predizione esplicita che nessuna voce della KB corrisponde. |
| KB | Knowledge base | Wikidata, Wikipedia, DBpedia o la KB del tuo dominio. |
| AIDA-CoNLL | Il benchmark | 1,393 articoli Reuters con collegamenti gold alle entità. |

## Letture consigliate

- [Milne, Witten (2008). Learning to Link with Wikipedia](https://researchcommons.waikato.ac.nz/entities/publication/b9a0b520-abc5-47c5-a86a-da6c579893ab) — l'approccio fondativo prior+contesto.
- [Wu et al. (2020). Zero-shot Entity Linking with Dense Entity Retrieval (BLINK)](https://arxiv.org/abs/1911.03814) — il cavallo da tiro basato su embedding.
- [De Cao et al. (2021). Autoregressive Entity Retrieval (GENRE)](https://arxiv.org/abs/2010.00904) — EL generativo con decodifica vincolata.
- [Hoffart et al. (2011). Robust Disambiguation of Named Entities in Text (AIDA)](https://www.aclweb.org/anthology/D11-1072.pdf) — il paper del benchmark.
- [REL: An Entity Linker Standing on the Shoulders of Giants (2020)](https://arxiv.org/abs/2006.01969) — lo stack open source per la produzione.
