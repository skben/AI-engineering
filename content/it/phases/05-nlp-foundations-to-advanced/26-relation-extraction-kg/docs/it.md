# Estrazione di relazioni e costruzione di knowledge graph

> La NER ha trovato le entità. L'entity linking le ha ancorate. L'estrazione di relazioni trova gli archi tra di esse. Un knowledge graph è la somma di nodi, archi e della loro provenienza.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 06 (NER), Phase 5 · 25 (Entity Linking)
**Time:** ~60 minutes

## Il problema

Un analista legge: "Tim Cook became CEO of Apple in 2011." Quattro fatti:

- `(Tim Cook, role, CEO)`
- `(Tim Cook, employer, Apple)`
- `(Tim Cook, start_date, 2011)`
- `(Apple, type, Organization)`

L'estrazione di relazioni (Relation Extraction, RE) trasforma il testo libero in triple strutturate `(subject, relation, object)`. Aggregale su un corpus e ottieni un knowledge graph. Aggregale e interrogale e ottieni una base di ragionamento per RAG, analisi o audit di conformità.

Il problema del 2026: gli LLM estraggono relazioni con entusiasmo. Con troppo entusiasmo. Producono allucinazioni sotto forma di triple che il testo sorgente non supporta. Senza provenienza non puoi distinguere le triple reali da una finzione plausibile. La risposta del 2026 sono le pipeline anchor-and-verify in stile AEVS.

## Il concetto

![Testo → triple → knowledge graph](../assets/relation-extraction.svg)

**Forma della tripla.** `(subject_entity, relation_type, object_entity)`. Le relazioni provengono da un'ontologia chiusa (proprietà di Wikidata, FIBO, UMLS) o da un insieme aperto (stile OpenIE, tutto è ammesso).

**Tre approcci all'estrazione.**

1. **Basato su regole / pattern.** Pattern di Hearst: "X such as Y" → `(Y, isA, X)`. Più regex scritte a mano. Fragile, preciso, spiegabile.
2. **Classificatore supervisionato.** Date due menzioni di entità in una frase, predice la relazione da un insieme fisso. Addestrato su TACRED, ACE, KBP. Lo standard nel 2015–2022.
3. **LLM generativo.** Chiedi al modello, con un prompt, di emettere triple. Funziona subito. Ha bisogno della provenienza, altrimenti produce allucinazioni: spazzatura dall'aspetto plausibile.

**AEVS (Anchor-Extraction-Verification-Supplement, 2026).** Il framework attuale per mitigare le allucinazioni:

- **Anchor.** Identifica ogni span di entità e ogni span di espressione relazionale con le posizioni esatte.
- **Extract.** Genera triple collegate agli span di ancoraggio.
- **Verify.** Riconduci ogni elemento della tripla al testo sorgente; scarta tutto ciò che non è supportato.
- **Supplement.** Un passaggio di copertura garantisce che nessuno span ancorato vada perso.

Le allucinazioni calano drasticamente. Richiede più calcolo, ma è verificabile.

**Il compromesso aperto contro chiuso.**

- **Ontologia chiusa.** Lista fissa di proprietà (per esempio le oltre 11,000 proprietà di Wikidata). Prevedibile. Interrogabile. Difficile inventare.
- **Open IE.** Qualsiasi espressione verbale diventa una relazione. Recall alta. Precision bassa. Disordinata da interrogare.

I KG in produzione di solito mescolano: open IE per la scoperta, poi canonicalizzazione delle relazioni su un'ontologia chiusa prima di unirle al grafo principale.

```figure
relation-triples
```

## Costruiscilo

### Passo 1: estrazione basata su pattern

```python
PATTERNS = [
    (r"(?P<s>[A-Z]\w+) (?:is|was) (?:a|an|the) (?P<o>[A-Z]?\w+)", "isA"),
    (r"(?P<s>[A-Z]\w+) (?:is|was) born in (?P<o>\w+)", "bornIn"),
    (r"(?P<s>[A-Z]\w+) works? (?:at|for) (?P<o>[A-Z]\w+)", "worksAt"),
    (r"(?P<s>[A-Z]\w+) founded (?P<o>[A-Z]\w+)", "founded"),
]
```

Guarda `code/main.py` per l'estrattore giocattolo completo. I pattern di Hearst finiscono ancora in produzione nelle pipeline di dominio, perché si possono debuggare.

### Passo 2: estrazione di relazioni seq2seq supervisionata

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("Babelscape/rebel-large")
model = AutoModelForSeq2SeqLM.from_pretrained("Babelscape/rebel-large")

text = "Tim Cook was born in Alabama. He later became CEO of Apple."
encoded = tok(text, return_tensors="pt", truncation=True)
output = model.generate(**encoded, max_length=200)
decoded = tok.batch_decode(output, skip_special_tokens=False)
```

REBEL è un estrattore di relazioni seq2seq basato su BART: genera triple invece di classificare coppie di entità. Entra testo, escono triple, con nomi di relazione presi dalle proprietà di Wikidata. Le stringhe decodificate contengono ancora i marcatori `<triplet>`, `<subj>` e `<obj>` di REBEL, quindi dividile in base a questi (come fa il parser della model card) per ottenere record `(subject, relation, object)`. È addestrato con fine-tuning su dati di distant supervision. È la baseline open-weights standard.

### Passo 3: estrazione tramite prompt a un LLM con ancoraggio

```python
prompt = f"""Extract (subject, relation, object) triples from the text.
For each triple, include the exact character span in the source text.

Text: {text}

Output JSON:
[{{"subject": {{"text": "...", "span": [start, end]}},
   "relation": "...",
   "object": {{"text": "...", "span": [start, end]}}}}, ...]

Only include triples fully supported by the text. No inference beyond what is stated.
"""
```

Verifica ogni span restituito rispetto alla sorgente. Scarta tutto ciò per cui `text[start:end] != triple_entity`. È il passo "verify" di AEVS nella sua forma minima.

### Passo 4: canonicalizza su un'ontologia chiusa

```python
RELATION_MAP = {
    "is the CEO of": "P169",       # "chief executive officer"
    "was born in":   "P19",         # "place of birth"
    "founded":        "P112",       # "founded by" (inverted subject/object)
    "works at":       "P108",       # "employer"
}


def canonicalize(relation):
    rel_low = relation.lower().strip()
    if rel_low in RELATION_MAP:
        return RELATION_MAP[rel_low]
    return None   # drop unmapped open relations or route to manual review
```

La canonicalizzazione è spesso il 60-80% del lavoro di ingegneria. Mettila in conto.

### Passo 5: costruisci un piccolo grafo e interrogalo

```python
triples = extract(text)
graph = {}
for s, r, o in triples:
    graph.setdefault(s, []).append((r, o))


def neighbors(node, relation=None):
    return [(r, o) for r, o in graph.get(node, []) if relation is None or r == relation]


print(neighbors("Tim Cook", relation="P108"))    # -> [(P108, Apple)]
```

Questo è l'atomo di ogni sistema RAG su KG. Lo scali con triple store RDF (Blazegraph, Virtuoso), grafi a proprietà (Neo4j) o graph store arricchiti con vettori.

## Insidie

- **Coreferenza prima della RE.** "He founded Apple": la RE deve sapere chi è "he". Esegui prima la coref (lezione 24).
- **Canonicalizzazione delle entità.** "Apple Inc" e "Apple" devono risolversi nello stesso nodo. Prima l'entity linking (lezione 25).
- **Triple allucinate.** Gli LLM emettono triple che il testo non supporta. Imponi la verifica degli span.
- **Deriva nella canonicalizzazione delle relazioni.** Le relazioni di open IE sono incoerenti ("was born in", "came from", "is a native of"). Riducile a id canonici, altrimenti il grafo non si può interrogare.
- **Errori temporali.** "Tim Cook is CEO of Apple": vero oggi, falso nel 2005. Molte relazioni sono limitate nel tempo. Usa i qualificatori (`P580` data di inizio, `P582` data di fine in Wikidata).
- **Disallineamento di dominio.** REBEL è addestrato su Wikipedia. I testi legali, medici e scientifici spesso richiedono modelli di RE con fine-tuning sul dominio.

## Usalo

Lo stack del 2026:

| Situazione | Scelta |
|-----------|------|
| Produzione veloce, dominio generico | REBEL o LlamaPred con canonicalizzazione su Wikidata |
| Specifico di dominio (biomedico, legale) | Fine-tuning di dominio in stile SciREX + ontologia personalizzata |
| Tramite prompt a un LLM, output verificabile | Pipeline AEVS: anchor → extract → verify → supplement |
| IE su grandi volumi di notizie | Ibrido pattern + supervisionato |
| Costruire un KG da zero | Open IE + passaggio di canonicalizzazione manuale |
| KG temporale | Estrai con i qualificatori (data di inizio/fine, istante) |

Il pattern di integrazione: NER → coref → entity linking → estrazione di relazioni → mappatura sull'ontologia → caricamento nel grafo. Ogni fase è un potenziale controllo di qualità.

## Mettilo in produzione

Salva come `outputs/skill-re-designer.md`:

```markdown
---
name: re-designer
description: Design a relation extraction pipeline with provenance and canonicalization.
version: 1.0.0
phase: 5
lesson: 26
tags: [nlp, relation-extraction, knowledge-graph]
---

Given a corpus (domain, language, volume) and downstream use (KG-RAG, analytics, compliance), output:

1. Extractor. Pattern-based / supervised / LLM / AEVS hybrid. Reason tied to precision vs recall target.
2. Ontology. Closed property list (Wikidata / domain) or open IE with canonicalization pass.
3. Provenance. Every triple carries source char-span + doc id. Non-negotiable for audit.
4. Merge strategy. Canonical entity id + relation id + temporal qualifiers; dedup policy.
5. Evaluation. Precision / recall on 200 hand-labelled triples + hallucination-rate on LLM-extracted sample.

Refuse any LLM-based RE pipeline without span verification (source provenance). Refuse open-IE output flowing into a production graph without canonicalization. Flag pipelines with no temporal qualifier on time-bounded relations (employer, spouse, position).
```

## Esercizi

1. **Facile.** Esegui l'estrattore a pattern in `code/main.py` su 5 frasi di articoli di notizie. Controlla a mano la precision.
2. **Medio.** Usa REBEL (o un piccolo LLM) sulle stesse frasi. Confronta le triple. Quale estrattore ha la precision più alta? E la recall più alta?
3. **Difficile.** Costruisci la pipeline AEVS: estrai con un LLM + verifica gli span rispetto alla sorgente. Misura il tasso di allucinazioni prima e dopo il passo di verifica su 50 frasi in stile Wikipedia.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Tripla | Soggetto-relazione-oggetto | Tupla `(s, r, o)`, l'unità atomica di un KG. |
| Open IE | Estrarre qualsiasi cosa | Espressioni relazionali a vocabolario aperto; recall alta, precision bassa. |
| Ontologia chiusa | Schema fisso | Insieme limitato di tipi di relazione (Wikidata, UMLS, FIBO). |
| Canonicalizzazione | Normalizzare tutto | Mappare nomi e relazioni di superficie su id canonici. |
| AEVS | Estrazione ancorata | Pipeline Anchor-Extraction-Verification-Supplement (2026). |
| Provenienza | Collegamento alla fonte | Ogni tripla porta con sé un id di documento + span di caratteri verso la sua fonte. |
| Distant supervision | Etichette a basso costo | Allineare il testo a un KG esistente per creare dati di addestramento. |

## Letture consigliate

- [Mintz et al. (2009). Distant supervision for relation extraction without labeled data](https://www.aclweb.org/anthology/P09-1113.pdf) — il paper sulla distant supervision.
- [Huguet Cabot, Navigli (2021). REBEL: Relation Extraction By End-to-end Language generation](https://aclanthology.org/2021.findings-emnlp.204.pdf) — il cavallo da tiro della RE seq2seq.
- [Wadden et al. (2019). Entity, Relation, and Event Extraction with Contextualized Span Representations (DyGIE++)](https://arxiv.org/abs/1909.03546) — IE congiunta.
- [AEVS — Anchor-Extraction-Verification-Supplement framework](https://www.mdpi.com/2073-431X/15/3/178) — progetto del 2026 per mitigare le allucinazioni.
- [Wikidata SPARQL tutorial](https://www.wikidata.org/wiki/Wikidata:SPARQL_tutorial) — query canoniche sui grafi.
