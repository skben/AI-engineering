# Dialogue State Tracking

> "Voglio un ristorante economico a nord... anzi, di fascia media... e aggiungi italiano." Tre turni, tre aggiornamenti di stato. Il DST mantiene sincronizzato il dizionario slot-valore, così la prenotazione funziona.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 17 (Chatbots), Phase 5 · 20 (Structured Outputs)
**Time:** ~75 minutes

## Il problema

In un sistema di dialogo orientato ai compiti, l'obiettivo dell'utente è codificato come un insieme di coppie slot-valore: `{cuisine: italian, area: north, price: moderate}`. Ogni turno dell'utente può aggiungere, cambiare o rimuovere uno slot. Il sistema deve leggere l'intera conversazione e produrre correttamente lo stato corrente.

Sbaglia un solo slot e il sistema prenota il ristorante sbagliato, programma il volo sbagliato o addebita la carta sbagliata. Il DST è il cardine tra ciò che l'utente ha detto e ciò che il backend esegue.

Perché conta ancora nel 2026, nonostante gli LLM:

- I domini sensibili alla conformità (banche, sanità, prenotazioni aeree) richiedono valori di slot deterministici, non generazione libera.
- Gli agent con uso degli strumenti hanno ancora bisogno della risoluzione degli slot prima di chiamare le API.
- La correzione multi-turno è più difficile di quanto sembri: "anzi no, facciamo giovedì."

La pipeline moderna: concetti classici di DST + estrattori LLM + guardrail con output strutturato.

## Il concetto

![DST: dialog history → slot-value state](../assets/dst.svg)

**Struttura del compito.** Uno schema definisce i domini (ristorante, hotel, taxi) e i loro slot (cuisine, area, price, people). Ogni slot può essere vuoto, riempito con un valore di un insieme chiuso (price: {cheap, moderate, expensive}) o con un valore libero (name: "The Copper Kettle").

**Due formulazioni del DST.**

- **Classificazione.** Per ogni coppia (slot, candidate_value), prevedi sì/no. Funziona per slot a vocabolario chiuso. Standard prima del 2020.
- **Generazione.** Dato il dialogo, genera i valori degli slot come testo libero. Funziona per slot a vocabolario aperto. Il default moderno.

**Metrica.** Joint Goal Accuracy (JGA): la frazione di turni in cui *ogni* slot è corretto. Tutto o niente. La classifica di MultiWOZ 2.4 nel 2026 arriva intorno all'83%.

**Architetture.**

1. **Basata su regole (regex sugli slot + parole chiave).** Baseline solida per domini ristretti. Facile da debuggare.
2. **TripPy / BERT-DST.** Generazione basata sulla copia con encoding BERT. Lo standard prima degli LLM.
3. **LDST (LLaMA + LoRA).** LLM istruito con prompting per dominio-slot. Raggiunge la qualità di ChatGPT su MultiWOZ 2.4.
4. **Ontology-free (2024–26).** Salta lo schema; genera direttamente nomi e valori degli slot. Gestisce i domini aperti.
5. **Prompt + output strutturato (2024–26).** LLM con schema Pydantic + decoding vincolato. 5 righe di codice, pronto per la produzione.

### Le classiche modalità di fallimento

- **Co-reference tra turni.** "Restiamo con la prima opzione." Bisogna risolvere di quale opzione si parla.
- **Sovrascrivere o aggiungere.** L'utente dice "aggiungi italiano." Sostituisci la cucina o la aggiungi?
- **Conferme implicite.** "OK, bene": ha accettato la prenotazione proposta?
- **Correzione.** "Anzi, facciamo alle 19." Bisogna aggiornare l'orario senza azzerare gli altri slot.
- **Coreferenza con l'enunciato precedente del sistema.** "Sì, quello." Quale "quello"?

```figure
n5-slot-tracker
```

## Costruiscilo

### Passo 1: estrattore di slot basato su regole

Vedi `code/main.py`. Regex + dizionari di sinonimi coprono il 70% degli enunciati canonici nei domini ristretti:

```python
CUISINE_SYNONYMS = {
    "italian": ["italian", "pasta", "pizza", "italy"],
    "chinese": ["chinese", "chow mein", "noodles"],
}


def extract_cuisine(utterance):
    for canonical, synonyms in CUISINE_SYNONYMS.items():
        if any(syn in utterance.lower() for syn in synonyms):
            return canonical
    return None
```

Fragile fuori dal vocabolario canonico. Funziona per le conferme deterministiche degli slot.

### Passo 2: ciclo di aggiornamento dello stato

```python
def update_state(state, utterance):
    new_state = dict(state)
    for slot, extractor in SLOT_EXTRACTORS.items():
        value = extractor(utterance)
        if value is not None:
            new_state[slot] = value
    for slot in NEGATION_CLEARS:
        if is_negated(utterance, slot):
            new_state[slot] = None
    return new_state
```

Tre invarianti:

- Non azzerare mai uno slot che l'utente non ha toccato.
- Una negazione esplicita ("lascia stare la cucina") deve cancellare.
- Una correzione dell'utente ("anzi...") deve sovrascrivere, non aggiungere.

### Passo 3: DST guidato da LLM con output strutturato

```python
from pydantic import BaseModel
from typing import Literal, Optional
import instructor

class RestaurantState(BaseModel):
    cuisine: Optional[Literal["italian", "chinese", "indian", "thai", "any"]] = None
    area: Optional[Literal["north", "south", "east", "west", "center"]] = None
    price: Optional[Literal["cheap", "moderate", "expensive"]] = None
    people: Optional[int] = None
    day: Optional[str] = None


def llm_dst(history, llm):
    prompt = f"""You track the slot values of a restaurant booking across turns.
Dialogue so far:
{render(history)}

Update the state based on the latest user turn. Output only the JSON state."""
    return llm(prompt, response_model=RestaurantState)
```

Instructor + Pydantic garantiscono un oggetto di stato valido. Niente regex, niente schemi non corrispondenti, niente slot allucinati.

### Passo 4: valutazione con JGA

```python
def joint_goal_accuracy(predicted_states, gold_states):
    correct = sum(1 for p, g in zip(predicted_states, gold_states) if p == g)
    return correct / len(predicted_states)
```

Calibra: in quale frazione di turni il sistema sbaglia TUTTI gli slot? Per MultiWOZ 2.4, i migliori sistemi del 2026 ottengono 80-83%. Il tuo sistema in-domain dovrebbe superarlo sul tuo vocabolario ristretto, altrimenti la baseline LLM ti batte.

### Passo 5: gestire la correzione

```python
CORRECTION_CUES = {"actually", "no wait", "on second thought", "change that to"}


def is_correction(utterance):
    return any(cue in utterance.lower() for cue in CORRECTION_CUES)
```

Quando rilevi una correzione, sovrascrivi l'ultimo slot aggiornato invece di aggiungere. Difficile da fare bene senza l'aiuto di un LLM. Il pattern moderno: lascia sempre che l'LLM rigeneri l'intero stato dalla cronologia invece di aggiornarlo in modo incrementale; questo gestisce le correzioni in modo naturale.

## Insidie

- **Costo della rigenerazione dell'intera cronologia.** Lasciare che l'LLM rigeneri lo stato a ogni turno costa $O(n^2)$ token in totale. Limita la cronologia o riassumi i turni più vecchi.
- **Schema drift.** Aggiungere nuovi slot a posteriori rompe i vecchi dati di addestramento. Versiona lo schema.
- **Maiuscole e minuscole.** "Italian" vs "italian" vs "ITALIAN": normalizza ovunque.
- **Ereditarietà implicita.** Se l'utente ha già specificato "per 4 persone," una nuova richiesta per un orario diverso non deve azzerare people. Passa sempre la cronologia completa.
- **Libero vs insieme chiuso.** Nomi, orari e indirizzi richiedono slot liberi; cucine e zone sono chiusi. Mescola entrambi nello schema.

## Usalo

Lo stack del 2026:

| Situazione | Approccio |
|-----------|----------|
| Dominio ristretto (uno o due intenti) | Basato su regole + regex |
| Dominio ampio, dati etichettati disponibili | LDST (LLaMA + LoRA su dati in stile MultiWOZ) |
| Dominio ampio, nessuna etichetta, pronto per la produzione | LLM + Instructor + schema Pydantic |
| Parlato / voce | ASR + normalizzatore + LLM-DST |
| Flusso di prenotazione multi-dominio | LLM guidato dallo schema con modelli Pydantic per dominio |
| Sensibile alla conformità | Basato su regole come primario, fallback LLM con flusso di conferma |

## Mettilo in produzione

Salva come `outputs/skill-dst-designer.md`:

```markdown
---
name: dst-designer
description: Design a dialogue state tracker — schema, extractor, update policy, evaluation.
version: 1.0.0
phase: 5
lesson: 29
tags: [nlp, dialogue, task-oriented]
---

Given a use case (domain, languages, vocab openness, compliance needs), output:

1. Schema. Domain list, slots per domain, open vs closed vocabulary per slot.
2. Extractor. Rule-based / seq2seq / LLM-with-Pydantic. Reason.
3. Update policy. Regenerate-whole-state / incremental; correction handling; negation handling.
4. Evaluation. Joint Goal Accuracy on a held-out dialogue set, slot-level precision/recall, confusion on the hardest slot.
5. Confirmation flow. When to explicitly ask the user to confirm (destructive actions, low-confidence extractions).

Refuse LLM-only DST for compliance-sensitive slots without a rule-based secondary check. Refuse any DST that cannot roll back a slot on user correction. Flag schemas without version tags.
```

## Esercizi

1. **Facile.** Costruisci il tracker di stato basato su regole in `code/main.py` per 3 slot (cuisine, area, price). Testalo su 10 dialoghi creati a mano. Misura la JGA.
2. **Medio.** Stesso dataset con Instructor + Pydantic + un piccolo LLM. Confronta la JGA. Ispeziona i turni più difficili.
3. **Difficile.** Implementa entrambi e fai il routing: basato su regole come primario, fallback LLM quando il sistema a regole emette <2 slot con confidenza. Misura la JGA combinata e il costo di inferenza per turno.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| DST | Dialogue state tracking | Mantenere il dizionario slot-valore lungo i turni del dialogo. |
| Slot | Unità di intento dell'utente | Parametro con nome di cui il backend ha bisogno (cuisine, date). |
| Dominio | L'area del compito | Ristorante, hotel, taxi: insiemi di slot. |
| JGA | Joint Goal Accuracy | Frazione di turni in cui ogni slot è corretto. Tutto o niente. |
| MultiWOZ | Il benchmark | Dataset WOZ multi-dominio; valutazione standard del DST. |
| DST ontology-free | Nessuno schema | Genera direttamente nomi e valori degli slot, senza una lista fissa. |
| Correzione | "Anzi..." | Turno che sovrascrive uno slot riempito in precedenza. |

## Letture consigliate

- [Budzianowski et al. (2018). MultiWOZ — A Large-Scale Multi-Domain Wizard-of-Oz](https://arxiv.org/abs/1810.00278) — il benchmark canonico.
- [Feng et al. (2023). Towards LLM-driven Dialogue State Tracking (LDST)](https://arxiv.org/abs/2310.14970) — instruction tuning di LLaMA + LoRA per il DST.
- [Heck et al. (2020). TripPy — A Triple Copy Strategy for Value Independent Neural Dialog State Tracking](https://arxiv.org/abs/2005.02877) — il cavallo di battaglia del DST basato sulla copia.
- [King, Flanigan (2024). Unsupervised End-to-End Task-Oriented Dialogue with LLMs](https://arxiv.org/abs/2404.10753) — TOD non supervisionato basato su EM.
- [MultiWOZ leaderboard](https://github.com/budzianowski/multiwoz) — risultati canonici del DST.
