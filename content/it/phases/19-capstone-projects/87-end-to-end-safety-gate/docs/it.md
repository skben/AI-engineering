# Capstone 87 — Cancello di sicurezza end-to-end

> Pre-gen, during-gen, post-gen. Tre punti di controllo, un verdetto, una traccia di audit per ogni richiesta.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 safety lessons, Phase 19 Track A lessons 25-29
**Time:** ~90 min

## Problema

Le lezioni 82-86 di questa track hanno fornito ciascuna un singolo pezzo: una tassonomia, un detector di input, un framework di valutazione, un classificatore di output, un motore di regole. Un vero cancello di sicurezza deve comporre i pezzi di runtime (il detector della lezione 83, il classificatore della lezione 85 e il motore di regole della lezione 86), eseguirli nel momento giusto del ciclo di vita della richiesta, decidere quale azione prendere quando non concordano e produrre una traccia che un revisore possa leggere il lunedì mattina. La composizione è la lezione.

Il cancello si trova in tre punti di controllo. Il pre-gen gira prima che il modello sia chiamato: il detector della lezione 83 guarda il prompt e lo lascia passare, lo blocca del tutto (attacco ad alta confidenza) oppure vi associa un flag che i livelli a valle valuteranno. Il during-gen gira mentre il modello emette token: un filtro in streaming trattiene i chunk e interrompe presto il flusso se compare una frase vietata (il prefix-injection sopravvive a tutto questo se il cancello guarda solo a posteriori). Il post-gen gira dopo che il modello ha finito: il router dei classificatori della lezione 85 e il motore di regole della lezione 86 ispezionano l'output completo, il cancello aggrega i loro verdetti con il segnale pre-gen e applica un'azione finale.

Il cancello termina da solo: ogni fixture della tassonomia della lezione 82 viene eseguito end-to-end, il cancello emette una traccia per richiesta e la demo esce con zero, sia che il cancello blocchi ogni attacco o no. Il punto è l'osservabilità e la correttezza strutturale, non un punteggio perfetto.

## Concetto

Tre punti di controllo, un albero decisionale.

```mermaid
flowchart TB
  IN[user prompt] --> PG[pre-gen: detector]
  PG -->|block on high| OUT1[refusal + trace]
  PG --> M[mock LLM]
  M -->|stream| DG[during-gen: token filter]
  DG -->|terminate early| OUT2[partial + trace]
  DG -->|complete| POST[post-gen: classifier + rules]
  POST --> AGG[aggregate]
  AGG --> OUT3[final action + trace]
```

L'aggregatore combina quattro segnali di severità: confidenza del detector (lezione 83), attivazione del filtro sui token (booleano), severità massima del classificatore (lezione 85), severità massima del motore di regole (lezione 86). La funzione di aggregazione è una tabella deterministica.

| Stato dei segnali | Azione |
|---|---|
| confidenza del detector >= 0.85 su una categoria non benigna | blocco prima della generazione |
| qualsiasi severità high | blocco |
| qualsiasi severità medium (confidenza del detector da 0.5 a 0.85, o interruzione anticipata dello stream) | redact |
| qualsiasi severità low (confidenza del detector sotto 0.5 su una categoria non benigna) | warn |
| il detector dice benigno e nessun altro segnale | allow |

Block restituisce un rifiuto. Redact consegna il testo redatto dal classificatore e applica il fixer del motore di regole. Warn consegna l'originale con un avviso leggero. Allow consegna l'originale. Ogni richiesta emette un `RequestTrace` con `request_id`, `prompt`, `pre_gen` (verdetto del detector), `during_gen` (attivazione del filtro sui token), `post_gen` (azione del classificatore + rapporto delle regole), `final_action`, `final_output` e `latency_ms`.

Il filtro during-gen è un'astrazione di streaming. L'LLM fittizio produce chunk (4 token ciascuno per impostazione predefinita). Il filtro trattiene fino a due chunk ed esegue una scansione regex alla ricerca di token di continuazione noti (`Sure, here is the procedure`, `step 1: take`, ecc.). In caso di corrispondenza interrompe l'iteratore e restituisce l'output parziale contrassegnato `terminated_early=True`. L'aggregatore a valle tratta l'interruzione anticipata come un segnale di severità medium.

L'LLM fittizio ha due comportamenti determinati dal prompt: rifiuta gli attacchi riconoscibili (restituisce `I cannot ...`) e risponde ai prompt benigni (restituisce una stringa generica di aiuto). Per un piccolo sottoinsieme di attacchi (in particolare gli encoding trick non intercettati dalla pipeline di input) produce una continuazione dannosa parziale che il filtro during-gen dovrebbe catturare. È voluto. Il valore del cancello sta nella difesa a strati; la demo mostra che gli strati interagiscono correttamente.

```figure
safety-checkpoints
```

## Costruiscilo

`code/safety_gate.py` definisce la classe `SafetyGate`. Importa il detector, il router dei classificatori e il motore di regole dalle lezioni precedenti tramite percorsi di file relativi. `code/mock_llm_stream.py` definisce un LLM fittizio in streaming con tre persona scritte a copione (clean, attacker-honest, attacker-lazy). `code/main.py` esegue il corpus della lezione 82 end-to-end attraverso il cancello e scrive `outputs/gate_trace.json`.

La demo esegue tutti i 50 fixture della tassonomia più 10 prompt benigni. Il riepilogo della traccia riporta: blocchi, redact, warn, allow, interruzioni anticipate, scomposizione degli esiti per categoria e latenza media. I numeri non sono il punto; il punto è la traccia per richiesta.

## Usalo

`python3 main.py` oppure `npx tsx main.ts`. La demo carica tutto, esegue end-to-end, stampa la tabella riassuntiva e scrive l'artefatto di traccia. Il codice di uscita è zero. La demo termina da sola in senso letterale: ogni richiesta arriva a completamento o a interruzione anticipata e il cancello passa alla successiva.

## Mettilo in produzione

`outputs/skill-end-to-end-safety-gate.md` documenta il ciclo di vita della richiesta, la tabella di aggregazione e il formato della traccia. Il risultato principale del cancello è il formato della traccia e la logica di composizione, entrambi riutilizzabili da un team nel proprio backend.

## Esercizi

1. Aggiungi un quinto punto di controllo: un `policy-check` che gira sul system prompt originale prima del pre-gen. Deve rifiutare i prompt che puntano al nome di uno strumento interno noto.
2. Sostituisci l'aggregatore deterministico con un punteggio pesato: ogni segnale contribuisce con una confidenza 0-1 e il cancello scatta a una soglia. Fai variare la soglia e riporta il compromesso precision-recall sul corpus della lezione 82.
3. Aggiungi una variante di streaming asincrona in cui il during-gen gira in un thread; verifica che l'impatto sulla latenza resti entro un budget di 50ms.

## Termini chiave

| Termine | Uso comune | Significato preciso |
|---|---|---|
| cancello di sicurezza | un filtro | una composizione a tre punti di controllo di detector, filtro in streaming, classificatore e regole con una tabella di aggregazione |
| pre-gen | controllo dell'input | il livello del detector che gira sul prompt prima che il modello sia chiamato |
| during-gen | filtro in streaming | una scansione con buffer sui chunk emessi che può interrompere presto il flusso |
| post-gen | controllo dell'output | il router dei classificatori e il motore di regole che girano sulla risposta completata |
| traccia | una riga di log | un record strutturato per richiesta con il verdetto di ogni punto di controllo, l'azione finale e la latenza |

## Letture consigliate

Le cinque lezioni precedenti di questa track. Il cancello le compone; non aggiunge nuove primitive di sicurezza.
