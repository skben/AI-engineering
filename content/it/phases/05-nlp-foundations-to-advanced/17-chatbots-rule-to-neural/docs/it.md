# Chatbot — Dalle regole al neurale agli agent LLM

> ELIZA rispondeva con il pattern matching. DialogFlow mappava gli intent. GPT rispondeva dai pesi. Claude esegue strumenti e verifica. Ogni epoca ha risolto il peggior difetto della precedente.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 5 · 13 (Question Answering), Phase 5 · 14 (Information Retrieval)
**Time:** ~75 minutes

## Il problema

Un utente dice "I want to change my flight." Il sistema deve capire che cosa vuole, quali informazioni mancano, come ottenerle e come completare l'azione. Poi l'utente dice "wait, what if I cancel instead?" e il sistema deve ricordare il contesto, cambiare compito e conservare lo stato.

La conversazione è difficile per un sistema di ML. L'input è aperto. L'output deve restare coerente per molti turni. Il sistema può dover agire sul mondo (cambiare un volo, addebitare una carta). Ogni passo sbagliato è visibile all'utente.

Le architetture dei chatbot hanno attraversato quattro paradigmi, ciascuno introdotto perché il precedente falliva in modo troppo evidente. Questa lezione li percorre in ordine. Il panorama di produzione del 2026 è un ibrido degli ultimi due.

## Il concetto

![Evoluzione dei chatbot: basati su regole → basati su retrieval → neurali → agent](../assets/chatbot.svg)

### Il mezzo secolo degli script, 1950-2001

Il primo paradigma non è durato cinque anni. È durato cinquanta. Conoscerne l'arco è importante perché ogni sistema al suo interno è la stessa macchina — confronta l'input, emetti una risposta preconfezionata, aggiorna un po' di stato — e cinquant'anni passati ad aggiungere regole a quella macchina non hanno mai prodotto il caso generale. Quel limite è il motivo per cui esistono i paradigmi dal secondo al quarto.

**1950.** Turing aggira la domanda "le macchine possono pensare?" proponendo una sostituzione operativa: se un interrogatore non sa distinguere la macchina da una persona via telescrivente, la questione filosofica è priva di senso. La conversazione diventa il benchmark del campo prima ancora che il campo abbia un nome.

**1956.** Arriva il nome: un workshop estivo a Dartmouth conia "artificial intelligence" sulla congettura che ogni aspetto dell'intelligenza "can in principle be so precisely described that a machine can be made to simulate it." La proposta stanzia due mesi per progressi sostanziali.

**1966.** ELIZA introduce il trucco della riflessione che costruisci nel Passo 1: regole di scomposizione estraggono frammenti dall'input, regole di riassemblaggio li rimandano indietro come domande. In tutto circa 200 pattern, zero stato, zero comprensione — eppure gli utenti si confidavano comunque con lei. Weizenbaum passò il resto della carriera allarmato da quanto poco meccanismo fosse bastato.

**1972.** PARRY, costruito a Stanford per modellare la paranoia, aggiunge ciò che mancava a ELIZA: lo stato interno. Variabili numeriche per paura, rabbia e sfiducia si aggiornano a ogni turno e decidono quale script scatta dopo, così input identici producono risposte diverse a seconda della conversazione fino a quel punto. In un test in cieco sulle trascrizioni, gli psichiatri distinguevano PARRY dai pazienti umani solo per caso. È l'antenato diretto del condizionamento tramite persona: un system prompt implementato come tre float. Nello stesso anno i due bot furono messi a parlare tra loro su ARPANET: uno script da terapeuta che intervista una macchina a stati paranoica, la prima conversazione bot-to-bot su una rete.

**1995.** ALICE fa scalare la ricetta di ELIZA con AIML, un dialetto XML per coppie pattern-template. Circa 40.000 categorie scritte a mano, tre vittorie al Loebner Prize. Ha dimostrato la legge di scala dei sistemi basati su regole: più regole comprano copertura, mai generalità. Ogni regola è una responsabilità che qualcuno deve mantenere.

**2001.** SmarterChild porta la ricetta davanti a 30 milioni di utenti di instant messenger e aggiunge consultazioni di backend — meteo, azioni, orari dei film — inserite nei template. Strizzando gli occhi è il tool calling in costume del 2001: analizza l'intent, chiama un servizio, rendi il risultato nella risposta.

Cinquant'anni, un solo meccanismo, un numero di regole in crescita. Il paradigma è finito non perché qualcuno l'abbia confutato, ma perché il costo di manutenzione delle macchine a stati scritte a mano cresce linearmente con la copertura, mentre le aspettative degli utenti crescono con ciò che hanno visto la settimana prima.

```figure
chatbot-lineage
```

**Basati su regole (ELIZA, AIML, DialogFlow).** Pattern scritti a mano confrontano l'input dell'utente e producono risposte. Classificatori di intent instradano verso flussi predefiniti. Macchine a stati di slot-filling raccolgono le informazioni richieste. Funzionano alla grande nell'ambito ristretto per cui sono stati progettati. Falliscono subito fuori da esso. Sono ancora in produzione in domini critici per la sicurezza (autenticazione bancaria, prenotazioni aeree) dove l'allucinazione non è tollerata.

**Basati su retrieval.** Un sistema in stile FAQ. Codifichi ogni coppia (enunciato, risposta). A runtime codifichi il messaggio dell'utente e recuperi la risposta memorizzata più vicina. Pensa alla classica funzione "articoli simili" di Zendesk. Gestisce le parafrasi meglio delle regole. Nessuna generazione, quindi nessuna allucinazione.

**Neurali (seq2seq).** Encoder-decoder addestrato su log di conversazioni. Genera risposte da zero. Fluente ma incline a output generici ("I don't know") e a derive fattuali. Mai affidabilmente in tema. È il motivo per cui Google, Facebook e Microsoft ebbero tutte chatbot deludenti nel 2016-2019.

**Agent LLM.** Un modello linguistico avvolto in un ciclo che pianifica, chiama strumenti e verifica i risultati. Non un chatbot con un prompt lungo. Un ciclo da agent: pianifica → chiama lo strumento → osserva il risultato → decidi il passo successivo. Il grounding retrieval-first (RAG) gli impedisce di allucinare. Le chiamate agli strumenti gli permettono di fare davvero le cose. Questa è l'architettura del 2026.

I quattro paradigmi non sono sostituzioni sequenziali. Un chatbot di produzione del 2026 instrada attraverso tutti e quattro: basato su regole per autenticazione e azioni distruttive, retrieval per le FAQ, generazione neurale per la formulazione naturale, agent LLM per le richieste ambigue e aperte.

## Costruiscilo

### Passo 1: pattern matching basato su regole

```python
import re


class RulePattern:
    def __init__(self, pattern, response_template):
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.template = response_template


PATTERNS = [
    RulePattern(r"my name is (\w+)", "Nice to meet you, {0}."),
    RulePattern(r"i (need|want) (.+)", "Why do you {0} {1}?"),
    RulePattern(r"i feel (.+)", "Why do you feel {0}?"),
    RulePattern(r"(.*)", "Tell me more about that."),
]


def rule_based_respond(user_input):
    for pattern in PATTERNS:
        m = pattern.regex.match(user_input.strip())
        if m:
            return pattern.template.format(*m.groups())
    return "I don't understand."
```

ELIZA in 20 righe. Il trucco della riflessione ("I feel sad" → "Why do you feel sad") è la classica demo dello psicoterapeuta di Weizenbaum 1966. Resta istruttivo.

### Passo 2: basato su retrieval (FAQ)

Questo snippet illustrativo richiede `pip install sentence-transformers` (che porta con sé torch). Il `code/main.py` eseguibile di questa lezione usa invece una similarità di Jaccard con la sola libreria standard, così la lezione funziona senza dipendenze esterne.

```python
from sentence_transformers import SentenceTransformer
import numpy as np


FAQ = [
    ("how do i reset my password", "Go to Settings > Security > Reset Password."),
    ("how do i cancel my order", "Go to Orders, find the order, click Cancel."),
    ("what is your return policy", "30-day returns on unused items, original packaging."),
]


encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
faq_questions = [q for q, _ in FAQ]
faq_embeddings = encoder.encode(faq_questions, normalize_embeddings=True)


def faq_respond(user_input, threshold=0.5):
    q_emb = encoder.encode([user_input], normalize_embeddings=True)[0]
    sims = faq_embeddings @ q_emb
    best = int(np.argmax(sims))
    if sims[best] < threshold:
        return None
    return FAQ[best][1]
```

Il rifiuto basato su soglia è la scelta di progetto chiave. Se la corrispondenza migliore non è abbastanza vicina, restituisci `None` e lascia che il sistema passi la mano.

### Passo 3: generazione neurale (baseline)

Usa un piccolo encoder-decoder istruito (FLAN-T5) o un modello conversazionale sottoposto a fine-tuning. Da solo è inutilizzabile in produzione nel 2026 (contraddizioni, deriva fuori tema, nonsense fattuale), ma viene usato dentro sistemi ibridi per la formulazione naturale. I modelli solo-decoder in stile DialoGPT richiedono separatori di turno espliciti e una gestione dell'EOS per produrre risposte coerenti; una pipeline text2text di FLAN-T5 funziona subito per un esempio didattico.

```python
from transformers import pipeline

chatbot = pipeline("text2text-generation", model="google/flan-t5-small")

response = chatbot("Respond politely to: Hi there!", max_new_tokens=40)
print(response[0]["generated_text"])
```

### Passo 4: ciclo dell'agent LLM

La forma di produzione del 2026:

```python
def agent_loop(user_message, tools, llm, max_steps=5):
    history = [{"role": "user", "content": user_message}]
    for _ in range(max_steps):
        response = llm(history, tools=tools)
        tool_call = response.get("tool_call")
        if tool_call:
            tool_name = tool_call.get("name")
            args = tool_call.get("arguments")
            if not isinstance(tool_name, str) or tool_name not in tools:
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": str(tool_name), "content": f"error: unknown tool {tool_name!r}"})
                continue
            if not isinstance(args, dict):
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": tool_name, "content": f"error: arguments must be a dict, got {type(args).__name__}"})
                continue
            fn = tools[tool_name]
            result = fn(**args)
            history.append({"role": "assistant", "tool_call": tool_call})
            history.append({"role": "tool", "name": tool_name, "content": result})
        else:
            return response["content"]
    return "I could not complete the task in the step budget."
```

Tre cose da nominare. Gli strumenti sono funzioni richiamabili che l'LLM può invocare. Il ciclo termina quando l'LLM restituisce una risposta finale invece di una chiamata a uno strumento. Il budget di passi impedisce cicli infiniti su compiti ambigui.

La produzione reale aggiunge: grounding retrieval-first (inietta i documenti rilevanti prima di ogni chiamata all'LLM), guardrail (rifiuta le azioni distruttive senza conferma), osservabilità (registra ogni passo) e valutazioni (controlli automatici che il comportamento dell'agent resti conforme alle specifiche).

### Passo 5: routing ibrido

```python
def hybrid_chat(user_input):
    if is_destructive_action(user_input):
        return structured_flow(user_input)

    faq_answer = faq_respond(user_input, threshold=0.6)
    if faq_answer:
        return faq_answer

    return agent_loop(user_input, tools, llm)


def is_destructive_action(text):
    danger_words = ["delete", "cancel", "charge", "refund", "transfer"]
    return any(w in text.lower() for w in danger_words)
```

Lo schema: regole deterministiche per tutto ciò che è distruttivo, retrieval per le FAQ preconfezionate, agent LLM per tutto il resto. È ciò che va in produzione nei sistemi di assistenza clienti del 2026.

## Usalo

Lo stack del 2026:

| Caso d'uso | Architettura |
|---------|---------------|
| Prenotazioni, pagamenti, autenticazione | Macchine a stati basate su regole + slot filling |
| FAQ di assistenza clienti | Retrieval su risposte curate |
| Chat di aiuto aperta | Agent LLM con RAG + chiamate a strumenti |
| Strumenti interni / assistenti IDE | Agent LLM con chiamate a strumenti (cerca, leggi, scrivi) |
| Chatbot compagni / di personaggi | LLM ottimizzato con system prompt di persona, retrieval sulla conoscenza |

Usa sempre il routing ibrido in produzione. Nessuna architettura da sola gestisce bene ogni richiesta. Il livello di routing è tipicamente esso stesso un piccolo classificatore di intent.

## Modalità di fallimento che arrivano ancora in produzione

- **Fabbricazione sicura di sé.** L'agent LLM afferma di aver completato un'azione che non ha eseguito. Mitigazione: verifica gli esiti, registra le chiamate agli strumenti, non lasciare mai che l'LLM dichiari di aver fatto qualcosa senza un ritorno riuscito dallo strumento.
- **Prompt injection.** L'utente inserisce testo che sovrascrive il system prompt. Classificata LLM01 nella OWASP Top 10 for LLM Applications 2025. Due varianti: injection diretta (incollata nella chat) e injection indiretta (nascosta in documenti, email o output di strumenti che l'agent legge).

  I tassi di attacco variano a seconda dello scenario. I tassi di successo misurati vanno da circa 0.5% a 8.5% sui modelli di frontiera in benchmark generali di uso degli strumenti e di coding. Configurazioni specifiche ad alto rischio (attacchi adattivi contro agent di coding AI, orchestrazione vulnerabile) hanno raggiunto circa l'84%. Tra i CVE in produzione c'è EchoLeak (CVE-2025-32711, CVSS 9.3) — una falla di esfiltrazione di dati zero-click in Microsoft 365 Copilot innescata da un'email controllata dall'attaccante.

  Mitigazioni: tratta l'input dell'utente come non attendibile lungo tutto il ciclo; sanifica prima delle chiamate agli strumenti; isola gli output degli strumenti dal prompt principale; usa il pattern Plan-Verify-Execute (PVE), in cui l'agent pianifica prima, poi verifica ogni azione rispetto a quel piano prima di eseguirla (questo impedisce ai risultati degli strumenti di iniettare nuove azioni non pianificate); richiedi la conferma dell'utente per le azioni distruttive; applica il minimo privilegio agli ambiti degli strumenti.

  Nessuna quantità di prompt engineering elimina del tutto questo rischio. Servono livelli di difesa esterni a runtime (LLM Guard, validazione tramite allowlist, rilevamento semantico di anomalie).
- **Scope creep.** L'agent esce dal compito perché una chiamata a uno strumento ha restituito informazioni solo tangenzialmente correlate. Mitigazione: contratti degli strumenti ristretti; system prompt focalizzato; valutazioni sul tasso di deriva fuori compito.
- **Cicli infiniti.** L'agent continua a chiamare lo stesso strumento. Mitigazione: budget di passi, deduplicazione delle chiamate agli strumenti, giudice LLM su "stiamo facendo progressi?".
- **Esaurimento della finestra di contesto.** Le conversazioni lunghe spingono fuori dal contesto i primi turni. Mitigazione: riassumi i turni più vecchi, recupera per similarità i turni passati rilevanti, oppure usa un modello a contesto lungo.

## Mettilo in produzione

Salva come `outputs/skill-chatbot-architect.md`:

```markdown
---
name: chatbot-architect
description: Design a chatbot stack for a given use case.
version: 1.0.0
phase: 5
lesson: 17
tags: [nlp, agents, chatbot]
---

Given a product context (user need, compliance constraints, available tools, data volume), output:

1. Architecture. Rule-based, retrieval, neural, LLM agent, or hybrid (specify which paths go where).
2. LLM choice if applicable. Name the model family (Claude, GPT-4, Llama-3.1, Mixtral). Match to tool-use quality and cost.
3. Grounding strategy. RAG sources, retrieval method (see lesson 14), tool contracts.
4. Evaluation plan. Task success rate, tool-call correctness, off-task rate, hallucination rate on held-out dialogs.

Refuse to recommend a pure-LLM agent for any destructive action (payments, account deletion, data modification) without a structured confirmation flow. Refuse to skip the prompt-injection audit if the agent has write access to anything.
```

## Esercizi

1. **Facile.** Implementa il respond basato su regole qui sopra con 10 pattern per un bot di ordinazione di una caffetteria. Testa i casi limite: ordini doppi, modifiche, annullamento, intent poco chiaro.
2. **Medio.** Costruisci un ibrido FAQ + fallback LLM. 50 voci FAQ preconfezionate per un prodotto SaaS, fallback LLM con retrieval sul sito della documentazione. Misura il tasso di rifiuto e l'accuratezza su 100 domande di assistenza reali.
3. **Difficile.** Implementa il ciclo dell'agent qui sopra con tre strumenti (search, read-user-data, send-email). Esegui una valutazione con 50 scenari di test, inclusi tentativi di prompt injection. Riporta il tasso di deriva fuori compito, il tasso di compiti falliti ed eventuali injection riuscite.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| Intent | Ciò che l'utente vuole | Etichetta categorica (book_flight, reset_password). Instradata a un handler. |
| Slot | Un'informazione | Parametro di cui il bot ha bisogno (data, destinazione). Lo slot filling è la sequenza di domande. |
| RAG | Retrieval più generazione | Recupera i documenti rilevanti, poi ancora la risposta dell'LLM a essi. |
| Tool call | Invocazione di funzione | L'LLM emette una chiamata strutturata con nome + argomenti. Il runtime la esegue e restituisce il risultato. |
| Ciclo dell'agent | Pianifica, agisci, verifica | Controller che esegue chiamate all'LLM alternate a chiamate a strumenti finché il compito non è completo. |
| Prompt injection | L'utente attacca il prompt | Input malevolo che cerca di sovrascrivere il system prompt. |

## Letture consigliate

- [Turing (1950). Computing Machinery and Intelligence](https://academic.oup.com/mind/article/LIX/236/433/986238) — il paper che ha fatto della conversazione il benchmark del campo.
- [Weizenbaum (1966). ELIZA — A Computer Program For the Study of Natural Language Communication](https://web.stanford.edu/class/cs124/p36-weizenabaum.pdf) — il paper originale sul chatbot basato su regole.
- [Colby, Weber, Hilf (1971). Artificial Paranoia](https://doi.org/10.1016/0004-3702(71)90002-6) — l'architettura a variabili affettive di PARRY, il primo chatbot con stato.
- [Thoppilan et al. (2022). LaMDA: Language Models for Dialog Applications](https://arxiv.org/abs/2201.08239) — il tardo paper di Google sui chatbot neurali, appena prima che gli agent LLM prendessero il sopravvento.
- [Yao et al. (2022). ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) — il paper che ha dato un nome al pattern del ciclo dell'agent.
- [Anthropic's guide on building effective agents](https://www.anthropic.com/research/building-effective-agents) — indicazioni di produzione del 2024 che valgono ancora nel 2026.
- [Greshake et al. (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173) — il paper sulla prompt injection.
- [OWASP Top 10 for LLM Applications 2025 — LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — la classifica che ha reso la prompt injection la principale preoccupazione di sicurezza.
- [AWS — Securing Amazon Bedrock Agents against Indirect Prompt Injections](https://aws.amazon.com/blogs/machine-learning/securing-amazon-bedrock-agents-a-guide-to-safeguarding-against-indirect-prompt-injections/) — difese pratiche a livello di orchestrazione, inclusi Plan-Verify-Execute e flussi di conferma dell'utente.
- [EchoLeak (CVE-2025-32711)](https://www.vectra.ai/topics/prompt-injection) — il CVE canonico di esfiltrazione zero-click da prompt injection indiretta. Caso di riferimento per spiegare perché gli agent con accesso in scrittura richiedono difese a runtime.
