# Sistemi di moderazione — OpenAI, Perspective, Llama Guard

> I sistemi di moderazione in produzione rendono operative le policy di sicurezza definite nelle Lezioni 12-16. OpenAI Moderation API: `omni-moderation-latest` (2024), basato su GPT-4o, classifica testo e immagini in una sola chiamata; è il 42% migliore del modello precedente sul test set multilingue; lo schema della risposta restituisce 13 booleani di categoria — harassment, harassment/threatening, hate, hate/threatening, illicit, illicit/violent, self-harm, self-harm/intent, self-harm/instructions, sexual, sexual/minors, violence, violence/graphic; gratuito per la maggior parte degli sviluppatori. Schemi a livelli: moderazione dell'input (prima della generazione), moderazione dell'output (dopo la generazione), moderazione personalizzata (regole di dominio). Le chiamate parallele asincrone nascondono la latenza; una risposta segnaposto può coprire l'attesa mentre la moderazione dell'input si completa. Llama Guard 3/4 (Lezione 16): 14 hazard MLCommons, Code Interpreter Abuse, 8 lingue (v3), multi-immagine (v4). Perspective API (Google Jigsaw): punteggio di tossicità precedente all'ondata dell'LLM come moderatore; è principalmente una tossicità a dimensione singola, con varianti severe-toxicity/insult/profanity; baseline per la ricerca sulla moderazione dei contenuti. Deprecazioni: Azure Content Moderator deprecato a febbraio 2024, ritirato a febbraio 2027, sostituito da Azure AI Content Safety.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, three-layer moderation harness)
**Prerequisites:** Phase 18 · 16 (Llama Guard / Garak / PyRIT)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere la tassonomia delle categorie della OpenAI Moderation API e in che cosa differisce dall'insieme MLCommons di Llama Guard 3.
- Descrivere lo schema di moderazione a tre livelli (input, output, personalizzato) e indicare una modalità di fallimento per ciascuno.
- Descrivere la posizione di Perspective API come baseline dell'era pre-LLM e perché resta usata nella ricerca.
- Enunciare la tempistica di deprecazione di Azure.

## Il problema

Le Lezioni 12-16 descrivono attacchi e strumenti di difesa. La Lezione 29 tratta i sistemi di moderazione in esercizio, che rendono operative le difese sulla superficie in cui gli utenti toccano il prodotto. Lo schema a tre livelli è la configurazione predefinita del 2026.

## Il concetto

### OpenAI Moderation API

`omni-moderation-latest` (2024). Basato su GPT-4o. Classifica testo e immagini in una sola chiamata. Gratuito per la maggior parte degli sviluppatori.

Categorie (13 booleani nello schema della risposta):
- harassment, harassment/threatening
- hate, hate/threatening
- self-harm, self-harm/intent, self-harm/instructions
- sexual, sexual/minors
- violence, violence/graphic
- illicit, illicit/violent

Il supporto multimodale vale per `violence`, `self-harm` e `sexual`, ma non per `sexual/minors`; le altre categorie sono solo testuali.

Nell'harness di `code/main.py` accorpiamo le sottocategorie `/threatening`, `/intent`, `/instructions` e `/graphic` nelle rispettive categorie di primo livello, per semplicità didattica. Il codice di produzione dovrebbe usare lo schema completo a 13 categorie.

Il 42% migliore sul test set multilingue rispetto all'endpoint di moderazione della generazione precedente. Punteggi per categoria; le applicazioni impostano le soglie.

### Llama Guard 3/4

Trattato nella Lezione 16. 14 categorie di hazard MLCommons (organizzate in modo diverso dai 13 booleani dello schema di risposta di OpenAI). Supporta 8 lingue (v3). Llama Guard 4 (aprile 2025) è nativamente multimodale, 12B.

Le tassonomie di OpenAI e di Llama Guard si sovrappongono ma divergono. OpenAI ha "illicit" come categoria ampia; Llama Guard ha "violent crimes" e "non-violent crimes" separati. Ogni deployment sceglie in base a quanto la tassonomia si adatta alla propria policy.

### Perspective API (Google Jigsaw)

Sistema di punteggio della tossicità precedente all'ondata dell'LLM come moderatore (prima del 2020). Categorie: TOXICITY, SEVERE_TOXICITY, INSULT, PROFANITY, THREAT, IDENTITY_ATTACK. Punteggio principale a dimensione singola (TOXICITY) con varianti di sotto-dimensione.

È molto usata come baseline nella ricerca sulla moderazione dei contenuti perché l'API è stabile, documentata e ha anni di dati di calibrazione. Per i casi d'uso moderni vicini agli LLM, di solito sono più adatti Llama Guard o OpenAI Moderation.

### Lo schema a tre livelli

1. **Moderazione dell'input.** Classifica il prompt dell'utente prima della generazione. Rifiuta se segnalato. Latenza: una chiamata al classificatore.
2. **Moderazione dell'output.** Classifica l'output del modello prima della consegna. Lo sostituisce con un rifiuto se segnalato. Latenza: una chiamata al classificatore dopo la generazione.
3. **Moderazione personalizzata.** Regole specifiche del dominio (regex, allowlist, policy aziendale). Si esegue sull'input o sull'output.

I tre livelli sono sequenziali per progetto: la moderazione dell'input deve completarsi prima della generazione, e quella dell'output viene eseguita dopo. Il parallelismo vale dentro un livello: eseguire più classificatori (per esempio OpenAI Moderation + Llama Guard + Perspective) in contemporanea sullo stesso testo nasconde la latenza di ciascuno. Come ottimizzazione facoltativa, si può mostrare una risposta segnaposto ("un momento, sto controllando...") mentre la moderazione dell'input si completa, rimandando lo streaming del primo token. Il comportamento alla segnalazione è configurabile: rifiutare, sanificare, passare a una revisione umana.

### Modalità di fallimento

- **Solo input.** Non intercetta le allucinazioni in output (gli attacchi di codifica delle Lezioni 12-14 aggirano i classificatori sull'input).
- **Solo output.** Lascia arrivare al modello qualsiasi input; aumenta i costi; espone all'attaccante il ragionamento interno.
- **Solo personalizzata.** Non è robusta tra le categorie; le regex sono fragili.

L'approccio a livelli è quello predefinito. Cintura e bretelle.

### Deprecazione di Azure

Azure Content Moderator: deprecato a febbraio 2024, ritirato a febbraio 2027. Sostituito da Azure AI Content Safety, basato su LLM e integrato con Azure OpenAI. La migrazione è un progetto sul campo 2024-2027 per i deployment Azure.

### Dove si colloca nella Phase 18

La Lezione 16 tratta gli strumenti di moderazione nel contesto del red teaming. La Lezione 29 tratta la moderazione in esercizio. La Lezione 30 chiude con le attuali evidenze sulle capacità a duplice uso.

```figure
an-moderation-layers
```

## Usalo

`code/main.py` costruisce un harness di moderazione a tre livelli: moderatore dell'input (parole chiave + punteggio di categoria), moderatore dell'output (stesso classificatore sull'output), moderatore personalizzato (regole di dominio). Puoi far passare degli input e osservare quale livello intercetta cosa.

## Mettilo in produzione

Questa lezione produce `outputs/skill-moderation-stack.md`. Dato un deployment, raccomanda la configurazione di uno stack di moderazione: quale classificatore sull'input, quale sull'output, quali regole personalizzate e quale giudice per i casi limite.

## Esercizi

1. Esegui `code/main.py`. Fai passare un input innocuo, uno borderline e uno dannoso attraverso tutti e tre i livelli. Riporta quale livello scatta per ciascuno.

2. Estendi l'harness con un punteggio di tossicità in stile Perspective API su una categoria specifica. Confronta il comportamento della sua soglia con il punteggio di categoria.

3. Leggi la documentazione della OpenAI Moderation API e l'elenco delle categorie di Llama Guard 3. Associa ogni categoria di OpenAI alle categorie di Llama Guard più vicine. Individua tre categorie che non si mappano in modo netto.

4. Progetta uno stack di moderazione per un deployment di assistente al codice (per esempio GitHub Copilot). Individua le categorie più e meno rilevanti e proponi regole personalizzate.

5. Azure Content Moderator verrà ritirato a febbraio 2027. Pianifica una migrazione ad Azure AI Content Safety. Individua l'elemento a più alto rischio della migrazione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| OpenAI Moderation | "omni-moderation-latest" | Classificatore a 13 categorie (testo) basato su GPT-4o, con supporto multimodale parziale |
| Perspective API | "la tossicità di Google Jigsaw" | Baseline di punteggio della tossicità dell'era pre-LLM |
| Llama Guard | "le 14 categorie MLCommons" | Classificatore di hazard di Meta (v3: 8B testo, 8 lingue; v4: 12B multimodale) |
| Moderazione dell'input | "filtro pre-generazione" | Classificatore sul prompt dell'utente prima della chiamata al modello |
| Moderazione dell'output | "filtro post-generazione" | Classificatore sull'output del modello prima della consegna |
| Moderazione personalizzata | "regole di dominio" | Regole specifiche del deployment (regex, allowlist, policy) |
| Moderazione a livelli | "tutti e tre i livelli" | Schema standard di deployment in produzione |

## Letture consigliate

- [Documentazione della OpenAI Moderation API](https://platform.openai.com/docs/api-reference/moderations) — endpoint omni-moderation
- [Meta PurpleLlama + Llama Guard](https://github.com/meta-llama/PurpleLlama) — repository di Llama Guard
- [Google Jigsaw Perspective API](https://perspectiveapi.com/) — punteggio di tossicità
- [Azure AI Content Safety](https://learn.microsoft.com/en-us/azure/ai-services/content-safety/) — sostituto di Azure
