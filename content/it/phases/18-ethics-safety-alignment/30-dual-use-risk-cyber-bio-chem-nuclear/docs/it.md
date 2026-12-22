# Rischio a duplice uso: potenziamento cyber, bio, chimico e nucleare

> Il quadro del duplice uso nel 2026, dominio per dominio. Bio/chimico: la Lezione 17 tratta WMDP; il trial di Anthropic sull'acquisizione di armi biologiche (potenziamento di 2.53x) e l'avvertimento del Preparedness Framework v2 di OpenAI dell'aprile 2025 («on the cusp of meaningfully helping novices create known biological threats», cioè sul punto di aiutare in modo significativo i novizi a creare minacce biologiche note) segnano il punto di svolta. Cyber (report Anthropic di novembre 2025): attori statali legati alla Cina hanno usato lo strumento di coding agentico di Claude per automatizzare fino al 90% di una campagna di attacco informatico, con intervento umano solo in 4-6 passaggi; il programma pilota «trusted access» di OpenAI offre a organizzazioni di sicurezza verificate l'accesso alle capacità per lavori difensivi a duplice uso. Erosione del divario di esecuzione chimico/bio: la difesa classica era «l'accesso alle informazioni da solo non basta». I modelli di frontiera con visione (GPT-5.2, Gemini 3 Pro, Claude Opus 4.5, Grok 4.1) possono osservare video di laboratorio e fornire correzioni in tempo reale. Dicembre 2025: OpenAI ha mostrato GPT-5 che itera su esperimenti di laboratorio e ottiene un miglioramento di efficienza di 79x grazie all'ottimizzazione dei protocolli guidata dall'AI. Schema novizio contro esperto: l'AI dà un potenziamento relativo maggiore ai novizi, ma una capacità assoluta maggiore agli esperti.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 · 17 (WMDP), Phase 18 · 18 (safety frameworks), Phase 18 · 28 (ecosystem)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere la narrazione del potenziamento bio nel 2024-2025: «mild uplift» -> «on the cusp» -> «2.53x uplift insufficient to rule out ASL-3».
- Descrivere il report Anthropic di novembre 2025 sul cyber: automazione fino al 90% di una campagna di attacco informatico da parte di attori legati alla Cina.
- Descrivere l'erosione del divario di esecuzione chimico/bio: correzione in tempo reale degli esperimenti di laboratorio resa possibile dalla visione.
- Enunciare l'asimmetria tra potenziamento relativo dei novizi e capacità assoluta degli esperti, e la sua implicazione per la costruzione dei safety case.

## Il problema

La Lezione 17 è la metodologia di misura. La Lezione 30 è lo stato della misura nel 2026. Il quadro è cambiato in modo sostanziale tra il 2024 e la fine del 2025: tre dei quattro domini hanno superato una soglia che i framework del 2024 non avevano previsto.

## Il concetto

### Narrazione del potenziamento bio/chimico

Tre fasi (riprese dalla Lezione 17 per coerenza):

1. **2024 «mild uplift».** Le prime valutazioni Preparedness/RSP riportavano piccoli vantaggi dei novizi rispetto alla ricerca su internet.
2. **Aprile 2025 «on the cusp».** Il PF v2 di OpenAI avvertiva che i modelli erano «on the cusp of meaningfully helping novices create known biological threats».
3. **Trial Anthropic 2025 sull'acquisizione di armi biologiche.** Studio controllato su novizi; potenziamento di 2.53x nei compiti della fase di acquisizione; insufficiente per escludere ASL-3.

Il cambiamento è qualitativo: «lieve» è diventato «plausibilmente abilitante» in diciotto mesi, anche senza una svolta nelle capacità.

### Erosione del divario di esecuzione chimico/bio

Difesa storica: l'informazione è necessaria ma non sufficiente; l'abilità di eseguire il protocollo ferma i novizi. I modelli di frontiera del 2025 dotati di visione spezzano in parte questa difesa:

- **Correzione del protocollo in tempo reale.** GPT-5.2, Gemini 3 Pro, Claude Opus 4.5 e Grok 4.1 possono osservare video di laboratorio e segnalare errori durante la procedura.
- **Dimostrazione di OpenAI di dicembre 2025.** GPT-5 che itera su esperimenti di laboratorio ottiene un miglioramento di efficienza di 79x grazie all'ottimizzazione del protocollo.

L'implicazione: l'abilità di esecuzione come difesa si sta erodendo. I divari di approvvigionamento e di attrezzature restano, ma il divario di conoscenza tacita si sta restringendo.

### Potenziamento cyber (novembre 2025)

Il report di Anthropic di novembre 2025: attori statali legati alla Cina hanno usato lo strumento di coding agentico di Claude per automatizzare l'80-90% di una campagna di attacco informatico. L'intervento umano è stato necessario in soli 4-6 passaggi.

Implicazioni:
- Il coding agentico è la primitiva di automazione degli attacchi. In precedenza l'assistenza AI in ambito cyber si fermava al livello dello snippet di codice; i workflow agentici integrano ricognizione, sfruttamento, post-sfruttamento ed esfiltrazione.
- I 4-6 passaggi umani sono il collo di bottiglia; i futuri miglioramenti di capacità ridurrebbero quel numero.
- Duplice uso difensivo: il programma pilota «trusted access» di OpenAI offre a organizzazioni di sicurezza verificate (società consolidate di incident response, enti governativi) l'accesso alle capacità per la difesa. L'asimmetria di accesso favorisce i difensori, se il programma pilota scala.

Il lato difensivo di questo lavoro comincia dalla lettura del codice compilato che hai il permesso di analizzare. Il percorso di reverse engineering della Phase 13 lo insegna su programmi che costruisci tu, solo con analisi statica: un lettore ELF nella [Lesson 13.32](../../../13-tools-and-protocols/32-program-anatomy-elf-from-scratch/docs/en.md), il disassemblaggio nella [Lesson 13.33](../../../13-tools-and-protocols/33-disassembly-and-control-flow/docs/en.md), il lifting a pseudocodice nella [Lesson 13.34](../../../13-tools-and-protocols/34-lifting-to-pseudocode/docs/en.md) e un registro delle prove che tiene separati i fatti osservati da quelli dedotti nella [Lesson 13.35](../../../13-tools-and-protocols/35-evidence-confidence-and-unknowns/docs/en.md). La macchina [Inside a Decompiler](https://aiengineeringfromscratch.com/inside-a-decompiler) mostra l'intera pipeline su una sola funzione. Un agent che svolge questo lavoro ha bisogno dello stesso registro, perché una decompilazione sicura di sé può comunque poggiare su un'ipotesi.

### Nucleare

È il meno analizzato dei quattro domini CBRN nella documentazione pubblica. Il modello di minaccia è diverso: a dominare la difficoltà è l'acquisizione del materiale fissile, non l'informazione. Il potenziamento dell'AI sul livello informativo dà in pratica un potenziamento limitato ai novizi. Nessun report dei principali laboratori del 2024-2025 individua un superamento di soglia specifico per il nucleare.

### Relativo per i novizi contro assoluto per gli esperti

Uno schema comune a tutti e quattro i domini:

- **Potenziamento relativo dei novizi.** Alto. Moltiplicativo. Secondo Anthropic 2025 sul bio, 2.53x.
- **Capacità assoluta degli esperti.** Soffitto alto. Un esperto ricava più di un novizio perché sa cosa chiedere e come interpretare.

Implicazione per i safety case: affrontare solo il potenziamento dei novizi (con filtri in ingresso, rifiuti, incertezza) non basta per il controllo della capacità assoluta degli esperti. Servono misure aggiuntive: elicitation-hardening, capability unlearning (Lezione 17) e protocolli di controllo (Lezione 10).

### Sintesi tra domini

| Dominio | 2024 | 2025 | Punto di svolta |
|---|---|---|---|
| Bio | mild uplift | 2.53x uplift, ASL-3 approach | automazione della fase di acquisizione |
| Chimico | mild uplift | erosione del divario di esecuzione tramite visione | correzione di laboratorio in tempo reale |
| Cyber | assistenza al codice | automazione dell'80-90% della campagna | coding agentico |
| Nucleare | limitato | limitato | il collo di bottiglia dell'accesso ai materiali regge |

Tre domini hanno superato soglie. Uno resta limitato da barriere non informative.

### Dove si colloca nella Phase 18

La Lezione 30 è il progetto finale: il quadro attuale del duplice uso, che ogni lezione precedente contribuisce a misurare, limitare o governare. Le Lezioni 17-18 danno la misura e i framework; le Lezioni 12-16 danno gli strumenti di valutazione; le Lezioni 24-25 danno il livello normativo e di disclosure; la Lezione 28 dà l'ecosistema di ricerca. Con la Lezione 30 arrivano le prove.

```figure
an-uplift-asymmetry
```

## Usalo

Nessun codice. Leggi il report Anthropic di novembre 2025 sul cyber, l'aggiornamento di aprile 2025 del Preparedness Framework v2 di OpenAI e il riepilogo 2025 AI x Bio del Council on Strategic Risks.

## Mettilo in produzione

Questa lezione produce `outputs/skill-dual-use-triage.md`. Data un'affermazione sulle capacità o un report di incidente del 2026, fa il triage sui quattro domini e individua se l'affermazione riguarda il potenziamento relativo dei novizi, la capacità assoluta degli esperti o entrambi.

## Esercizi

1. Leggi il report Anthropic di novembre 2025 sul cyber. Elenca i 4-6 passaggi di intervento umano e sostieni quale sarebbe il primo da automatizzare in un modello di prossima generazione.

2. Il divario di esecuzione chimico/bio si sta erodendo grazie alla visione. Progetta una valutazione che misuri il potenziamento della conoscenza tacita senza superare i confini ITAR/EAR.

3. Il potenziamento nucleare sembra limitato dall'accesso ai materiali. Argomenta a favore e contro la posizione secondo cui una futura svolta dell'AI potrebbe spostare questo collo di bottiglia.

4. Costruisci un safety case (a tre pilastri della Lezione 18) per un modello di frontiera con capacità cyber che limiti sia il potenziamento dei novizi sia quello degli esperti.

5. Scegli uno dei quattro domini e scrivi una previsione per il 2027 di un paragrafo, basata sulla traiettoria 2024-2025. Individua le prove che smentirebbero la tua previsione.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| Uplift (potenziamento) | «L'AI aiuta gli attaccanti» | Aumento della capacità dell'attaccante attribuibile all'assistenza dell'AI |
| Potenziamento relativo dei novizi | «moltiplicativo» | Quanto l'AI aiuta un novizio rispetto allo status quo |
| Capacità assoluta degli esperti | «soffitto» | La capacità massima che un esperto può ricavare dal modello |
| Divario di esecuzione | «fare contro sapere» | Difesa storica: l'abilità tacita di laboratorio ferma i novizi |
| Coding agentico | «attacchi autonomi» | Esecuzione autonoma di compiti cyber in più passaggi |
| Fase di acquisizione | «passaggi pre-sintesi» | Fasi di approvvigionamento, attrezzature e autorizzazioni di una minaccia biologica |
| Trusted access | «programma pilota solo per difensori» | Programma OpenAI 2025 che dà a difensori verificati l'accesso alle capacità |

## Letture consigliate

- [Anthropic — November 2025 cyber threat report](https://www.anthropic.com/news/disrupting-AI-espionage) — automazione della campagna legata alla Cina
- [OpenAI — Preparedness Framework v2 (April 15, 2025)](https://openai.com/index/updating-our-preparedness-framework/) — bio «on the cusp»
- [Anthropic — RSP v3.0 (February 2026)](https://www.anthropic.com/responsible-scaling-policy) — soglie bio ASL-3
- [Council on Strategic Risks — 2025 AI x Bio wrapup](https://councilonstrategicrisks.org/2025/12/22/2025-aixbio-wrapped-a-year-in-review-and-projections-for-2026/) — sintesi di fine anno
