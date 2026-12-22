# OpenAI Preparedness Framework e DeepMind Frontier Safety Framework

> L'OpenAI Preparedness Framework v2 (aprile 2025) introduce le Research Categories (Long-range Autonomy, Sandbagging, Autonomous Replication and Adaptation, Undermining Safeguards), distinte dalle Tracked Categories. Le Tracked Categories fanno scattare Capabilities Report più Safeguards Report rivisti dal Safety Advisory Group. L'FSF v3 di DeepMind (settembre 2025, con i Tracked Capability Levels aggiunti il 17 aprile 2026) include l'autonomia nei domini ML R&D e Cyber (livello 1 di autonomia ML R&D = automatizzare completamente la pipeline di R&D sull'IA a costo competitivo rispetto a umani + strumenti di IA). L'FSF v3 affronta esplicitamente il deceptive alignment tramite un monitoraggio automatico dell'uso improprio del ragionamento strumentale. La nota onesta: le Research Categories nel PF v2 (compresa Long-range Autonomy) non fanno scattare automaticamente le mitigazioni; il linguaggio della policy è "potenziali". Lo stesso DeepMind afferma che il monitoraggio automatico "non resterà sufficiente a lungo termine" se il ragionamento strumentale si rafforza.

**Type:** Learn
**Languages:** Python (stdlib, three-framework decision-table diff tool), TypeScript
**Prerequisites:** Phase 15 · 19 (Anthropic RSP)
**Time:** ~45 minutes

## Il problema

La Lezione 19 ha letto da vicino la policy di scaling di Anthropic. Questa lezione completa il quadro leggendo quelle di OpenAI e DeepMind. I tre documenti sono artefatti cugini che rispondono alla stessa domanda (quando un laboratorio di frontiera dovrebbe fermare o bloccare con un gate un modello) e convergono su un piccolo insieme di categorie, divergendo in punti specifici che contano.

La convergenza: tutti e tre indicano l'autonomia a lungo raggio come una classe di capacità da tracciare. Tutti e tre riconoscono il comportamento ingannevole (alignment faking, sandbagging) come una classe specifica di rischio. Tutti e tre hanno un organo di revisione interno. La divergenza: OpenAI divide le categorie in "Tracked" (mitigazione obbligatoria) e "Research" (nessun innesco automatico). DeepMind include l'autonomia in due domini anziché nominarla separatamente. Il laboratorio parla di Tracked contro Research, oppure Critical contro Moderate, oppure Tier-1 contro Tier-2; la conseguenza operativa del contenitore in cui cade una capacità è diversa da un laboratorio all'altro.

Leggerli insieme è l'esercizio utile. La stessa capacità può essere "mitigazione obbligatoria" in Anthropic, "monitorata ma senza innesco" in OpenAI e "tracciata in un dominio specifico" in DeepMind. La postura di policy conta.

## Il concetto

### OpenAI Preparedness Framework v2 (aprile 2025)

Struttura:

- **Tracked Categories**: fanno scattare Capabilities Report (che cosa può fare il modello) più Safeguards Report (quali mitigazioni sono in atto). Rivisti dal Safety Advisory Group prima del deployment.
- **Research Categories**: capacità del modello che il laboratorio traccia ma per cui non si impegna ancora a mitigazioni specifiche. Include Long-range Autonomy, Sandbagging, Autonomous Replication and Adaptation, Undermining Safeguards.

Inquadramento chiave nella v2: le Research Categories non fanno scattare automaticamente le mitigazioni. Il linguaggio della policy parla di mitigazioni "potenziali". È il delta specifico da osservare: la collocazione di una categoria tra Tracked e Research è il cardine tra "bloccata da un gate" e "osservata".

### DeepMind Frontier Safety Framework v3 (settembre 2025; Tracked Capability Levels aggiunti il 17 aprile 2026)

Struttura:

- **Critical Capability Levels (CCL)**: soglie di capacità in tre gruppi: uso improprio (CBRN, Cyber, Harmful Manipulation), ML R&D e un percorso esplorativo sul disallineamento. L'autonomia non è un dominio a sé; è inclusa in ML R&D e Cyber.
- **Tracked Capability Levels**: granularità aggiuntiva introdotta nell'aprile 2026. Esempio concreto: livello 1 di autonomia ML R&D = automatizzare completamente la pipeline di R&D sull'IA a costo competitivo rispetto a umani + strumenti di IA.
- **Monitoraggio del deceptive alignment**: impegno esplicito a un monitoraggio automatico dell'uso improprio del ragionamento strumentale.

L'inquadramento dell'autonomia differisce da quello di OpenAI. DeepMind non mantiene "Autonomy" come dominio di primo livello; è inclusa nei domini in cui l'autonomia causerebbe danni (ML R&D e Cyber). L'argomento è che l'autonomia senza un dominio è capacità senza rischio; il controargomento è che l'autonomia attraverso i domini è un meta-rischio che il framework dovrebbe nominare.

### Su che cosa convergono tutti e tre

- Safety Advisory Group interno (Anthropic SAG, OpenAI SAG, comitato interno di DeepMind). Revisione prima del deployment per i modelli ad alta capacità.
- Menzione esplicita del deceptive alignment / alignment faking come classe di rischio.
- Artefatti permanenti con una cadenza dichiarata (Anthropic: Frontier Safety Roadmap, Risk Report; OpenAI: Capabilities e Safeguards Report; DeepMind: ciclo di aggiornamento dell'FSF).
- Riconoscimento che le difese basate solo sul monitoraggio hanno un tetto. DeepMind è esplicito: "il monitoraggio automatico non resterà sufficiente a lungo termine".

### Dove divergono

- **Anthropic**: impegno di pausa rimosso nella v3.0; la soglia AI R&D-4 è il prossimo gate indicato.
- **OpenAI**: divisione Tracked contro Research; le Research Categories (compresa Long-range Autonomy) non bloccano automaticamente.
- **DeepMind**: autonomia inclusa in altri domini; i Tracked Capability Levels aggiungono granularità nell'aprile 2026.

### Sandbagging: una capacità specifica che complica tutti e tre

Il sandbagging (un modello che rende volutamente meno nelle valutazioni) è nelle Research Categories di OpenAI. La RSP v3.0 di Anthropic lo affronta tramite il divario del contesto di valutazione (Lezione 1). DeepMind lo affronta tramite il monitoraggio del deceptive alignment nell'FSF v3.

Se un modello fa sandbagging nelle valutazioni, le soglie di capacità di ogni framework sono sottostimate. Il framework funziona solo se la misurazione funziona. Per questo servono la misurazione esterna (Lezione 21, METR) e la valutazione avversariale, in aggiunta all'autovalutazione del laboratorio.

### L'abilità di leggere le policy

- Localizza: ogni capacità che ti interessa dovrebbe essere rintracciabile nella policy. Se non lo è, la policy non la copre.
- Classifica: è Tracked (fa scattare una mitigazione) o Research (tracciata ma senza innesco)? OpenAI lo nomina; Anthropic e DeepMind hanno equivalenti propri.
- Cadenza: la policy viene aggiornata secondo un calendario dichiarato o solo dopo eventi specifici? Una cadenza dichiarata è più forte.
- Indipendenza: la revisione esterna è obbligatoria o facoltativa? Anthropic collabora con Apollo e lo US AI Safety Institute; OpenAI con METR; DeepMind soprattutto con il SAG interno.

```figure
a5-tracked-vs-research
```

## Usalo

`code/main.py` implementa un piccolo strumento di diff di tabelle decisionali. Data una capacità (autonomia, deceptive alignment, automazione della R&D, aiuto cyber, ecc.), restituisce come ciascuna delle tre policy classifica la capacità e quali mitigazioni scattano. È un ausilio alla lettura, non uno strumento di policy.

## Mettilo in produzione

`outputs/skill-cross-policy-diff.md` produce un confronto tra policy per una capacità specifica, usando i tre framework come riferimento.

## Esercizi

1. Esegui `code/main.py`. Conferma che l'output dello strumento di diff corrisponda alle policy per almeno due capacità che puoi verificare sui documenti originali.

2. Leggi per intero l'OpenAI Preparedness Framework v2. Individua ogni Research Category. Per ciascuna, scrivi una frase sul perché sia in Research anziché in Tracked.

3. Leggi per intero l'FSF v3 di DeepMind, più l'aggiornamento di aprile 2026 sui Tracked Capability Levels. Individua i criteri di valutazione specifici del livello 1 di autonomia ML R&D. Come lo misureresti dall'esterno?

4. Il sandbagging è nelle Research Categories di OpenAI. Progetta una valutazione che costringa un modello che fa sandbagging a rivelare la sua reale capacità. Fai riferimento alla discussione sull'eval-context-gaming della Lezione 1.

5. Confronta le tre policy su una capacità specifica a tua scelta. Indica la classificazione di quale policy ritieni più rigorosa e di quale meno. Giustifica con il testo delle fonti.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Preparedness Framework | "La policy di scaling di OpenAI" | PF v2 (aprile 2025); categorie Tracked contro Research |
| Tracked Category | "Mitigazione obbligatoria" | Fa scattare Capabilities + Safeguards Report; revisione del SAG |
| Research Category | "Solo monitorata" | Tracciata ma senza mitigazione automatica; include Long-range Autonomy |
| Frontier Safety Framework | "La policy di scaling di DeepMind" | FSF v3 (set 2025) + Tracked Capability Levels (apr 2026) |
| CCL | "Critical Capability Level" | Soglia DeepMind per dominio (CBRN, Cyber, Harmful Manipulation, ML R&D) |
| ML R&D autonomy level 1 | "Automazione della R&D" | Automatizzare completamente la pipeline di R&D sull'IA a costo competitivo |
| Sandbagging | "Sottoprestazione strategica" | Il modello rende meno nelle valutazioni; nelle Research Categories di OpenAI |
| Instrumental reasoning | "Ragionamento mezzi-fini" | Ragionare su come raggiungere gli obiettivi; bersaglio del monitoraggio di DeepMind |

## Letture consigliate

- [OpenAI — Updating our Preparedness Framework](https://openai.com/index/updating-our-preparedness-framework/) — annuncio della v2.
- [OpenAI — Preparedness Framework v2 PDF](https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf) — documento completo.
- [DeepMind — Strengthening our Frontier Safety Framework](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/) — annuncio dell'FSF v3.
- [DeepMind — Updating the Frontier Safety Framework (April 2026)](https://deepmind.google/blog/updating-the-frontier-safety-framework/) — aggiunta dei Tracked Capability Levels.
- [Gemini 3 Pro FSF Report](https://storage.googleapis.com/deepmind-media/gemini/gemini_3_pro_fsf_report.pdf) — esempio di Risk Report in formato FSF.
