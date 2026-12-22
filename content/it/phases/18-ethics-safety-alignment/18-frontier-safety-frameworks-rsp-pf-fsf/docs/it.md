# Framework di sicurezza di frontiera: RSP, PF, FSF

> Tre framework dei principali laboratori definiscono la governance di settore delle capacità di frontiera nel 2026. La Responsible Scaling Policy v3.0 di Anthropic (febbraio 2026) introduce livelli di sicurezza AI a più gradini (ASL-1 fino ad ASL-5+), modellati sui livelli di biosicurezza, con ASL-3 attivato a maggio 2025 per i modelli rilevanti per CBRN. Il Preparedness Framework v2 di OpenAI (aprile 2025) definisce cinque criteri per le capacità tracciate e separa i Capabilities Report dai Safeguards Report. Il Frontier Safety Framework v3.0 di DeepMind (settembre 2025) introduce i Critical Capability Level, tra cui un nuovo CCL Harmful Manipulation. Tutti e tre includono ora clausole di adeguamento ai concorrenti, che permettono di rinviare se laboratori pari rilasciano modelli senza salvaguardie comparabili. L'allineamento tra laboratori resta strutturale, non terminologico: "Capability Thresholds", "High Capability thresholds" e "Critical Capability Levels" indicano costrutti analoghi.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 18 · 17 (WMDP), Phase 18 · 07-09 (deception failures)
**Time:** ~75 minutes

## Obiettivi di apprendimento

- Descrivere la struttura dei livelli ASL di Anthropic e che cosa ha attivato ASL-3.
- Nominare i cinque criteri del Preparedness Framework v2 di OpenAI per le capacità tracciate.
- Descrivere la struttura dei Critical Capability Level di DeepMind e il CCL Harmful Manipulation.
- Spiegare le clausole di adeguamento ai concorrenti e perché contano per le dinamiche di corsa.
- Definire un safety case e descrivere la struttura a tre pilastri (monitoraggio, illeggibilità, incapacità).

## Il problema

Le lezioni 7-17 stabiliscono che l'inganno è possibile, che esistono capacità a duplice uso e che la valutazione ha dei limiti. Un laboratorio con un modello di frontiera ha bisogno di una struttura di governance interna che:
- Definisca le soglie oltre le quali servono nuove salvaguardie.
- Definisca le valutazioni richieste prima di scalare.
- Descriva che aspetto ha un safety case.
- Gestisca il problema della dinamica di corsa (se i concorrenti rilasciano senza salvaguardie, che cosa fai?).

I tre framework 2025-2026 sono lo stato dell'arte: imperfetti, in evoluzione e abbastanza allineati tra i laboratori, tanto che la questione di governance è ormai se i framework siano adeguati, non se esistano.

## Il concetto

### Responsible Scaling Policy v3.0 di Anthropic (febbraio 2026)

Struttura ASL:
- ASL-1: non è un modello di frontiera (assorbito dalla baseline più debole della frontiera).
- ASL-2: baseline attuale della frontiera; rilasciato con le salvaguardie usuali.
- ASL-3: rischio di uso improprio catastrofico sostanzialmente più alto; capacità rilevanti per CBRN. Attivato a maggio 2025.
- ASL-4: soglia di attraversamento AI R&D-2; modelli in grado di automatizzare la ricerca AI di livello junior.
- ASL-5+: AI R&D avanzata; modelli che accelerano in modo drammatico lo scaling effettivo.

Novità della v3.0:
- Frontier Safety Roadmap (pubbliche in forma redatta).
- Risk Report (trimestrali, alcuni rivisti da terzi).
- L'AI R&D è disaggregata in AI R&D-2 e AI R&D-4.
- Una volta superato AI R&D-4, serve un safety case affermativo che identifichi i rischi di disallineamento dei modelli che perseguono obiettivi disallineati.

### Preparedness Framework v2 di OpenAI (15 aprile 2025)

Cinque criteri per le capacità tracciate:
- **Plausible (plausibile).** Esiste un modello di minaccia ragionevole.
- **Measurable (misurabile).** È possibile una valutazione empirica.
- **Severe (grave).** Il danno è grande.
- **Net-new (davvero nuovo).** Non è un rischio preesistente su scala maggiore.
- **Instantaneous-or-irremediable (istantaneo o irrimediabile).** Il danno avviene in fretta o non si può annullare.

Le capacità che soddisfano tutti e cinque vengono tracciate. Le altre no.

Altra struttura del PF v2:
- I Capabilities Report (che cosa sa fare il modello) sono separati dai Safeguards Report (quali controlli esistono).
- Revisioni del Safety Advisory Group.
- La leadership approva; il Safety & Security Committee del Board supervisiona.
- "Clausola di adeguamento": OpenAI può ridurre i requisiti se un altro laboratorio rilascia senza salvaguardie comparabili.

### Frontier Safety Framework v3.0 di DeepMind (settembre 2025)

Critical Capability Level (CCL) per dominio:
- Bioweapon Uplift
- Cyber Uplift
- ML R&D Acceleration
- Harmful Manipulation (novità della v3.0): modelli in grado di cambiare in modo sostanziale convinzioni o comportamento in contesti ad alta posta.

La v2.0 (febbraio 2025) aveva aggiunto una sezione sul Deceptive Alignment e livelli di sicurezza più alti per i CCL di ML R&D.

### Allineamento tra laboratori

- "Capability Thresholds" di Anthropic.
- "Critical Capability Levels" di DeepMind.
- "High Capability thresholds" di OpenAI.

Non esiste una terminologia standard di settore. Sono allineati nella struttura: ciascuno dei tre framework definisce soglie di capacità a livelli con criteri di valutazione pubblicati. Tutti e tre includono clausole di adeguamento ai concorrenti (dal 2025 in poi).

### Safety case

Un safety case è un argomento scritto secondo cui un deployment è accettabilmente sicuro sotto ipotesi di caso peggiore. La struttura standard punta a tre pilastri:

- **Monitoraggio.** Possiamo rilevare un comportamento scorretto se avviene?
- **Illeggibilità.** Il modello manca della capacità di eseguire un piano coerente per causare danno?
- **Incapacità.** Il modello manca della capacità di causare il danno in questione?

Safety case diversi puntano a pilastri diversi. Per un caso ASL-3 CBRN, l'incapacità (tramite unlearning) è l'obiettivo primario. Per il deceptive alignment, gli obiettivi sono monitoraggio e illeggibilità. Per l'uplift cyber, sono rilevanti tutti e tre.

### Il problema della dinamica di corsa

Le clausole di adeguamento ai concorrenti sono controverse. I critici sostengono che creino una corsa al ribasso: se tutti e tre i laboratori riducono i requisiti quando un concorrente defeziona, l'equilibrio si sposta verso la defezione. I difensori sostengono che l'alternativa (salvaguardie unilaterali) produca esiti peggiori se il laboratorio che defeziona è meno attento alla sicurezza.

UK AISI, US CAISSI (già CAISI) ed EU AI Office (Lezione 24) sono le controparti di governance esterne. I framework dei laboratori sono volontari; i framework normativi sono in via di definizione.

### Dove si colloca nella Phase 18

Le lezioni 17-18 sono lo strato di misurazione e governance sopra le analisi di inganno e red teaming. Le lezioni 19-24 trattano benessere, bias, privacy, watermarking e struttura normativa. La Lezione 28 mappa l'ecosistema di ricerca (MATS, Redwood, Apollo, METR) che rende operative le valutazioni.

```figure
al-asl-ladder
```

## Usalo

Nessun codice per questa lezione. Leggi le tre fonti primarie: RSP v3.0, PF v2, FSF v3.0. Mappa la struttura dei livelli di ciascun laboratorio sulle altre e individua una soglia che ogni laboratorio definisce e gli altri no.

## Mettilo in produzione

Questa lezione produce `outputs/skill-framework-diff.md`. Dato un framework di sicurezza o una nota di rilascio, ne confronta le definizioni delle soglie, le valutazioni richieste e la struttura del safety case con RSP v3.0, PF v2, FSF v3.0 e segnala le lacune tra laboratori.

## Esercizi

1. Leggi RSP v3.0, PF v2 e FSF v3.0. Compila una tabella con la soglia CBRN di ciascun laboratorio, la soglia AI R&D di ciascuno e la valutazione pre-deployment richiesta da ciascuno.

2. La clausola di adeguamento ai concorrenti è presente in tutti e tre i framework (2025+). Scrivi un paragrafo a favore e uno contro. Individua l'ipotesi da cui dipende ciascuna posizione.

3. Progetta un safety case per un modello che supera la soglia AI R&D-4 di Anthropic. Nomina le evidenze richieste da ciascuno dei tre pilastri (monitoraggio, illeggibilità, incapacità).

4. L'FSF v3.0 di DeepMind introduce un CCL Harmful Manipulation. Proponi tre misurazioni empiriche che indicherebbero che un modello ha superato questa soglia.

5. Leggi "Common Elements of Frontier AI Safety Policies" (2025) di METR. Nomina le tre convergenze più forti tra laboratori e le due divergenze maggiori.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| RSP | "il framework di Anthropic" | Responsible Scaling Policy; livelli ASL; v3.0 febbraio 2026 |
| PF | "il framework di OpenAI" | Preparedness Framework; cinque criteri; v2 aprile 2025 |
| FSF | "il framework di DeepMind" | Frontier Safety Framework; CCL; v3.0 settembre 2025 |
| ASL-3 | "analogo al livello di biosicurezza 3" | Livello di Anthropic per capacità rilevanti per CBRN; attivato a maggio 2025 |
| CCL | "critical capability level" | Costrutto di soglia di DeepMind; per dominio |
| Safety case | "l'argomento formale" | Argomento scritto secondo cui il deployment è accettabilmente sicuro sotto ipotesi di caso peggiore U |
| Clausola di adeguamento | "concessione per la defezione dei concorrenti" | Disposizione del framework per ridurre i requisiti se i concorrenti rilasciano senza salvaguardie comparabili |

## Letture consigliate

- [Anthropic — Responsible Scaling Policy v3.0 (February 2026)](https://www.anthropic.com/responsible-scaling-policy) — livelli ASL, roadmap, disaggregazione dell'AI R&D
- [OpenAI — Updating the Preparedness Framework (April 15, 2025)](https://openai.com/index/updating-our-preparedness-framework/) — cinque criteri, clausola di adeguamento
- [DeepMind — Strengthening our Frontier Safety Framework (September 2025)](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/) — CCL v3.0, Harmful Manipulation
- [METR — Common Elements of Frontier AI Safety Policies (2025)](https://metr.org/blog/2025-03-26-common-elements-of-frontier-ai-safety-policies/) — confronto tra laboratori
