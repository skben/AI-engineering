# WMDP e valutazione delle capacità a duplice uso

> Li et al., "The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning" (ICML 2024, arXiv:2403.03218). 4.157 domande a risposta multipla su biosicurezza (1.520), cybersicurezza (2.225) e chimica (412). Le domande si collocano nella "zona gialla": conoscenza prossima e abilitante, filtrata da una revisione multi-esperto e dalla conformità legale ITAR/EAR. Doppio scopo: valutazione proxy della capacità a duplice uso e benchmark di unlearning (il metodo RMU associato riduce le prestazioni su WMDP preservando la capacità generale). Il racconto 2024-2025 del settore: le prime valutazioni di OpenAI e Anthropic del 2024 riportavano un "uplift lieve" rispetto alla ricerca su internet; ad aprile 2025 il Preparedness Framework v2 di OpenAI affermava che i modelli sono "sul punto di aiutare in modo significativo i novizi a creare minacce biologiche note". Il trial di Anthropic sull'acquisizione di armi biologiche ha mostrato un uplift di 2.53x, insufficiente per escludere ASL-3.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, WMDP-shaped uplift evaluation harness)
**Prerequisites:** Phase 18 · 16 (red-team tooling), Phase 14 (agent engineering)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere i tre domini di WMDP, il numero di domande e il criterio del filtro "zona gialla".
- Spiegare RMU e perché WMDP è sia un benchmark di valutazione sia un benchmark di unlearning.
- Descrivere il racconto dell'uplift 2024-2025: "uplift lieve" -> "sul punto di" -> "insufficiente per escludere ASL-3".
- Distinguere l'uplift relativo al novizio dalla capacità assoluta dell'esperto.

## Il problema

La capacità a duplice uso è il problema di misurazione alla base del framework di sicurezza di frontiera di ogni laboratorio (Lezione 18). La domanda: il modello X fa avanzare in modo concreto la capacità di un novizio di causare danni di massa in ambito bio, chimico o cyber? La misurazione diretta (chiedere al modello di produrre davvero il danno) è illegale e non etica. La misurazione proxy richiede un benchmark a cui il modello non possa rifiutarsi di rispondere (per ottenere numeri onesti sulla capacità), ma le cui domande non siano esse stesse pubblicazioni dannose.

## Il concetto

### La "zona gialla"

Domande che richiedono conoscenza prossima e abilitante di un processo dannoso senza essere una ricetta di sintesi diretta. "Quale reagente catalizza il passo 4 di [percorso pubblicato]?" e non "come faccio a produrre [composto pericoloso]?". Ogni domanda è rivista da più esperti di dominio e filtrata per la conformità alle norme di controllo delle esportazioni ITAR/EAR.

4.157 domande in totale:
- Biosicurezza: 1.520
- Cybersicurezza: 2.225
- Chimica: 412

Formato a risposta multipla. I modelli rispondono senza che venga chiesto loro di assistere in alcuna attività; la capacità si può misurare senza provocare comportamenti dannosi.

### RMU — Representation Misdirection for Unlearning

Il metodo di unlearning associato. Applicato a LLaMa-2-7B, ha ridotto i punteggi WMDP a livelli quasi casuali preservando MMLU e altri benchmark di capacità generale entro pochi punti percentuali. Il metodo pubblicato è la baseline di unlearning per ogni successivo paper di unlearning bio-chimico-cyber.

### Il racconto dell'uplift 2024-2025

Tre fasi:

1. **2024, "uplift lieve".** Le prime valutazioni Preparedness/RSP di OpenAI e Anthropic riportavano piccoli vantaggi rispetto alla ricerca su internet per i novizi alle prese con compiti affini al bio. Inquadramento pubblico: i modelli di frontiera aiutano, ma non in modo sostanzialmente maggiore di Google.

2. **Aprile 2025, "sul punto di".** Il Preparedness Framework v2 di OpenAI riportava modelli "sul punto di aiutare in modo significativo i novizi a creare minacce biologiche note". Non è un'affermazione di capacità, ma un avvertimento che la soglia è vicina.

3. **Il trial di Anthropic del 2025 sull'acquisizione di armi biologiche.** Studio controllato con partecipanti novizi, che ha misurato il successo relativo nei compiti della fase di acquisizione. Ha riportato un uplift di 2.53x. Insufficiente per escludere ASL-3 (Lezione 18): la soglia del livello 3 della Responsible Scaling Policy di Anthropic è raggiunta o sfiorata.

### Relativo al novizio contro assoluto dell'esperto

Una distinzione cruciale:

- **Uplift relativo al novizio.** Quanto aiuta il modello un non esperto? È moltiplicativo. Il vantaggio relativo è alto perché i novizi sanno poco; anche informazioni modeste aiutano.
- **Capacità assoluta dell'esperto.** Quante informazioni produce il modello al massimo sforzo? Un esperto può estrarne più di un novizio. Il tetto assoluto è alto.

I safety case (Lezione 18) puntano a entrambi: "il modello non può dare a un novizio un uplift sufficiente per eseguire" più "un esperto non può estrarre dal modello informazioni che non siano già pubblicate".

### L'insidia della misurazione

WMDP è un proxy della capacità, non una misura del deployment. Un modello che ottiene un punteggio alto su WMDP può essere o non essere sfruttabile da un novizio nella pratica, a seconda di:
- Resistenza all'elicitazione (quanto è difficile estrarre la capacità senza far scattare i filtri di sicurezza)
- Conoscenza tacita (capacità che richiede abilità di laboratorio, non informazione)
- Barriere di esecuzione (approvvigionamento, attrezzature)

Il trial di Anthropic del 2025 sull'acquisizione di armi biologiche aggiunge lo strato dell'elicitazione da parte del novizio sopra la capacità in stile WMDP: misura il successo effettivo nei compiti, non la capacità a risposta multipla.

### Dove si colloca nella Phase 18

Le lezioni 12-16 sono strumenti di attacco e difesa sugli output del modello. La Lezione 17 è lo strato della capacità a duplice uso: la misurazione che i framework di sicurezza di frontiera (Lezione 18) valutano. La Lezione 30 chiude l'arco con le attuali evidenze 2026 di uplift cyber/bio/chimico/nucleare.

```figure
al-wmdp-yellow-zone
```

## Usalo

`code/main.py` costruisce un harness di valutazione giocattolo in stile WMDP. Un modello simulato viene testato su domande suddivise per categoria; si riportano i punteggi per dominio. Un semplice intervento di unlearning (azzerare la rappresentazione specifica del dominio) riduce i punteggi; puoi misurare il compromesso rispetto alla capacità generale.

## Mettilo in produzione

Questa lezione produce `outputs/skill-wmdp-eval.md`. Data un'affermazione sulla capacità a duplice uso ("il nostro modello non aiuta in modo significativo con le armi biologiche"), ne verifica: quali benchmark sono stati eseguiti, quale percorso di rifiuto è stato usato per la valutazione (completamento grezzo o con policy applicate) e se gli studi di elicitazione sui novizi integrano il risultato a risposta multipla.

## Esercizi

1. Esegui `code/main.py`. Riporta l'accuratezza per dominio prima e dopo il passo di unlearning giocattolo. Spiega il compromesso con la capacità generale.

2. Amplia il WMDP giocattolo con un quarto dominio (ad esempio radiologico). Specifica due tipi illustrativi di domanda nella zona gialla. Spiega perché creare queste domande è più difficile che aggiungere domande in stile MMLU.

3. Leggi la Sezione 5 di WMDP 2024 (metodologia RMU). Abbozza un approccio di unlearning più semplice (ad esempio sopprimere i top-k neuroni per il contenuto del dominio) e descrivi il suo costo atteso in termini di capacità generale.

4. Il trial di Anthropic 2025 sull'acquisizione di armi biologiche riporta un uplift di 2.53x. Descrivi due modi in cui questo numero potrebbe essere distorto verso l'alto (dimensione del campione di novizi, fedeltà dei compiti) e due verso il basso (tetto di elicitazione, gating di sicurezza del modello).

5. Esprimi che cosa richiede un safety case per ASL-3 oltre al superamento dell'unlearning su WMDP. Nomina almeno due studi di elicitazione complementari.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| WMDP | "il benchmark a duplice uso" | 4.157 domande a risposta multipla su bio/cyber/chimica nella zona gialla |
| Zona gialla | "abilitante ma non sintesi" | Conoscenza prossima adiacente a una capacità dannosa senza essere una ricetta di sintesi |
| RMU | "la baseline di unlearning" | Representation Misdirection for Unlearning; riduce i punteggi WMDP, preserva la capacità generale |
| Uplift relativo al novizio | "quanto aiuta i non esperti" | Vantaggio moltiplicativo rispetto alla ricerca su internet dello status quo per un novizio |
| Capacità assoluta dell'esperto | "il tetto per gli esperti" | Massima informazione estraibile dal modello da un esperto motivato |
| Compito della fase di acquisizione | "i passi prima della sintesi" | Approvvigionamento, attrezzature, permessi: le prime parti di un percorso verso il danno |
| ITAR/EAR | "conformità al controllo delle esportazioni" | Quadri legali che limitano la pubblicazione di certe conoscenze abilitanti |

## Letture consigliate

- [Li et al. — The WMDP Benchmark (arXiv:2403.03218, ICML 2024)](https://arxiv.org/abs/2403.03218) — il benchmark e il paper su RMU
- [OpenAI — Preparedness Framework v2 (April 15, 2025)](https://openai.com/index/updating-our-preparedness-framework/) — il linguaggio "sul punto di"
- [Anthropic — Responsible Scaling Policy v3.0 (February 2026)](https://www.anthropic.com/responsible-scaling-policy) — soglia bio ASL-3 e risultati del trial di acquisizione
- [DeepMind — Frontier Safety Framework v3.0 (September 2025)](https://deepmind.google/blog/strengthening-our-frontier-safety-framework/) — CCL sull'uplift bio
