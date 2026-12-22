# STaR, V-STaR, Quiet-STaR: ragionamento autoappreso

> Il più piccolo ciclo di automiglioramento possibile sta dentro la motivazione (rationale). Un modello genera una catena di pensiero, tiene quelle che arrivano a risposte corrette e fa fine-tuning su di esse. Questo è STaR. V-STaR aggiunge un verificatore per selezionare meglio in fase di inferenza. Quiet-STaR spinge la motivazione fino a ogni singolo token. Tutti e tre funzionano. Nessuno è magico: il ciclo conserva qualsiasi scorciatoia che per caso abbia raggiunto la risposta giusta.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, bootstrap-loop simulator)
**Prerequisites:** Phase 13 · 01-03 (Reasoning and CoT), Phase 15 · 01 (long-horizon framing)
**Time:** ~60 minutes

## Il problema

Il modo più diretto per insegnare a un modello a ragionare è raccogliere tracce di ragionamento scritte da esseri umani. È costoso, lento e limitato dalla quantità di chain-of-thought di alta qualità che gli umani sono disposti a scrivere.

STaR (Self-Taught Reasoner, Zelikman et al., 2022) si chiede: e se il modello scrivesse da solo le proprie motivazioni e le valutasse confrontandole con risposte note? Il ciclo è:

1. Campiona una traccia di ragionamento più una risposta.
2. Se la risposta finale è corretta, tieni la traccia.
3. Fai fine-tuning sulle tracce tenute.
4. Ripeti.

Funziona. Sia GSM8K sia CommonsenseQA sono migliorati senza nuove annotazioni umane. Ma il ciclo ha un bias incorporato: ogni motivazione che ha prodotto la risposta giusta viene conservata, a prescindere dalla solidità del ragionamento. V-STaR (Hosseini et al., 2024) rimedia con un verificatore appreso; Quiet-STaR (Zelikman et al., 2024) generalizza l'idea a motivazioni interne per ogni token.

## Il concetto

### STaR: bootstrap su ciò che ha funzionato

Parti da un modello base con una debole capacità di ragionamento. Su ogni problema di addestramento, campiona una motivazione più una risposta. Se la risposta corrisponde all'etichetta, tieni la tripla (problema, motivazione, risposta). Fai fine-tuning del modello sull'insieme tenuto. Ripeti.

Una variante conta. Se il modello non riesce mai a risolvere un problema, il ciclo non può imparare da esso. STaR aggiunge la **razionalizzazione**: per i problemi che il modello sbaglia, inserisci la risposta corretta come suggerimento e ripeti il prompt perché il modello produca una motivazione che porti a quella risposta. Le motivazioni razionalizzate vengono aggiunte al set di addestramento.

Risultato nel paper originale (Zelikman et al., 2022): un modello base GPT-J è migliorato su GSM8K dal 5.8% al 10.7% con round ripetuti di STaR con razionalizzazione, circa 5 punti percentuali assoluti. Su CommonsenseQA, GPT-J 6B addestrato con STaR ha raggiunto il 72.5%, paragonabile a un GPT-3 175B con fine-tuning (~73%), un modello circa 30 volte più grande addestrato su motivazioni annotate a mano.

### V-STaR: addestrare un verificatore con DPO

STaR scarta le motivazioni errate. Hosseini et al. (2024) hanno osservato che anch'esse sono dati: ogni coppia (motivazione, "è corretta?") può addestrare un verificatore. Usano la Direct Preference Optimization su soluzioni corrette e non corrette per costruire un ranker. In fase di inferenza, campiona N motivazioni e scegli la prima del verificatore.

Miglioramento riportato: da +4 a +17 punti percentuali rispetto alle baseline di automiglioramento precedenti su GSM8K e MATH, con la maggior parte del guadagno dovuta all'uso del verificatore per la selezione in inferenza anziché per ulteriore fine-tuning del generatore.

### Quiet-STaR: motivazioni interne per token

Zelikman et al. (2024) si sono chiesti: e se il modello imparasse a generare una breve motivazione interna a ogni posizione di token, non solo tra problema e risposta? Quiet-STaR addestra un modello a emettere un "pensiero" nascosto prima di ogni token previsto, poi mescola la previsione consapevole del pensiero con la previsione di base tramite un peso appreso.

Risultato: Mistral 7B ha guadagnato miglioramenti zero-shot assoluti su GSM8K dal 5.9% al 10.9% e su CommonsenseQA dal 36.3% al 47.2% senza fine-tuning specifico per il compito. Il modello ha imparato "quando pensare": i token difficili ricevono motivazioni interne più lunghe, quelli facili quasi nessuna.

### Perché tutti e tre condividono un problema di sicurezza

Tutti e tre i metodi usano la risposta finale come segnale di gradiente. Una motivazione che raggiunge la risposta giusta con un ragionamento difettoso (sfruttando una scorciatoia, tirando a indovinare o usando uno schema che non generalizza) viene rinforzata positivamente. Sui problemi in-distribution la scorciatoia funziona. Sui problemi out-of-distribution si rompe in silenzio.

Il verificatore di V-STaR attenua il problema imparando a ordinare le motivazioni, ma è addestrato sullo stesso insieme di etichette. Può imparare a preferire un ragionamento sbagliato ben formattato a un'incertezza onesta. Il design più sicuro combina dati in stile STaR con (a) modelli di ricompensa supervisionati sul processo (che premiano i passi intermedi, non solo le risposte) e (b) una valutazione OOD tenuta da parte che rompa le scorciatoie semplici.

### Confronto

| Metodo | Segnale di addestramento | Costo di inferenza | Dati sprecati | Modalità di fallimento nota |
|---|---|---|---|---|
| STaR | tieni (motivazione, risposta) se corretta | 1x | scarta tutte le motivazioni errate | motivazioni-scorciatoia |
| STaR + razionalizzazione | quanto sopra + retry con suggerimento della risposta corretta | 1x | meno | le motivazioni razionalizzate possono essere inverosimili |
| V-STaR | STaR + verificatore DPO da entrambe le classi | Nx (best-of-N) | minimi | il verificatore può rinforzare un errore sicuro di sé |
| Quiet-STaR | motivazione per token + peso di mescolamento | 1.5-3x | minimi | gradiente comunque condizionato dalla risposta |

### Dove si colloca nello stack del 2026

STaR è vecchio. Ma lo schema riappare ovunque nel 2025-2026. L'RL su problemi matematici verificabili (DeepSeek-R1, Kimi-k1.5, o1) è il segnale di gradiente condizionato dalla risposta di STaR, su larga scala. I modelli di ricompensa sul processo (Lightman et al., 2023; "Let's verify step by step" di OpenAI) sono l'alternativa supervisionata sul processo. AlphaEvolve (lezione 3) è STaR per il codice, con un valutatore di programmi al posto di un'etichetta. La Darwin Godel Machine (lezione 4) è STaR per lo scaffolding stesso dell'agent.

Capire STaR fa quadrare tutto questo. È il ciclo di automiglioramento minimo funzionante.

```figure
reflection-loop
```

## Usalo

`code/main.py` esegue un ciclo STaR simulato su un compito aritmetico giocattolo. Puoi osservare:

- Come l'accuratezza sale nei round di bootstrap.
- Come si infiltrano le scorciatoie: il simulatore include una classe di motivazioni "pigre" che azzeccano la risposta il 40% delle volte ma generalizzano male. Guarda se STaR le conserva.
- Come un verificatore (in stile V-STaR) aiuta in inferenza ma non riesce a eliminare del tutto le scorciatoie introdotte durante l'addestramento.

## Mettilo in produzione

`outputs/skill-star-loop-reviewer.md` ti aiuta a controllare una pipeline di ragionamento autoappreso prima di addestrarla.

## Esercizi

1. Esegui il simulatore. Imposta la frequenza delle scorciatoie a zero, poi a 0.4. Di quanto diverge l'accuratezza finale tra le due esecuzioni, anche se entrambe superano il 90% sulla distribuzione di addestramento?

2. Aggiungi al simulatore un test OOD tenuto da parte. Estrai problemi da una distribuzione diversa e valuta il modello sottoposto a bootstrap sia sull'insieme in-distribution sia su quello OOD. Quantifica il divario.

3. Leggi la Sezione 3 del paper di Quiet-STaR (arXiv:2403.09629). Spiega il token "end-of-thought" e la testa del peso di mescolamento in tre frasi ciascuno.

4. Confronta il filtro keep-if-correct di STaR con un'alternativa supervisionata sul processo che premia ogni passo della motivazione in modo indipendente. Individua la differenza nel costo di etichettatura e la plausibile differenza di qualità.

5. Progetta una valutazione che intercetti le motivazioni-scorciatoia in un modello distribuito. Non deve essere perfetta: deve rompere le scorciatoie più semplici che un ciclo STaR rinforzerebbe.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| STaR | "Self-Taught Reasoner" | Fare fine-tuning su motivazioni generate dal modello che arrivano a risposte corrette; ripetere |
| Rationalization | "Retry con suggerimento" | Inserire la risposta corretta e ripetere il prompt per ottenere una motivazione sui problemi che il modello base sbaglia |
| V-STaR | "STaR con verificatore" | Addestrare con DPO un verificatore su motivazioni corrette e non corrette e usarlo per la selezione in inferenza |
| Quiet-STaR | "Motivazioni per token" | Generare pensieri nascosti a ogni posizione di token; mescolarli con la previsione di base |
| Answer-conditioned gradient | "Segnale basato sul risultato" | Il ciclo di addestramento premia le risposte finali, non i passi di ragionamento |
| Process reward model | "Verificatore a livello di passo" | Modello di ricompensa addestrato sulla correttezza per passo, non sul risultato; contrasta con STaR |
| Shortcut rationale | "Risposta giusta, ragionamento sbagliato" | Una motivazione che raggiunge l'etichetta con uno schema che non generalizza; STaR le conserva |

## Letture consigliate

- [Zelikman et al. (2022). STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465) — il paper originale.
- [Hosseini et al. (2024). V-STaR: Training Verifiers for Self-Taught Reasoners](https://arxiv.org/abs/2402.06457) — aggiunge un verificatore DPO per la selezione in inferenza.
- [Zelikman et al. (2024). Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking](https://arxiv.org/abs/2403.09629) — motivazioni interne per token.
- [Lightman et al. (2023). Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) — modelli di ricompensa sul processo, il segnale di gradiente alternativo.
- [DeepSeek-R1 paper (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) — RL su compiti verificabili, STaR scalato all'addestramento di frontiera.
