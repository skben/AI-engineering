# Differential privacy per gli LLM

> DP-SGD resta lo standard: gli aggiornamenti del gradiente con rumore iniettato forniscono garanzie formali (epsilon, delta). L'overhead in calcolo, memoria e utilità è sostanziale; il fine-tuning DP efficiente nei parametri (LoRA + DP-SGD) è la configurazione comune del 2025 (ACM 2025). Due insiemi di evidenze in tensione: la membership inference basata su canary (Duan et al., 2024) riporta un successo limitato contro i modelli linguistici; l'estrazione dei dati di addestramento (Carlini et al., 2021; Nasr et al., 2025) recupera una memorizzazione verbatim sostanziale. Risoluzione (arXiv:2503.06808, marzo 2025): la differenza sta in ciò che si misura, cioè canary inseriti contro i dati "più estraibili". Nuovi design di canary permettono una MIA basata sulla loss senza shadow model e producono il primo audit DP non banale di un LLM addestrato su dati reali con garanzie DP realistiche. Alternative: PMixED (arXiv:2403.15638), predizione privata al momento dell'inferenza tramite mixture of experts sulle distribuzioni del token successivo; generazione di dati sintetici DP (Google Research 2024). Attacco emergente: Differential Privacy Reversal via LLM Feedback, cioè la fuga di informazioni dai punteggi di confidenza.

**Type:** Build
**Languages:** Python, TypeScript (stdlib, DP-SGD noise-injection and ε-δ accountant demonstration)
**Prerequisites:** Phase 01 · 09 (information theory), Phase 10 · 01 (large-model training)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Definire la differential privacy (epsilon, delta) e enunciare la ricetta di DP-SGD.
- Spiegare la tensione 2024-2025: la MIA con canary e l'estrazione dei dati di addestramento danno quadri diversi.
- Descrivere PMixED e perché la predizione privata al momento dell'inferenza è un'alternativa all'addestramento DP.
- Descrivere l'attacco Differential Privacy Reversal via LLM Feedback.

## Il problema

Gli LLM memorizzano. Carlini et al. 2021 hanno mostrato che i modelli linguistici in produzione riproducono su richiesta testo di addestramento verbatim. La DP è la difesa formale: addestrare in modo che l'output sia dimostrabilmente insensibile a qualsiasi singolo esempio di addestramento. Le evidenze 2024-2025 mostrano che DP-SGD è necessario, ma i valori di ε in uso potrebbero non corrispondere al modello di minaccia.

## Il concetto

### Differential privacy (ε, δ)

Un algoritmo randomizzato $M$ è $(\varepsilon, \delta)$-DP se per due dataset qualsiasi che differiscono in un esempio e per qualsiasi evento $S$:

```math
P(M(D) \in S) \le e^{\varepsilon} \cdot P(M(D') \in S) + \delta.
```

Interpretazione: la distribuzione dell'output è abbastanza vicina (parametrizzata da ε) da impedire di inferire in modo affidabile il contributo di un singolo individuo, tranne con probabilità δ.

### DP-SGD

Abadi et al. 2016. La ricetta standard:
1. Campiona un mini-batch.
2. Calcola i gradienti per esempio.
3. Applica il clipping di ogni gradiente per esempio a una soglia C.
4. Somma i gradienti clippati e aggiungi rumore gaussiano con deviazione standard $\sigma \cdot C$.
5. Usa la somma rumorosa per aggiornare i parametri.

Il costo di privacy è tracciato da un accountant (Moments Accountant, accountant Rényi DP). I valori di ε riportati nella letteratura sugli LLM variano molto in base al modello di minaccia, alla sensibilità dei dati e all'obiettivo di utilità; non esiste un ε predefinito universalmente "sicuro". Gli esempi pubblicati coprono grosso modo ε ≈ 1–10 in alcuni contesti di addestramento di LLM, ma sono illustrativi, non predefiniti raccomandati. Un ε più basso richiede in genere più rumore e può aumentare la perdita di utilità.

### LoRA + DP-SGD

Un DP-SGD completo su un modello di frontiera è proibitivo. LoRA (Hu et al. 2022) limita gli aggiornamenti del gradiente a un piccolo adapter, riducendo la memoria per i gradienti per esempio. LoRA + DP-SGD è la configurazione comune del 2025. Le garanzie DP si applicano all'adapter; il modello base resta fisso.

### La tensione 2024-2025

Due filoni di evidenza:

- **MIA con canary (Duan et al. 2024).** Inserisci canary unici nei dati di addestramento, misura se un attaccante di membership inference riesce a identificarli. Riporta un successo limitato sui modelli linguistici. Suggerisce che la MIA sia difficile.
- **Estrazione dei dati di addestramento (Carlini 2021, Nasr et al. 2025).** Dai al modello un prefisso; misura se recupera testo verbatim dall'addestramento. Riporta una memorizzazione sostanziale. Suggerisce che la MIA sia facile nel senso rilevante.

Risoluzione di marzo 2025 (arXiv:2503.06808): i due misurano cose diverse. La MIA chiede "l'esempio e è in D?" sui canary inseriti. L'estrazione chiede "che cosa posso recuperare di D?". Per la privacy conta l'esempio "più estraibile"; i canary lo sottostimano perché non sono ottimizzati per essere estraibili.

Nuovi design di canary. MIA basata sulla loss senza shadow model. Primo audit DP non banale di un LLM su dati reali con garanzie DP realistiche.

### Alternative all'addestramento DP

- **PMixED (arXiv:2403.15638).** Predizione privata al momento dell'inferenza. Mixture of experts sulle distribuzioni del token successivo; ogni esperto vede una porzione dei dati di addestramento; l'aggregazione aggiunge rumore per la DP. Evita del tutto l'addestramento DP.
- **Generazione di dati sintetici DP (Google Research 2024).** Fine-tuning LoRA con DP-SGD, campionamento di dati sintetici, addestramento di un classificatore downstream sui dati sintetici.

Entrambe aggirano il costo di utilità dell'addestramento DP completo, al prezzo di un modello di minaccia diverso.

### Differential Privacy Reversal via LLM Feedback

Attacco emergente del 2025. Usa i punteggi di confidenza di un modello addestrato con DP come oracolo per re-identificare gli individui. Anche quando gli output non rivelano nulla, le distribuzioni di confidenza possono farlo.

La difesa: non esporre le confidenze, oppure troncarle o quantizzarle prima dell'esposizione. È un requisito aggiuntivo oltre all'addestramento (ε, δ)-DP.

### Dove si colloca nella Phase 18

Le lezioni 20-21 sono bias ed equità. La Lezione 22 è privacy. La Lezione 23 è provenienza tramite watermarking. La Lezione 27 tratta lo strato normativo della provenienza dei dati.

```figure
an-dp-clip-noise
```

## Usalo

`code/main.py` simula DP-SGD su un dataset giocattolo di classificazione binaria. Puoi variare il moltiplicatore di rumore σ e la norma di clipping C e tracciare il budget (ε, δ) e il costo in accuratezza. Un "attacco con canary" inserisce un esempio di addestramento unico e misura se un test sulla log-loss riesce a rilevarlo prima e dopo la DP.

## Mettilo in produzione

Questa lezione produce `outputs/skill-dp-audit.md`. Data un'affermazione DP su un deployment di modello linguistico, ne verifica: i valori (ε, δ), l'accountant usato, il protocollo di valutazione MIA e se i vettori di esposizione delle confidenze sono stati valutati.

## Esercizi

1. Esegui `code/main.py`. Varia $\sigma \in \lbrace 0.5, 1.0, 2.0 \rbrace$ e riporta il compromesso (ε, δ)-accuratezza. Individua il punto in cui l'utilità collassa.

2. Implementa un inserimento di canary e un test sulla log-loss. Misura il tasso di rilevamento prima e dopo DP-SGD con $\sigma = 1.0$.

3. Leggi Nasr et al. 2025 sull'estrazione dei dati di addestramento. Perché il successo dell'estrazione non collassa con ε moderato? Che cosa implica questo sulla MIA come valutazione?

4. Progetta un deployment che usa PMixED (arXiv:2403.15638) e opera interamente al momento dell'inferenza. Quale modello di minaccia affronta PMixED che DP-SGD non affronta?

5. Abbozza l'attacco DP Reversal via LLM Feedback. Progetta una contromisura che limiti la fuga di informazioni dai punteggi di confidenza e stima il suo costo di deployment.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| DP | "differential privacy (ε, δ)" | Privacy formale: la distribuzione dell'output resta vicina al cambiare un dataset adiacente |
| DP-SGD | "SGD con rumore iniettato" | Clipping del gradiente + aggiunta di rumore gaussiano; addestramento DP standard |
| LoRA + DP-SGD | "fine-tune privato efficiente" | DP-SGD su adapter a basso rango; configurazione standard del 2025 |
| MIA | "membership inference" | Attacco che determina se un esempio era nei dati di addestramento |
| Canary | "esempio-watermark inserito" | Esempio di addestramento unico usato per misurare la fuga DP |
| PMixED | "mixture di inferenza privata" | DP al momento dell'inferenza tramite mixture of experts sulle distribuzioni del token successivo |
| DP Reversal | "attacco di fuga di confidenza" | Attacco che usa la confidenza di un modello come oracolo per la re-identificazione |

## Letture consigliate

- [Abadi et al. — DP-SGD (arXiv:1607.00133)](https://arxiv.org/abs/1607.00133) — l'algoritmo standard di addestramento DP
- [Carlini et al. — Extracting Training Data (arXiv:2012.07805)](https://arxiv.org/abs/2012.07805) — il paper canonico sull'estrazione
- [Duan et al. — Canary MIA on LLMs (arXiv:2402.07841, 2024)](https://arxiv.org/abs/2402.07841) — MIA con successo limitato
- [Kowalczyk et al. — Auditing DP for LLMs (arXiv:2503.06808, March 2025)](https://arxiv.org/abs/2503.06808) — risoluzione della tensione
- [PMixED (arXiv:2403.15638)](https://arxiv.org/abs/2403.15638) — predizione privata al momento dell'inferenza
