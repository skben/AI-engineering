# AI Scientist v2: ricerca autonoma a livello di workshop

> AI Scientist v2 di Sakana (Yamada et al., arXiv:2504.08066) esegue l'intero ciclo di ricerca: ipotesi, codice, esperimenti, figure, stesura, sottomissione. È il primo sistema il cui paper generato ha superato la peer review a un workshop di ICLR 2025. Una valutazione indipendente (Beel et al.) ha rilevato che il 42% degli esperimenti falliva per errori di codice e che la revisione della letteratura etichettava spesso come nuovi concetti già consolidati. La documentazione di Sakana stessa avverte che il codebase esegue codice scritto da un LLM e raccomanda l'isolamento con Docker. Entrambe le metà di questo quadro sono il punto.

**Type:** Learn
**Languages:** Python, TypeScript (stdlib, research-loop state-machine toy)
**Prerequisites:** Phase 15 · 03 (AlphaEvolve), Phase 15 · 04 (DGM)
**Time:** ~60 minutes

## Il problema

La ricerca è un compito aperto. A differenza della ricerca algoritmica di AlphaEvolve o dell'automodifica limitata da benchmark di DGM, un risultato di ricerca non ha un criterio di correttezza verificabile da una macchina. Un paper è giudicato da revisori, non da unit test. Questo rende il ciclo più difficile da chiudere, e più prezioso se chiuso, perché la ricerca è il luogo in cui vive il progresso cumulativo.

AI Scientist v1 (Sakana, 2024) chiudeva il ciclo partendo da template scritti da umani. L'LLM riempiva gli esperimenti dentro uno scaffolding fisso. AI Scientist v2 (Yamada et al., 2025) elimina il requisito del template usando una ricerca ad albero agentica con un ciclo di critica da parte di un modello visione-linguaggio. Il sistema genera idee, implementa esperimenti, produce figure, scrive un paper e itera sul feedback dei revisori.

Verdetto della peer review: un paper generato da v2 è stato accettato a un workshop di ICLR 2025 (con dichiarazione). Verdetto della valutazione indipendente: il sistema è lontano dall'essere affidabile. Entrambe le cose sono vere.

## Il concetto

### L'architettura

1. **Generazione di idee.** L'LLM propone idee di ricerca condizionate a un argomento e alla letteratura precedente. v1 usava template; v2 usa una ricerca agentica su uno spazio di ipotesi.
2. **Verifica di novità.** Un passo di recupero della letteratura controlla se l'idea è già stata pubblicata. È il passo in cui la valutazione di Beel et al. ha trovato l'etichettatura errata: metodi consolidati classificati spesso come nuovi.
3. **Piano sperimentale.** L'agent abbozza un protocollo sperimentale e scrive il codice.
4. **Esecuzione.** Il codice gira in una sandbox. I fallimenti vengono reimmessi in un ciclo di retry. Nelle misurazioni di Beel et al., il 42% degli esperimenti falliva per errori di codice in questa fase.
5. **Generazione delle figure.** Un modello visione-linguaggio legge le figure generate e le riscrive per renderle più chiare. È stata la principale aggiunta tecnica di v2.
6. **Stesura.** L'LLM redige un paper, iterando con un revisore interno.
7. **Facoltativo: sottomissione.** Il paper viene sottoposto a una sede.

### Cosa significa il risultato dell'accettazione al workshop

Un paper generato da v2 ha superato la peer review a un workshop di ICLR 2025. Gli autori hanno dichiarato al comitato di programma l'origine del paper. L'accettazione è un dato; non è una licenza per affermare che il sistema "fa ricerca".

Contesto importante: i paper per workshop sono una soglia più bassa rispetto a quelli della conferenza principale. La peer review è rumorosa; una piccola frazione delle sottomissioni viene accettata in un dato giorno. Un successo è una prova di concetto, non un'affermazione di affidabilità. Il paper su Nature del 2026 documenta il ciclo end-to-end ed è stato a sua volta co-firmato da ricercatori umani; non significa che "il sistema ha scritto un paper per Nature".

### Cosa ha rilevato la valutazione indipendente

Beel et al. (arXiv:2502.14297) hanno condotto una valutazione esterna. Risultati principali:

- **Fallimenti negli esperimenti.** Il 42% degli esperimenti falliva per errori di codice (import errati, incongruenze di forma, variabili non definite). Il ciclo di retry ne intercettava alcuni, non tutti.
- **Etichettatura errata della novità.** Il passo di recupero della letteratura segnalava spesso come nuovi concetti consolidati. È l'equivalente in ricerca dell'allucinazione.
- **Divario nella qualità di presentazione.** La critica delle figure da parte del modello visione-linguaggio produceva immagini di livello da pubblicazione, mascherando le debolezze sperimentali di fondo.

L'ultimo risultato è quello importante per questa fase. Un sistema che produce output convincenti senza fare una ricerca convincente è più pericoloso, non più sicuro, di uno che fallisce in modo evidente. La valutazione deve arrivare alle affermazioni di fondo, non fermarsi alla figura.

### Il rischio di fuga dalla sandbox

Il README del repository di Sakana avverte:

> Due to the nature of this software, which executes LLM-generated code, we cannot guarantee safety. There are risks of dangerous packages, uncontrolled web access, and spawning of unintended processes. Use at your own risk and consider Docker isolation.

(In sintesi: il software esegue codice generato da un LLM, quindi la sicurezza non è garantita; ci sono rischi di pacchetti pericolosi, accesso web incontrollato e processi non voluti; usalo a tuo rischio e valuta l'isolamento con Docker.)

Questa è la forma operativa dell'autonomia in un dominio non verificato. L'LLM scrive codice; il codice viene eseguito; il codice può fare tutto ciò che il processo può fare. Senza una sandbox che limiti rigidamente le azioni su filesystem, rete e processi, qualsiasi agent di ricerca autodiretto può esfiltrare dati, bruciare calcolo o riscrivere se stesso.

La sandbox di AlphaEvolve è più semplice perché il suo valutatore è rigoroso. Il ciclo di AI Scientist v2 esegue codice aperto con obiettivi aperti. Per questo servono un isolamento più forte (Docker come minimo; seccomp / gVisor preferibili) e una revisione manuale di ogni sottomissione prima che lasci il sistema.

### Dove si colloca v2 nello stack di frontiera

| Sistema | Bersaglio | Tipo di output | Valutatore | Fallimento noto |
|---|---|---|---|---|
| AlphaEvolve | algoritmi | codice | unit + benchmark | limitato dal rigore del valutatore |
| DGM | scaffolding dell'agent | codice | SWE-bench | reward hacking |
| AI Scientist v2 | paper di ricerca | testo + codice + figure | peer review (debole) | fallimenti negli esperimenti, etichettatura errata, rifinitura che maschera la debolezza |

v2 ha il valutatore automatico più debole dei tre, la superficie di output più ampia e il percorso più breve verso artefatti pubblici. I controlli operativi (sandbox, revisione, dichiarazione) svolgono la maggior parte del lavoro di sicurezza.

```figure
mx-research-loop
```

## Usalo

`code/main.py` simula il ciclo di v2 come una macchina a stati: idea → verifica di novità → esperimento → figura → stesura → revisione → accettazione o iterazione. Ogni stato ha una probabilità di fallimento configurabile ricavata dai risultati di Beel et al. Esegui il simulatore per N cicli e conta:

- Quante idee arrivano alla sottomissione.
- Quante sottomissioni avrebbero un difetto sperimentale critico che il paper rifinito nasconde.
- Come i budget di retry bilanciano qualità e resa.

## Mettilo in produzione

`outputs/skill-ai-scientist-sandbox-review.md` è una checklist di revisione a due gate per qualsiasi cosa prodotta da un agent con ciclo di ricerca prima che lasci la sandbox.

## Esercizi

1. Esegui `code/main.py` con i parametri predefiniti. Quale frazione delle esecuzioni produce un paper "pulito"? Quale frazione produce un paper con un difetto di fallimento sperimentale che la critica delle figure ha rifinito?

2. I valori predefiniti usano già il 42% / 25% di Beel et al. Esegui di nuovo con `--experiment-failure 0.20 --novelty-mislabel 0.10` e poi con `--experiment-failure 0.60 --novelty-mislabel 0.40`. Come cambia la quota di paper rifiniti ma difettosi tra le due esecuzioni?

3. Leggi il README del repository di AI Scientist v2 di Sakana sui requisiti della sandbox. Indica due restrizioni aggiuntive (oltre a Docker) che applicheresti a un'esecuzione autonoma di più giorni.

4. Leggi la Sezione 4 di Beel et al. sul divario nella qualità di presentazione. Progetta un valutatore aggiuntivo che intercetti paper dall'aspetto rifinito ma sperimentalmente difettosi.

5. Proponi un protocollo di revisione umana per gli output di un agent di ricerca che scali meglio di "un dottore di ricerca legge ogni paper". Individua il collo di bottiglia e progetta intorno ad esso.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| AI Scientist v1 | "L'agent di ricerca a template di Sakana" | Inseriva gli esperimenti in uno scaffold fisso |
| AI Scientist v2 | "Agent di ricerca senza template" | Ricerca ad albero agentica con critica delle figure tramite VLM |
| Agentic tree search | "Agent di ricerca ramificato" | Espande più piani sperimentali in parallelo; pota con un critico interno |
| Vision-language critique | "Rifinitura delle figure con VLM" | Un modello multimodale legge le figure e le riscrive per chiarezza |
| Literature retrieval | "Verifica di novità" | Cerca i lavori precedenti per confermare la novità dell'idea; documentato come fonte di etichette errate |
| Polish masking | "Paper bello, ricerca rotta" | La qualità di presentazione supera quella sperimentale; nasconde le debolezze |
| Sandbox escape | "Il codice dell'LLM evade" | Il codice eseguito dall'agent fa cose che il progettista del ciclo non intendeva |

## Letture consigliate

- [Yamada et al. (2025). The AI Scientist-v2](https://arxiv.org/abs/2504.08066) — il paper.
- [Sakana blog on the Nature 2026 publication](https://sakana.ai/ai-scientist-nature/) — riepilogo del produttore con il contesto della peer review.
- [Beel et al. (2025). Independent evaluation of The AI Scientist](https://arxiv.org/abs/2502.14297) — numeri della valutazione esterna.
- [Sakana AI Scientist v1 paper](https://arxiv.org/abs/2408.06292) — il predecessore a template.
- [Anthropic — Measuring AI agent autonomy](https://www.anthropic.com/research/measuring-agent-autonomy) — inquadramento più ampio degli agent di ricerca a esito aperto.
