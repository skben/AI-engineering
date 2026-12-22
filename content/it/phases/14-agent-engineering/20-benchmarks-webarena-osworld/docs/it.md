# Benchmark: WebArena e OSWorld

> WebArena testa le capacità degli agent web su quattro app self-hosted. OSWorld testa le capacità degli agent desktop su Ubuntu, Windows, macOS. Al rilascio (2023–2024) entrambi mostravano un grande divario tra i migliori agent e gli umani. Il divario si sta riducendo; le modalità di fallimento non sono cambiate.

**Type:** Learn
**Languages:** Python (stdlib), TypeScript
**Prerequisites:** Phase 14 · 19 (SWE-bench, GAIA)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Descrivere le quattro app self-hosted di WebArena e perché conta la valutazione basata sull'esecuzione.
- Spiegare perché OSWorld usa screenshot reali del sistema operativo invece delle API di accessibilità.
- Nominare le due principali modalità di fallimento di OSWorld: GUI grounding e conoscenza operativa.
- Riassumere cosa aggiungono OSWorld-G e OSWorld-Human al benchmark di base.

## Il problema

Gli agent generalisti sanno chiamare strumenti. Sanno guidare un browser attraverso 20 clic per completare il checkout di un acquisto? Sanno configurare una macchina Linux usando solo tastiera e mouse? Sono le domande a cui rispondono WebArena e OSWorld.

## Il concetto

### WebArena (Zhou et al., ICLR 2024)

- 812 task a lungo orizzonte su quattro app web self-hosted: un sito di shopping, un forum, uno strumento di sviluppo simile a GitLab, un CMS aziendale.
- Più utilità: mappa, calcolatrice, blocco appunti.
- La valutazione è basata sull'esecuzione tramite API in stile gym — l'ordine è stato effettuato, l'issue è stata chiusa, la pagina del CMS è stata aggiornata?
- Al rilascio: il miglior agent GPT-4 raggiungeva il 14.41% di successo contro il 78.24% degli umani.

L'impostazione self-hosted conta — il benchmark non è instabile perché le app bersaglio sono fissate e riproducibili.

### Estensioni

- **VisualWebArena** — task con ancoraggio visivo in cui il successo dipende dall'interpretazione delle immagini (gli screenshot come osservazioni di prima classe).
- **TheAgentCompany** (dic 2024) — aggiunge terminale + programmazione; più simile a un vero ambiente di lavoro remoto.

### OSWorld (Xie et al., NeurIPS 2024)

- 369 task reali su computer, tra Ubuntu, Windows, macOS.
- Controllo libero di tastiera e mouse su applicazioni reali.
- Screenshot 1920×1080 come osservazione.
- Al rilascio: il miglior modello 12.24% contro il 72.36% degli umani.

### Principali modalità di fallimento

1. **GUI grounding.** Mappatura da pixel a elemento. I modelli faticano a localizzare in modo affidabile gli elementi dell'interfaccia a 1920×1080.
2. **Conoscenza operativa.** Quale menu contiene l'impostazione, quale scorciatoia da tastiera, quale pannello delle preferenze. Una coda lunga di conoscenza che gli umani costruiscono in anni.

### Seguiti

- **OSWorld-G** — suite di grounding da 564 campioni + training set Jedi. Separa il grounding dalla pianificazione, così puoi misurarli separatamente.
- **OSWorld-Human** — traiettorie di azioni di riferimento curate a mano. Mostra che i migliori agent usano da 1.4 a 2.7x più passi del necessario (il divario di efficienza delle traiettorie).

### Perché conta

Claude computer use, OpenAI CUA, Gemini 2.5 Computer Use (Lezione 21) si addestrano tutti su carichi modellati da WebArena e OSWorld. I benchmark sono il bersaglio; i modelli di produzione sono la risposta rilasciata.

### Dove il benchmarking va storto

- **Eval solo con screenshot.** OSWorld è guidato dagli screenshot; valutare su OSWorld un agent che usa DOM o API di accessibilità fa perdere la sfida del grounding.
- **Ignorare la lunghezza delle traiettorie.** Valutare solo il tasso di successo non vede l'inefficienza di 1.4-2.7x nei passi che OSWorld-Human mette in luce.
- **App self-hosted obsolete.** Le app di WebArena fissano versioni specifiche; aggiornarle senza nuova curatela rompe la comparabilità.

```figure
ae-agent-human-gap
```

## Costruiscilo

`code/main.py` implementa un harness giocattolo per agent web:

- Una minima macchina a stati di "app di shopping": list_items, add_to_cart, checkout.
- Traiettorie di riferimento per 3 task.
- Un agent scriptato che tenta ogni task.
- Valutatore basato sull'esecuzione (controllo di stato) e metrica di efficienza delle traiettorie (passi rispetto al riferimento).

Eseguilo:

```
python3 code/main.py
npx tsx code/main.ts
```

Output: tasso di successo per task ed efficienza delle traiettorie, che rispecchia la metodologia di OSWorld-Human.

## Usalo

- **WebArena Verified** self-hosted su un cluster interno per la valutazione continua.
- **OSWorld** su una flotta di VM per agent desktop.
- **Agent di computer use** (Lezione 21) — Claude, OpenAI CUA, Gemini — tutti addestrati su carichi come questi.
- **I flussi del tuo prodotto** — cattura traiettorie di riferimento per i tuoi 20 task principali; esegui gli agent contro di esse ogni settimana.

## Mettilo in produzione

`outputs/skill-web-desktop-harness.md` costruisce un harness per agent web/desktop con eval basata sull'esecuzione e metrica di efficienza delle traiettorie.

## Esercizi

1. Estendi l'harness giocattolo con una seconda app (un forum). Scrivi 3 task più le traiettorie di riferimento.
2. Aggiungi il report di efficienza delle traiettorie per task. Sul tuo toy, l'agent è a 1x, 2x o 3x rispetto al riferimento?
3. Implementa uno strumento "distrattore" — uno che la traiettoria di riferimento non usa mai. L'agent scriptato ne è tentato?
4. Leggi OSWorld-G. Come separeresti i fallimenti di grounding da quelli di pianificazione nelle tue eval?
5. Leggi il README delle app di WebArena. Cosa si rompe quando aggiorni una delle versioni fissate delle app?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| WebArena | "Benchmark per agent web" | 812 task su 4 app self-hosted; valutazione in stile gym |
| VisualWebArena | "WebArena visivo" | WebArena con ancoraggio visivo; gli screenshot sono osservazioni |
| OSWorld | "Benchmark per agent desktop" | 369 task su Ubuntu/Windows/macOS reali |
| GUI grounding | "Mappatura da pixel a elemento" | Il modello che localizza gli elementi dell'interfaccia a 1920x1080 |
| Operational knowledge | "Know-how del sistema operativo" | Quale menu, quale scorciatoia, quale pannello delle preferenze |
| OSWorld-G | "Suite di grounding" | 564 campioni di solo grounding + training set |
| OSWorld-Human | "Traiettorie di riferimento" | Sequenze di azioni di esperti, scritte a mano, per misurare l'efficienza |
| Trajectory efficiency | "Passi oltre il riferimento" | Numero di passi dell'agent diviso per il minimo umano |

## Letture consigliate

- [Zhou et al., WebArena (arXiv:2307.13854)](https://arxiv.org/abs/2307.13854) — benchmark web su quattro app
- [Xie et al., OSWorld (arXiv:2404.07972)](https://arxiv.org/abs/2404.07972) — benchmark desktop cross-OS
- [Anthropic, Introducing computer use](https://www.anthropic.com/news/3-5-models-and-computer-use) — la capacità di Claude modellata sui benchmark
- [OpenAI, Computer-Using Agent](https://openai.com/index/computer-using-agent/) — numeri di OSWorld e WebArena
