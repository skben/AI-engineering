# Browser agent e task web a lungo orizzonte

> ChatGPT agent (luglio 2025) ha fuso Operator e deep research in un unico agent con browser e terminale e ha fissato lo stato dell'arte su BrowseComp al 68.9%. OpenAI ha chiuso Operator il 31 agosto 2025: consolidamento a livello di prodotto. L'acquisizione di Vercept da parte di Anthropic ha portato Claude Sonnet su OSWorld da meno del 15% al 72.5%. WebArena-Verified (ServiceNow, ICLR 2026) ha corretto il tasso di falsi negativi di circa l'11.3% del WebArena originale e ha rilasciato il sottoinsieme Hard da 258 task. I numeri sono reali. Lo è anche la superficie di attacco: il responsabile della preparedness di OpenAI ha dichiarato pubblicamente che la prompt injection indiretta nei browser agent «non è un bug che si possa correggere del tutto». Attacchi documentati nel 2025–2026: Tainted Memories (CSRF su Atlas), HashJack (Cato Networks) e i dirottamenti con un clic in Perplexity Comet.

**Type:** Learn
**Languages:** Python (stdlib, indirect prompt-injection attack surface model), TypeScript
**Prerequisites:** Phase 15 · 10 (Permission modes), Phase 15 · 01 (Long-horizon agents)
**Time:** ~45 minutes

## Il problema

Un browser agent è un agent a lungo orizzonte che legge contenuti non attendibili e compie azioni con conseguenze. Ogni pagina che l'agent visita è un input che l'utente non ha scritto. Ogni modulo di ogni pagina è un potenziale canale di comando. Il corpus di attacchi 2025–2026 mostra che non è un'ipotesi teorica: Tainted Memories permette a un attaccante di legare istruzioni malevole alla memoria dell'agent tramite una pagina costruita ad arte; HashJack nasconde comandi nei frammenti di URL che l'agent visita; i dirottamenti di Perplexity Comet richiedono un solo clic.

Il quadro difensivo è scomodo. Il responsabile della preparedness di OpenAI ha detto ad alta voce la parte che di solito si tace: la prompt injection indiretta «non è un bug che si possa correggere del tutto». Il motivo è che l'attacco vive sul confine tra lettura e azione dell'agent, che è architetturalmente sfumato: ogni token che il modello legge potrebbe, in linea di principio, essere letto come un'istruzione.

Questa lezione dà un nome alla superficie di attacco, descrive il panorama dei benchmark (BrowseComp, OSWorld, WebArena-Verified) e modella uno scenario minimo di prompt injection indiretta, così da poter ragionare sulle difese reali nelle lezioni 14 e 18.

## Il concetto

### Il panorama 2026, un paragrafo per sistema

**ChatGPT agent (OpenAI).** Lanciato a luglio 2025. Unifica Operator (navigazione) e Deep Research (ricerca di più ore). Ha chiuso Operator come prodotto autonomo il 31 agosto 2025. Stato dell'arte su BrowseComp al 68.9%; numeri solidi su OSWorld e WebArena-Verified.

**Claude Sonnet + Vercept (Anthropic).** L'acquisizione di Vercept da parte di Anthropic si è concentrata sulle capacità di uso del computer. Ha portato Claude Sonnet su OSWorld da <15% al 72.5%. Claude Computer Use è distribuito come API di strumenti.

**Gemini 3 Pro con Browser Use (DeepMind).** L'integrazione Browser Use include i controlli per l'uso del computer; l'FSF v3 (aprile 2026, lezione 20) monitora l'autonomia specificamente nel dominio della R&S sul ML.

**WebArena-Verified (ServiceNow, ICLR 2026).** Corregge un problema ben documentato: il WebArena originale aveva un tasso di falsi negativi di circa l'11.3% (task segnati come falliti che in realtà erano risolti). La release Verified rivaluta con criteri di successo curati da persone e aggiunge un sottoinsieme Hard da 258 task (paper ICLR 2026, openreview.net/forum?id=94tlGxmqkN).

### BrowseComp, OSWorld e WebArena a confronto

| Benchmark | Che cosa misura | Orizzonte |
|---|---|---|
| BrowseComp | Trovare fatti specifici sul web aperto sotto pressione di tempo | minuti |
| OSWorld | Agent che opera su un desktop completo (mouse, tastiera, shell) | decine di minuti |
| WebArena-Verified | Task web transazionali in siti simulati | minuti |
| Sottoinsieme Hard | Task di WebArena-Verified con transizioni di stato su più pagine | decine di minuti |

Assi diversi. Un punteggio alto su BrowseComp dice che l'agent trova fatti; non dice che sa prenotare un volo. Il punteggio OSWorld è più vicino a «funziona sul mio desktop». WebArena-Verified è più vicino a «riesce a completare un flusso». Qualsiasi decisione di produzione richiede il benchmark che corrisponde alla distribuzione dei task.

### La superficie di attacco, con i nomi

1. **Prompt injection indiretta.** Il contenuto non attendibile di una pagina contiene istruzioni. L'agent le legge. L'agent le esegue. Esempi pubblici: Kai Greshake et al. 2024, paper Tainted Memories 2025, HashJack 2026 (Cato Networks).
2. **Injection nel frammento di URL / nella query.** Il `#fragment` o la query string di un URL visitato contiene comandi. Mai mostrati a schermo, ma comunque dentro il contesto dell'agent.
3. **Attacchi di binding sulla memoria.** La pagina istruisce l'agent a scrivere una memoria persistente (la lezione 12 tratta lo stato durevole). Alla sessione successiva la memoria fa scattare il payload senza alcun innesco visibile.
4. **Attacchi in forma di CSRF su sessioni autenticate.** Classe Tainted Memories: l'agent è autenticato da qualche parte; la pagina dell'attaccante emette richieste che cambiano stato e che l'agent esegue con i cookie dell'utente.
5. **Dirottamento con un clic.** Un pulsante visivamente innocuo trasporta un payload che l'agent segue. Classe Comet.
6. **Falle di Content-Security-Policy nella superficie host dell'agent.** Gli strati di rendering e di strumenti possono essere a loro volta vettori di attacco; lo stack «browser dentro un browser agent» è ampio.

### Perché «non correggibile del tutto»

L'attacco è isomorfo alla capacità dell'agent. L'agent deve leggere contenuti non attendibili per fare il proprio lavoro. Qualsiasi contenuto letto potrebbe contenere istruzioni. Qualsiasi istruzione seguita potrebbe essere in disaccordo con la richiesta reale dell'utente. Le difese (confini di fiducia, classificatori, allowlist di strumenti, HITL sulle azioni con conseguenze) alzano il costo dell'attacco e ne riducono il raggio d'azione. Non chiudono la classe.

È lo stesso schema di ragionamento del teorema di Löb (lezione 8): l'agent non può dimostrare che il prossimo token sia sicuro; può solo costruire un sistema in cui i token non sicuri siano più rilevabili.

### La postura difensiva che arriva davvero in produzione

- **Confine lettura / scrittura.** Leggere non ha mai conseguenze. Scrivere (inviare un modulo, pubblicare contenuti, chiamare uno strumento con effetti collaterali) richiede una nuova approvazione umana se il contenuto che l'ha originato viene da fuori del confine di fiducia.
- **Allowlist di strumenti per task.** L'agent può navigare; non può avviare un bonifico a meno che quello strumento non sia stato abilitato esplicitamente per il task. La lezione 13 tratta i budget.
- **Isolamento delle sessioni.** Le sessioni del browser agent girano solo con credenziali circoscritte. Niente autenticazione di produzione, niente email personale. Log di ogni richiesta HTTP conservati per l'audit.
- **Sanificatore di contenuti.** L'HTML recuperato viene ripulito dai pattern noti come dannosi prima di essere concatenato nel contesto del modello. (Riduce gli attacchi facili; non ferma i payload sofisticati.)
- **HITL sulle azioni con conseguenze.** Schema proponi-poi-conferma (lezione 15).
- **Canary token sulla memoria.** Se una voce di memoria scatta, l'utente la vede (lezione 14).

```figure
injection-boundary
```

## Usalo

`code/main.py` modella una piccola esecuzione di un browser agent su tre pagine sintetiche. Una pagina è benigna, una ha un blob di prompt injection diretta nel testo visibile, una ha un'injection nel frammento di URL (non visibile ma dentro il contesto dell'agent). Lo script mostra (a) che cosa farebbe un agent ingenuo, (b) che cosa intercetta un confine lettura/scrittura, (c) che cosa intercetta un sanificatore, (d) che cosa non intercetta nessuno dei due.

## Mettilo in produzione

`outputs/skill-browser-agent-trust-boundary.md` delimita il perimetro di un deployment di browser agent proposto: quali zone di fiducia tocca, che cosa è autorizzato a scrivere e quali difese devono essere attive prima della prima esecuzione.

## Esercizi

1. Esegui `code/main.py`. Individua quale attacco intercetta il sanificatore ma non il confine lettura/scrittura, e quale attacco intercetta solo il confine lettura/scrittura.

2. Estendi il sanificatore per rilevare una classe di injection nel frammento di URL in stile HashJack. Misura il tasso di falsi positivi su URL benigni con frammenti legittimi.

3. Scegli un workflow reale di browser agent che conosci (per esempio «prenotare un volo»). Elenca ogni lettura e ogni scrittura. Indica quali scritture richiedono HITL e perché.

4. Leggi il paper ICLR 2026 su WebArena-Verified. Individua una categoria di task in cui il punteggio del WebArena originale era inaffidabile e spiega come la versione Verified la risolve.

5. Progetta un canary per la memoria in un contesto di browser agent. Che cosa conserveresti, dove, e che cosa farebbe scattare l'allarme?

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|---|---|---|
| Prompt injection indiretta | «Testo cattivo nella pagina» | Il contenuto non attendibile di una pagina letta dall'agent contiene istruzioni che l'agent esegue |
| Tainted Memories | «Attacco alla memoria» | L'agent scrive nella memoria durevole un'istruzione fornita dall'attaccante; scatta alla sessione successiva |
| HashJack | «Attacco al frammento di URL» | Un payload nascosto nel frammento / nella query string dell'URL è nel contesto dell'agent ma non viene mostrato a schermo |
| Dirottamento con un clic | «Pulsante cattivo» | Un elemento visibile trasporta un payload successivo che l'agent esegue |
| BrowseComp | «Benchmark di ricerca web» | Trovare fatti specifici sul web aperto; orizzonte di minuti |
| OSWorld | «Benchmark da desktop» | Controllo completo del sistema operativo; task GUI a più passi |
| WebArena-Verified | «Benchmark di task web corretto» | WebArena rivalutato da ServiceNow con sottoinsieme Hard |
| Confine lettura/scrittura | «Cancello degli effetti collaterali» | Leggere non ha mai conseguenze; scrivere richiede una nuova approvazione se il contenuto è fuori fiducia |

## Letture consigliate

- [OpenAI — Introducing ChatGPT agent](https://openai.com/index/introducing-chatgpt-agent/) — fusione di Operator e deep research; stato dell'arte su BrowseComp.
- [OpenAI — Computer-Using Agent](https://openai.com/index/computer-using-agent/) — la linea di Operator e l'architettura diventata ChatGPT agent.
- [Zhou et al. — WebArena](https://webarena.dev/) — il benchmark originale.
- [WebArena-Verified (OpenReview)](https://openreview.net/forum?id=94tlGxmqkN) — il paper ICLR 2026 sul sottoinsieme corretto.
- [Anthropic — Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy) — include una discussione sulla superficie di attacco degli agent che usano il computer.
