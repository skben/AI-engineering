# AI Engineering da zero — edizione italiana

Sito statico, senza dipendenze, che presenta in **italiano** il corso
[AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch):
**542 lezioni · 20 fasi · 392 quiz · 13 percorsi per ruolo**.

Deriva dal sito bilingue en/zh
[markhunter123/AI-engineering](https://github.com/markhunter123/AI-engineering),
trasformato in un sito solo italiano e completato nelle parti che mancavano.

## Caratteristiche

- **Tutto in italiano**: lezioni, quiz, interfaccia, titoli e descrizioni delle fasi, percorsi di apprendimento, testi dentro i diagrammi SVG e didascalie delle figure interattive.
- **Fallback trasparente**: ciò che non è ancora tradotto viene mostrato in inglese con un avviso visibile, quindi il sito è sempre completo e navigabile.
- **File delle esercitazioni nel sito**: il codice (`code/`), gli output (`outputs/`) e i test (`tests/`) di ogni lezione sono elencati in fondo alla lezione, consultabili in una pagina dedicata con evidenziazione della sintassi e scaricabili. I riferimenti nel testo, come «questa lezione produce `outputs/...`», sono link al file.
- **Tema chiaro/scuro** senza flash al caricamento, che segue le preferenze di sistema.
- **Quiz interattivi** prima, durante e dopo la lezione, con spiegazioni e punteggio.
- **Ricerca Ctrl/⌘+K**: indicizza anche il titolo inglese di ogni lezione, così trovi la lezione anche cercando il termine originale.
- **Formule e diagrammi**: KaTeX e Mermaid sono inclusi nel repo e caricati solo dove servono; funzionano anche offline.
- **Zero dipendenze npm**: generatore, server e runtime sono Node.js e JavaScript puri.

## Avvio rapido

Serve Node.js ≥ 18 e git.

```bash
node scripts/fetch-upstream.mjs   # clona il corso inglese in ./upstream (commit fissato)
node build.js                     # genera dist/ (~565 pagine, pochi secondi)
node scripts/serve.mjs            # http://localhost:4173
node scripts/verify.mjs           # link, ancore, JSON e quiz (exit 0 = tutto ok)
```

Il sorgente inglese resta fuori dal repo: puoi indicarne un altro con
`SRC_REPO=/percorso/ai-engineering-from-scratch node build.js`.

## Struttura

```text
build.js                    generatore statico (scansione → asset → pagine → ricerca → 404)
config.js                   commit upstream, metadati del sito, titoli italiani delle fasi
TRANSLATION-BRIEF.md        linee guida e glossario per tradurre
content/
  it/phases/<fase>/<lezione>/docs/it.md        lezioni tradotte
  it-quiz/phases/<fase>/<lezione>/quiz.json    quiz tradotti
  it-figures/phases/<fase>/<lezione>/<svg>.json testi dei diagrammi SVG
scripts/
  fetch-upstream.mjs        clona l'upstream al commit fissato (o --latest)
  check-it.mjs              valida le traduzioni rispetto all'inglese
  prep-it.mjs               rigenera gli scheletri per i testi degli SVG
  normalize-it.mjs          uniforma titoli e intestazioni ricorrenti delle lezioni
  extract-figure-caps.js    estrae le didascalie inglesi delle figure interattive
  fig-caps/en|it/           didascalie inglesi e traduzioni italiane
  verify.mjs, serve.mjs     verifica post-build e server locale
src/
  templates/ css/ js/       layout, stili e runtime del sito
  data/ui-it.json           stringhe dell'interfaccia
  data/paths-it/            percorsi di apprendimento tradotti
vendor/                     parser markdown, KaTeX, Mermaid, figure interattive
```

## Tradurre e aggiornare

Ogni file tradotto viene confrontato con l'originale da `scripts/check-it.mjs`.
Lo script controlla che i blocchi di codice siano identici, che i metadati, i titoli e gli URL
corrispondano e che non manchi del testo:

```bash
node scripts/check-it.mjs lesson 07-transformers-deep-dive/02-self-attention
node scripts/check-it.mjs all            # copertura e stato di tutto il corso
```

Per aggiornare il corso a una versione più recente dell'upstream:

```bash
node scripts/fetch-upstream.mjs --latest
node scripts/prep-it.mjs                 # aggiorna gli scheletri dei testi SVG
node scripts/extract-figure-caps.js      # aggiorna le didascalie inglesi
node scripts/check-it.mjs all            # elenca cosa è cambiato o manca
node scripts/normalize-it.mjs            # dopo aver tradotto: uniforma le intestazioni
```

Poi aggiorna `UPSTREAM.commit` in `config.js`.

## Pubblicazione

`dist/` contiene solo file statici.

- **Dominio radice** (Vercel, Netlify, Cloudflare Pages): pubblica `dist/`.
- **GitHub Pages di progetto**: `node build.js --base=/nome-repo/` (verifica con `node scripts/verify.mjs --base=/nome-repo/`). Il workflow `.github/workflows/pages.yml` lo fa da solo a ogni push su `main`: basta impostare *Settings → Pages → Source: GitHub Actions*. Il sito è online su https://skben.github.io/AI-engineering/.
- **Qualsiasi server**: `npx serve dist` oppure `python3 -m http.server -d dist`.

## Note

- Il repository del corso originale viene solo letto, mai modificato.
- Le etichette *dentro* le figure interattive (pulsanti, assi, valori) restano in inglese: sono generate dal codice delle figure. Le loro didascalie descrittive sono invece tradotte.
- Il codice e i commenti nel codice restano in inglese, come nell'originale.

## Licenza

MIT, come il corso originale. I contenuti delle lezioni sono © Rohit Ghumare e collaboratori.
