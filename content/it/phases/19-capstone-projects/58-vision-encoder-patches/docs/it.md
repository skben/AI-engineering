# Vision Encoder Patches

> Un modello di visione che legge pixel ha bisogno di un tokenizer per i pixel. Il patch embedding è quel tokenizer. Taglia l'immagine in una griglia di quadrati, appiattisci ogni quadrato, proiettalo con un layer lineare, poi aggiungi un segnale di posizione 2D così il transformer sa dove si trovava ogni quadrato nell'immagine originale.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 19 lessons 30-37 (Track B foundations)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Tokenizzare un'immagine in una sequenza di lunghezza fissa di patch embedding.
- Implementare una proiezione dei patch basata su `Conv2d` che coincide con la matematica di unfold-poi-linear.
- Costruire un position embedding sinusoidale 2D deterministico, così l'ordine dei token codifica la posizione spaziale.
- Verificare il numero di patch, la forma dell'embedding e l'equivalenza `Conv2d`/unfold su una fixture sintetica.

## Il problema

Un transformer si nutre di una sequenza di vettori. Un'immagine è una griglia a 3 canali. Leggere ogni pixel come un token fa esplodere la lunghezza della sequenza: un'immagine RGB 224x224 sono 150,528 token, che un transformer a 12 layer non può permettersi nell'attenzione. Leggere l'immagine come un unico enorme vettore piatto butta via la località, che il layer di attenzione non riesce a recuperare. Il compito del front end dell'encoder è comprimere la griglia di pixel in qualche centinaio di token, ciascuno dei quali riassume una regione quadrata.

Il patch embedding risolve il problema con una sola proiezione lineare. Un'immagine 224x224 tagliata in patch 16x16 produce una griglia 14x14 di 196 patch. Ogni patch viene appiattita da `(3, 16, 16) = 768` valori di pixel in un vettore, poi un layer lineare lo mappa nella dimensione nascosta del modello. Il transformer vede 196 token di dimensione `hidden` (di solito 768) più un token CLS. È una sequenza che il resto della rete può digerire.

## Il concetto

```mermaid
flowchart LR
  Image[224x224x3 image] --> Cut[cut into 16x16 patches]
  Cut --> Grid[14x14 grid of patches]
  Grid --> Flatten[flatten each patch]
  Flatten --> Proj[linear projection]
  Proj --> Tokens[196 tokens of dim hidden]
  Tokens --> Pos[add 2D sinusoidal position]
  Pos --> Out[final token sequence]
```

### Perché patch e non pixel

L'attenzione è quadratica nella lunghezza della sequenza. Una sequenza di 196 token costa `196 * 196 = 38,416` score di attenzione per head per layer; una sequenza di 150,528 token costa `150,528 * 150,528 = 22.6 billion`. I patch comprano una riduzione di 590,000x nel calcolo dell'attenzione, e una singola regione 16x16 porta abbastanza segnale per i task di visione ad alto livello. Il prezzo è la perdita di dettaglio spaziale fine dentro un singolo patch, ed è per questo che gli stack multimodali a valle spesso eseguono un secondo ramo ad alta risoluzione quando serve una localizzazione precisa.

### Perché una proiezione lineare basta

Ogni patch è trattata come un vettore indipendente. La proiezione impara una base: rilevatori di bordi, filtri di colore, texture semplici. Un singolo layer lineare è piccolo (`768 * 768 = 589,824` parametri per ViT-Base) e si addestra in fretta. Esistono stem convoluzionali più profondi (il ViT "ibrido"), ma una proiezione lineare piatta è lo standard, e la maggior parte degli encoder open-weight moderni usa proprio questa forma.

### Il trucco di `Conv2d`

Una `Conv2d(in_channels=3, out_channels=hidden, kernel_size=patch_size, stride=patch_size)` senza padding dà lo stesso risultato numerico di unfold-poi-linear, perché ogni posizione di output fa il prodotto scalare dei pixel della patch con un filtro. La convoluzione è la proiezione dei patch, e la maggior parte dei codebase di produzione la usa così perché è più veloce su GPU e richiede un reshape in meno.

### Position embedding

I token non portano alcun ordine in uscita dalla proiezione. L'embedding sinusoidale 2D dà a ogni token un segnale fisso che codifica la sua posizione `(row, col)`. Metà della dimensione dell'embedding codifica la posizione di riga con sin/cos a più frequenze; l'altra metà codifica la posizione di colonna. La codifica è deterministica, quindi puoi cambiare risoluzione senza riaddestrare, e interpola in modo pulito su griglie che il modello non ha mai visto in addestramento.

| Componente | Forma | Parametri |
|-----------|-------|------------|
| Proiezione dei patch (`Conv2d`) | `(hidden, 3, patch, patch)` | `3 * P * P * hidden + hidden` |
| Position embedding (fisso) | `(num_patches, hidden)` | 0 (calcolato, non appreso) |
| Token CLS (appreso) | `(1, hidden)` | `hidden` |

Per ViT-Base/16 a risoluzione 224: 590,592 parametri nella proiezione, 768 nel token CLS e zero per la posizione sinusoidale. La lezione successiva (59) impila un transformer a 12 layer sopra questo front end.

### L'equivalenza come controllo di sanità

Il passo dei patch ha due modi di scriversi: una proiezione `Conv2d` e un unfold-poi-linear esplicito. Devono produrre lo stesso output con gli stessi pesi. Se non lo fanno, la matematica dell'unfold è sbagliata e il resto dell'encoder è costruito sulla sabbia. I test di questa lezione verificano questa equivalenza.

```figure
ch-patch-tokenizer
```

## Costruiscilo

`code/main.py` implementa:

- `PatchEmbed`, un `nn.Module` che avvolge `Conv2d` per la proiezione dei patch.
- `sinusoidal_2d(grid_h, grid_w, dim)`, una funzione senza stato che costruisce la tabella di posizione 2D.
- `VisionFrontEnd`, che compone patch embedding, prepend del CLS e somma della posizione in un unico forward pass.
- Un helper `synthesize_image(seed)` che costruisce una fixture deterministica 224x224x3 da `numpy.random`.
- Una demo che fa passare un'immagine fixture nel front end e stampa la forma dell'output, la norma del token CLS e una riga del position embedding.

Eseguila:

```bash
python3 code/main.py
```

Output: la fixture 224x224 viene tokenizzata in una sequenza di forma `(1, 197, 768)`. Il primo token è il CLS; i successivi 196 sono token di patch. Le norme del position embedding sono uniformi all'interno di una riga, ed è la firma sinusoidale.

## Usalo

Lo stesso front end di patch compare in ogni modello vision-language moderno: CLIP ViT-L/14, SigLIP, DINOv2, la famiglia Qwen-VL e lo stack InternVL partono tutti da una proiezione `Conv2d` dei patch più un segnale di posizione. Le differenze tra le famiglie stanno a valle (pooling con o senza CLS, register token, patch size diverse 14 vs 16, risoluzione dinamica tramite posizioni interpolate). Il frontend di questa lezione è il substrato su cui poggia ciascuno di quei modelli.

## Test

`code/test_main.py` copre:

- il numero di patch coincide con `(image_size / patch_size) ** 2`
- la forma dell'output coincide con `(batch, num_patches + 1, hidden)`
- la proiezione `Conv2d` è uguale a unfold-poi-linear manuale su una piccola fixture
- la tabella di posizione sinusoidale è deterministica tra una chiamata e l'altra
- il token CLS si propaga sulla dimensione batch senza perdite

Eseguili:

```bash
python3 -m unittest code/test_main.py
```

## Esercizi

1. Sostituisci la posizione sinusoidale con un `nn.Parameter` appreso e confronta la loss della prima epoch su un piccolo task sintetico di classificazione. Le posizioni apprese vincono a risoluzione fissa; quella sinusoidale vince quando cambi risoluzione dopo l'addestramento.

2. Sostituisci `Conv2d` con un esplicito `nn.Unfold` più `nn.Linear` e verifica che gli output coincidano entro la tolleranza float. Stessa matematica, due modi di scriverla.

3. Aggiungi il supporto per patch size non quadrate (es. 32x16 per input con aspetto largo) e verifica che la tabella di posizione gestisca griglie non quadrate.

4. Fai il profiling del passo dei patch con batch size 1, 8, 64. La proiezione dei patch è raramente il collo di bottiglia; dominano i layer di attenzione a valle.

5. Addestra il front end come feature extractor congelato su un dataset sintetico di forme a 4 classi (cerchi, quadrati, triangoli, stelle). L'output del token CLS dovrebbe essere linearmente separabile.

## Termini chiave

| Termine | Cosa significa |
|------|---------------|
| Patch | Una sottoregione quadrata dell'immagine, tipicamente 14x14 o 16x16 |
| Patch embedding | Proiezione lineare di un patch appiattito nella dimensione nascosta |
| Lunghezza della sequenza | Numero di token dopo la tokenizzazione dei patch, di solito più il CLS |
| Posizione sinusoidale | Segnale fisso sin/cos che codifica le coordinate della griglia 2D |
| Token CLS | Vettore appreso anteposto alla sequenza come testa di pooling |

## Letture consigliate

- An Image is Worth 16x16 Words (ViT, 2021) per l'impostazione originale del patch embed.
- Attention Is All You Need (2017) per la formula di posizione sinusoidale qui adattata al 2D.
- Il paper DINOv2 per i register token, un'estensione che puoi aggiungere come esercizio 6.
