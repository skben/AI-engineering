# Generazione 3D

> Il 3D è la modalità in cui l'effetto leva dal 2D al 3D è più forte. La svolta del 2023 è stata il 3D Gaussian Splatting. La spinta generativa del 2024-2026 vi aggiunge sopra diffusione multi-vista + ricostruzione 3D, per produrre oggetti e scene da un singolo prompt o da una foto.

**Type:** Learn
**Languages:** Python, TypeScript
**Prerequisites:** Phase 4 (Vision), Phase 8 · 07 (Latent Diffusion)
**Time:** ~45 minutes

## Il problema

I contenuti 3D sono un problema difficile:

- **Rappresentazione.** Mesh, nuvole di punti, griglie di voxel, campi di distanza con segno (SDF), neural radiance field (NeRF), Gaussiane 3D. Ognuna ha i suoi compromessi.
- **Scarsità di dati.** ImageNet ha 14M di immagini. Il più grande dataset 3D pulito (Objaverse-XL, 2023) ha circa 10M di oggetti, per lo più di bassa qualità.
- **Memoria.** Una griglia di voxel 512³ ha 128M di voxel; un NeRF di scena utile richiede 1M di campioni per raggio. Generare è più difficile che ricostruire.
- **Supervisione.** Per un'immagine 2D hai i pixel. Per il 3D di solito hai una manciata di viste 2D e devi portarle in 3D.

Lo stack del 2026 separa i due problemi. Prima si generano *immagini multi-vista 2D* con un modello di diffusione. Poi si adatta una *rappresentazione 3D* (di solito il Gaussian splatting) a quelle immagini.

## Il concetto

![Generazione 3D: diffusione multi-vista + ricostruzione 3D](../assets/3d-generation.svg)

### Rappresentazione: 3D Gaussian Splatting (Kerbl et al., 2023)

Rappresenta una scena come una nuvola di circa 1M di Gaussiane 3D. Ognuna ha 59 parametri: posizione (3), covarianza (6, oppure quaternione 4 + scala 3), opacità (1), colore in armoniche sferiche (48 al grado 3, 3 al grado 0).

Rendering = proiezione + alpha-compositing. È veloce (~100 fps a 1080p su una 4090). È differenziabile. Si adatta con la discesa del gradiente contro foto di riferimento. Una scena si adatta in 5-30 minuti su una GPU consumer.

Due innovazioni del 2023-2024 costruite sopra:
- **Splat gaussiani generativi.** Modelli come LGM, LRM, InstantMesh predicono direttamente una nuvola di Gaussiane da una o poche immagini.
- **4D Gaussian Splatting.** Gaussiane con offset per frame per scene dinamiche.

### Diffusione multi-vista

Fai il fine-tuning di un modello di diffusione di immagini pre-addestrato perché generi più viste coerenti dello stesso oggetto a partire da un prompt di testo o da una singola immagine. Zero123 (Liu et al., 2023), MVDream (Shi et al., 2023), SV3D (Stability, 2024), CAT3D (Google, 2024). Di solito producono 4-16 viste attorno all'oggetto, portate in 3D tramite Gaussian splatting o NeRF.

### Pipeline text-to-3D

| Modello | Input | Output | Tempo |
|-------|-------|--------|------|
| DreamFusion (2022) | testo | NeRF tramite SDS | ~1 ora per asset |
| Magic3D | testo | mesh + texture | ~40 min |
| Shap-E (OpenAI, 2023) | testo | 3D implicito | ~1 min |
| SJC / ProlificDreamer | testo | NeRF / mesh | ~30 min |
| LRM (Meta, 2023) | immagine | triplane | ~5 s |
| InstantMesh (2024) | immagine | mesh | ~10 s |
| SV3D (Stability, 2024) | immagine | nuove viste | ~2 min |
| CAT3D (Google, 2024) | 1-64 immagini | NeRF 3D | ~1 min |
| TripoSR (2024) | immagine | mesh | ~1 s |
| Meshy 4 (2025) | testo + immagine | mesh PBR | ~30 s |
| Rodin Gen-1.5 (2025) | testo + immagine | mesh PBR | ~60 s |
| Tencent Hunyuan3D 2.0 (2025) | immagine | mesh | ~30 s |

Direzione 2025-2026: modelli text-to-mesh diretti con materiali PBR adatti ai game engine. Il passo intermedio di diffusione multi-vista resta la ricetta che rende meglio per gli oggetti generici.

### NeRF (per contesto)

Neural Radiance Field (Mildenhall et al., 2020). Un minuscolo MLP riceve `(x, y, z, direzione di vista)` e restituisce `(colore, densità)`. Il rendering si ottiene integrando lungo i raggi. Supera in qualità la sintesi di nuove viste basata su mesh, ma è 100-1000 volte più lento da renderizzare. È stato superato dal Gaussian splatting per la maggior parte degli usi in tempo reale, ma resta dominante nella ricerca.

```figure
v4-3d-multiview
```

## Costruiscilo

`code/main.py` implementa un "Gaussian splatting" 2D giocattolo: rappresenta un'immagine sintetica di riferimento (un gradiente liscio) come somma di splat gaussiani 2D. Ottimizza posizioni, colori e covarianze con la discesa del gradiente per farli combaciare con il riferimento. Vedi le due operazioni fondamentali: il rendering in avanti (splat + alpha-composite) e l'adattamento con la discesa del gradiente.

### Passo 1: splat gaussiano 2D

```python
def gaussian_at(x, y, gaussian):
    px, py = gaussian["pos"]
    sigma = gaussian["sigma"]
    d2 = (x - px) ** 2 + (y - py) ** 2
    return math.exp(-d2 / (2 * sigma * sigma))
```

### Passo 2: rendering sommando gli splat

```python
def render(image_size, gaussians):
    img = [[0.0] * image_size for _ in range(image_size)]
    for g in gaussians:
        for y in range(image_size):
            for x in range(image_size):
                img[y][x] += g["color"] * gaussian_at(x, y, g)
    return img
```

Il vero 3D Gaussian splatting ordina le Gaussiane per profondità e fa l'alpha-composite in ordine. Il nostro giocattolo 2D si limita a sommare.

### Passo 3: adattamento con la discesa del gradiente

```python
for step in range(steps):
    pred = render(size, gaussians)
    loss = mse(pred, target)
    gradients = compute_grads(pred, target, gaussians)
    update(gaussians, gradients, lr)
```

## Insidie

- **Incoerenza tra le viste.** Se generi 4 viste in modo indipendente e non concordano sulla struttura dell'oggetto, l'adattamento 3D risulta sfocato. Soluzione: diffusione multi-vista con attenzione condivisa.
- **Allucinazione del retro.** Da una singola immagine al 3D devi inventare il lato non visto. La qualità varia moltissimo.
- **Esplosione degli splat gaussiani.** L'addestramento senza vincoli arriva a 10M di splat e va in overfitting. Le euristiche di densificazione + potatura (dal paper originale del 3D-GS) sono essenziali.
- **Problemi di topologia.** Le mesh ottenute da campi impliciti (SDF) hanno spesso buchi o autointersezioni. Esegui un remesher (per esempio il voxel remesh di Blender) prima di rilasciare.
- **Licenza dei dati di addestramento.** Objaverse ha licenze miste; l'uso commerciale varia da modello a modello.

## Usalo

| Compito | Scelta 2026 |
|------|-----------|
| Ricostruzione di scene da foto | Gaussian splatting (3DGS, Gsplat, Scaniverse) |
| Oggetto text-to-3D per i giochi | Meshy 4 o Rodin Gen-1.5 (output PBR) |
| Image-to-3D | Hunyuan3D 2.0, TripoSR, InstantMesh |
| Sintesi di nuove viste da poche immagini | CAT3D, SV3D |
| Ricostruzione di scene dinamiche | 4D Gaussian Splatting |
| Avatar / persona vestita | Gaussian Avatar, HUGS |
| Ricerca / SOTA | Qualunque cosa sia uscita la settimana scorsa |

Per portare in produzione il 3D in una pipeline di giochi o e-commerce: Meshy 4 o Rodin Gen-1.5 producono mesh PBR che vanno direttamente in Unity / Unreal.

## Mettilo in produzione

Salva `outputs/skill-3d-pipeline.md`. La skill riceve un brief 3D (input: testo / una immagine / poche immagini; output: mesh / splat / NeRF; uso: render / gioco / VR) e produce: pipeline (diffusione multi-vista + adattamento, oppure modello mesh diretto), modello di base, budget di iterazioni, post-elaborazione della topologia, canali di materiale necessari.

## Esercizi

1. **Facile.** Esegui `code/main.py` con 4, 16, 64 Gaussiane. Riporta l'MSE finale rispetto al riferimento.
2. **Medio.** Estendi il codice a Gaussiane colorate (RGB). Conferma che la ricostruzione corrisponde allo schema di colore del riferimento.
3. **Difficile.** Con gsplat o Nerfstudio, ricostruisci un oggetto reale da una cattura di 50 foto. Riporta il tempo di adattamento e l'SSIM finale su viste escluse dall'addestramento.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|-----------------------|
| 3D Gaussian Splatting | "3DGS" | Scena come nuvola di Gaussiane 3D; rendering con alpha-composite differenziabile. |
| NeRF | "Neural radiance field" | MLP che restituisce colore + densità in un punto 3D; il rendering avviene per integrazione lungo i raggi. |
| Triplane | "Tre piani 2-D" | Scompone il 3D in tre griglie di feature 2-D allineate agli assi; più economico del volumetrico. |
| SDS | "Score distillation sampling" | Addestra un modello 3D usando lo score di una diffusione 2D come pseudo-gradiente. |
| Diffusione multi-vista | "Molte viste insieme" | Modello di diffusione che produce un batch di viste di camera coerenti. |
| PBR | "Physically-based rendering" | Materiale con canali di albedo, roughness, metallic e normal. |
| Densificazione | "Far crescere gli splat" | Euristica di addestramento del 3DGS: dividere / clonare gli splat nelle regioni ad alto gradiente. |

## Nota di produzione: il 3D non ha ancora un substrato condiviso

A differenza delle immagini (diffusione latente + DiT) e del video (DiT spazio-temporale), nel 2026 il 3D non ha un unico runtime dominante. L'albero decisionale di produzione si biforca sulla rappresentazione:

- **NeRF / triplane.** L'inferenza è ray-marching + un forward di MLP per campione. Un render 512² richiede milioni di forward di MLP. Fai batch aggressivo dei campioni dei raggi; si applicano SDPA/xformers.
- **Diffusione multi-vista + ricostruzione LRM.** Pipeline a due stadi. Lo stadio 1 (DiT multi-vista) è un server di diffusione come nella Lezione 07. Lo stadio 2 (transformer LRM) è un singolo forward sulle viste. Il profilo di latenza complessivo è "diffusione + one-shot": scegli di conseguenza le primitive di serving per ogni stadio.
- **SDS / DreamFusion.** Ottimizzazione per singolo asset, non inferenza. Costruisci job, non gestori di richieste.

Per la maggior parte dei prodotti del 2026, la risposta giusta è: "esegui un modello di diffusione multi-vista alla richiesta, ricostruisci in 3DGS in modo asincrono, servi il 3DGS per la visualizzazione in tempo reale". Così il carico si divide in modo netto tra un server di inferenza su GPU (veloce) e un ottimizzatore offline (lento).

## Letture consigliate

- [Mildenhall et al. (2020). NeRF: Representing Scenes as Neural Radiance Fields](https://arxiv.org/abs/2003.08934) — NeRF.
- [Kerbl et al. (2023). 3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079) — 3DGS.
- [Poole et al. (2022). DreamFusion: Text-to-3D using 2D Diffusion](https://arxiv.org/abs/2209.14988) — SDS.
- [Liu et al. (2023). Zero-1-to-3: Zero-shot One Image to 3D Object](https://arxiv.org/abs/2303.11328) — Zero123.
- [Shi et al. (2023). MVDream](https://arxiv.org/abs/2308.16512) — diffusione multi-vista.
- [Hong et al. (2023). LRM: Large Reconstruction Model for Single Image to 3D](https://arxiv.org/abs/2311.04400) — LRM.
- [Gao et al. (2024). CAT3D: Create Anything in 3D with Multi-View Diffusion Models](https://arxiv.org/abs/2405.10314) — CAT3D.
- [Stability AI (2024). Stable Video 3D (SV3D)](https://stability.ai/research/sv3d-novel-multi-view-synthesis-and-3d-generation-from-a-single-image-using-latent-video-diffusion) — SV3D.
