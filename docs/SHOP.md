# The shop: FashionDealRadar inside FashionGraph

FashionDealRadar scrapes 34 shops into one SQLite file. FashionGraph opens that file **read-only** and
answers with garments that are in it: a search, a whole outfit within a budget, or a runway house's
handwriting bought from other labels. Both projects embed images with Marqo-FashionSigLIP, so a product
photo and a runway look already live in the same space.

```
deal_radar.db ──(read-only, re-read when it changes)──► fg/shop/catalog.py   63,579 garments, 1,488 brands
87,547 runway looks ─────────────────────────────────► fg/shop/looks.py      a real look to start from
                                                        fg/shop/heads.py     look → what is worn in each slot
                                                        fg/shop/stylist.py   budget, outfits, reasons
                                                        /shop/*, agent tool `shop[…]`, canvas cards, `fgraph shop`
```

## Use

```bash
./scripts/run.sh                                   # the wall: say what you want to wear, or pin looks to a moodboard
fgraph shop "outfit like Prada for 600 women"      # the same in a terminal; Russian works too
fgraph shop --backup                               # copy the radar's database to data/shop
python -m fg.shop.heads train                      # refit after the catalogue has changed a lot (needs the raw data)
python experiments/shop_crops.py                   # measure garment crops on this machine, then use them
```

The database is looked for next to this repository (`../FashionDealRadar/data/deal_radar.db`); set
`FG_RADAR_DB` for another place. If it is missing or empty, the copy in `data/shop` is used.

**The radar deletes products it has not seen for 30 days, and its `run.sh` does so before it scrapes.**
After a long pause, run `fgraph shop --backup` first. A copy never replaces one that is twice as full.

## How an outfit is made

1. **Start from a real look**: your photo, or a runway look (a house's typical recent look, or one that wears
   something like the garment you chose).
2. **Read it slot by slot.** A linear map per slot turns the look into a query for that slot. It is trained on
   street photos whose file names say what is worn (Fashion144k, "black-zara-boots").
3. **Fit the budget.** Dynamic programming picks one product per slot with the best total match under the
   limit. If it cannot fit, hat, bag and outerwear are left out in that order, and the card says so.
4. **Offer swaps.** Each slot has up to eight options, and any single swap stays within the budget.

Several pictures at once (a moodboard) are searched halfway between all of them, slot by slot. Garments on the
board are worn as they are, notes lean the result towards their words. Every outfit keeps its *recipe* (looks,
items, words, budget, colours, what to leave out), so any change is one more `POST /shop/outfit`.

## What was measured

Held-out data throughout: products split by brand, street photos by the dataset's own split, runway by house.

| Reading a product | Accuracy | | Reading a look | |
|---|---|---|---|---|
| kind (28 classes) | 90.5% | | menswear / womenswear | 95.7% |
| slot | 95.4% | | which slots are worn (AUROC) | 0.95–0.99 |
| colour (12) | 95.6% | | | |
| gender | 86.9% | | | |

Share of the first ten products that have the colour actually worn:

| Slot | Chance | Nearest neighbour | Per-slot map |
|---|---|---|---|
| outer | 0.17 | 0.42 | 0.62 |
| top | 0.15 | 0.33 | 0.49 |
| bottom | 0.20 | 0.46 | 0.61 |
| dress | 0.16 | 0.39 | 0.58 |
| shoes | 0.21 | 0.43 | 0.58 |
| bag | 0.23 | 0.34 | 0.45 |
| hat | 0.25 | 0.35 | 0.50 |

The map costs some of a house's handwriting: its own products are found 8.6× more often than chance instead of
12.4×. That is the price of getting the garment and its colour right.

### Making the pieces belong together

Seen on real shop photos, the first version matched every slot well and the outfit badly: a lime Versace suit became a
yellow shirt, green trousers and purple boots, because each slot was filled on its own. Now an outfit has a colour plan first:

- **What is worn where.** For street photos a trained head gives the colour of each garment (55 to 66% right for clothes,
  against 21 to 30% for always naming the most common one). On runways that head called nearly every pair of trousers blue, so
  there the pixels decide. On 33 garments labelled by hand in 12 runway photos, right answers went from 18 to 23.
- **No stray brights.** A bright colour that no other slot shares is used only if the look clearly has it.
- **One shade.** Pieces of the same bright colour are matched in tone.
- **The board's palette** is mixed into the plan: chosen colours count strongly, those found in mood pictures a little.

The right colour among the eight options offered, on held-out street photos: outerwear .62 → .68, tops .48 → .54, bottoms
.56 → .63, dresses .57 → .61, shoes .57 → .65, bags .44 → .49, hats .49 → .55. The kind of garment stays as good as before.
Statistics of which colours people wear together were tried as well and changed nothing.

**What did not work.** Predicting which garment completes an outfit never beat "suggest what is always popular"
(colour .38 for popular, .36 for ridge, .29 for retrieval, .21 for chance). That is why every outfit copies a real look.

## Why products are not in the knowledge graph

They would add about 318,000 triples to a graph of 28,391, most of them prices and stock that expire within
days, and 24% of the brands have a single item. So the graph keeps what lasts and the shop is asked live: a house's
page shows how many pieces are in the shops, the price range and the share on sale.

The catalogue does show which labels the graph is missing. These have 60 or more items in stock and no entry:
Dsquared2, Drôle de Monsieur, MISBHV, P.A.R.O.S.H., Autry, Gallery Dept., Rag & Bone, Saucony, Frame, Zimmermann,
Stuart Weitzman, VTMNTS, On, Thom Browne, Mizuno, ROTATE, Sandro, Just Cavalli.

## Limits

- Prices are as old as the last scrape. Every card shows the date, in red after a week.
- Colours can still land on the wrong garment, mostly under coloured runway light. With the garment segmenter installed
  every garment is measured on its own; crops (`experiments/shop_crops.py`) may help further and stay off until measured.
- A photo that is not an outfit counts through its colours, and through its feeling only if the vision model runs. How much
  that feeling should weigh was set by judgement, not measured.
- "was" prices come from the shops. A drop is called one only if the radar saw the higher price itself.
- Without torch, text search uses only filters, literal words and about 1,400 fashion words embedded earlier.
