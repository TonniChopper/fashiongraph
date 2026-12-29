# The interface: a pin wall with working threads

## What was wrong

Five independent reviewers looked at the previous version (an advisory council of language models with anonymous
peer review). They agreed on most of it:

- Three products shared one screen: a shop, a chat and a whiteboard.
- The pictures were small and the frame around them loud: a black chat column, a grid, 10 px capitals.
- Tabs that only swapped examples, and an Ask / Shop switch the user had to get right.
- The knowledge graph stated false things (Prada as part of LVMH), which costs more trust than any styling can win.

They also wanted the canvas gone. It stayed, because moodboards and visual connections are the idea of the project.
The answer was to make the connections do something.

## Second round: from a grid of photos to a collage

The first pin wall was still a neat grid of runway pictures, and pinning something rearranged everything else. A
moodboard is personal and messy, so:

- **Anything goes on it**: web pictures, paintings, street photos, runway looks, clothes, colours, words, sketches, one's own
  photos. Paste, drop from any site, search one field for all of it, or type "moodboard: rainy Berlin".
- **Things behave like paper**: cut with scissors or automatically, tear, tape, overlap, turn, resize, mirror, recolour the sheet.
  Cuts keep the original, so they can be undone at any time.
- **Nothing moves by itself.** New things go where there is room. "Arrange" exists, but only on request.
- **Everything still means something.** Outfits on the board are read as outfits, other pictures as mood and colours (one
  click changes the reading), and the threaded outfit follows.
- **The interface takes its tint from the board**, so the frame never argues with the picture. Black is for actions, red for
  the thread alone.

## Decisions

| Decision | Reason |
|---|---|
| A thread means "feeds" | An outfit is dressed from everything threaded into it, and follows when that changes. |
| Pictures lie bare on the wall, controls get white paper | The eye goes to the clothes first; paper means "you can work with this". |
| Red is only for the thread | One meaning per colour. |
| Garments float on white, multiplied | Photos of 34 shops melt into one sheet. |
| Bodoni Moda from 20 px up, Archivo from 13 px up | The hairlines of a Didone break at small sizes. |
| One input, routed by rules | Instant, and a wrong guess is one click to correct. |
| Limits shown as removable words | The user sees why the outfit looks the way it does. |
| Hard facts only from checked sources | 259 of the 374 founder statements in the graph rest only on text read by a model. |

Trackpad: two fingers move, pinch zooms. Double-click writes on the wall or takes the scissors to a picture. Alt-drag copies,
Shift-drag selects, `[` and `]` change the layer, arrows nudge, Cmd+D duplicates, Cmd+Z undoes, Delete removes.

## Next, in order of value

1. Watch one person who has never seen it make an outfit without help.
2. Measure on real boards how much a mood picture should steer the clothes.
3. Clean the unchecked statements of the graph instead of hiding them.
4. A printable lookbook page from a finished board.
