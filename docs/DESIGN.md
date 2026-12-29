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

## Decisions

| Decision | Reason |
|---|---|
| A thread means "feeds" | An outfit is dressed from everything threaded into it, and follows when that changes. |
| Pictures lie bare on the wall, controls get white paper | The eye goes to the clothes first; paper means "you can work with this". |
| Red is only for the thread and the main action | One meaning per colour. |
| A cool grey wall, garments on a lighter grey, multiplied | Photos of 34 shops on white melt into one background. |
| Bodoni Moda from 20 px up, Archivo from 13 px up | The hairlines of a Didone break at small sizes. |
| One input, routed by rules | Instant, and a wrong guess is one click to correct. |
| Limits shown as removable words | The user sees why the outfit looks the way it does. |
| Hard facts only from checked sources | 259 of the 374 founder statements in the graph rest only on text read by a model. |

Trackpad: two fingers move, pinch zooms. Delete removes, Cmd+Z undoes, Esc closes.

## Next, in order of value

1. Watch one person who has never seen it make an outfit without help.
2. Measure garment crops (`experiments/shop_crops.py`) so that colours stop moving between garments.
3. Clean the unchecked statements of the graph instead of hiding them.
4. A printable lookbook page from a finished board.
