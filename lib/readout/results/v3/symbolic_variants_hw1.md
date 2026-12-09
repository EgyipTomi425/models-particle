
**The variants of the hw1 distillation, protons, scored on 50,000 val showers that none of them was fitted on (the choice was made on val; the test showers were not used)**

| task | variant | size | R² vs network | share of the network's gain kept |
|---|---|---|---|---|
| energy | PySR, squared loss, at most 20 nodes | 20 | 0.553 | 35 % |
| energy | PySR, absolute loss, at most 20 nodes | 11 | 0.505 | 48 % |
| energy | PySR, absolute loss, at most 25 nodes, larger search (chosen: the reported search) | 21 | 0.563 | 54 % |
| energy | PySR, absolute loss, at most 20 nodes, more features | 13 | 0.513 | 48 % |
| energy | sparse library regression, squared loss | 8 | 0.516 | -21 % |
| energy | sparse library regression, Huber loss | 8 | 0.487 | 17 % |
| energy | baseline: linear | – | 0.318 | -97 % |
| energy | baseline: additive | – | 0.616 | 11 % |
| energy | baseline: boosted (not a formula) | – | 0.879 | 77 % |
| angle | PySR, squared loss, at most 20 nodes | 12 | 0.548 | 32 % |
| angle | PySR, absolute loss, at most 20 nodes | 17 | 0.468 | 45 % |
| angle | PySR, absolute loss, at most 25 nodes, larger search (chosen: the reported search) | 21 | 0.679 | 61 % |
| angle | PySR, absolute loss, at most 20 nodes, more features | 14 | 0.233 | 46 % |
| angle | sparse library regression, squared loss | 7 | 0.588 | 34 % |
| angle | PySR, absolute loss, at most 20 nodes, with the front-channel angle | 13 | 0.581 | 52 % |
| angle | baseline: linear | – | 0.514 | 11 % |
| angle | baseline: additive | – | 0.650 | 32 % |
| angle | baseline: boosted (not a formula) | – | 0.835 | 65 % |
