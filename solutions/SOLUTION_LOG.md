# Solution log

One recorded run of `childai_solver.py`, easy to hard. Suite score for this run:

| Section | Passed |
|---|---|
| classic | 72/72 |
| blind | 25/25 |
| fog | 23/25 |
| trap | 20/20 |
| **total** | **140/142** |

This run was on the lucky side. Over 12 repeat runs fog scored 20-23/25 (most often
21), always losing only Mega Maze credits, so expect 137-140 in total.

Run it with `pip install minigrid==3.0.0 gymnasium`, then
`python challenge.py suite childai_solver`. (minigrid 3.3.0 rejects
`BabyAI-Unlock-v0`, which fails 8 instances.)

## Notes

- **Method**: A* over macros (walk, pick up, drop, unlock, satisfy sub-goal) with
  exact BFS walking costs. Fog adds a map built from the 7x7 view and
  nearest-frontier exploration.
- **Fog: Mega Maze** scores lower than the solver's own result. The env returned
  `done` with positive reward on all 5 instances, but the suite's credit varies
  between runs. `BabyAI-NightmareMaze-v0` builds a different layout on each reset
  with the same seed, so the likely cause is the suite replaying the actions on a
  different maze. That is inferred from behaviour; the harness source was not read.
- Tests marked "layout varies per run" have the same seed problem, so their action
  strings below will not replay.
- `obs['image']` is indexed `[view_x][view_y]` (agent at `[3][6]`), transposed from
  CLAUDE.md and `decode_obs`.

Key: `L` left, `R` right, `F` forward, `P` pickup, `D` drop, `T` toggle.
Full action names are in `solutions.json`.

## Classic: 72/72

### GoTo Simple: 3/3

1. *go to the red ball* (3 steps) `LLF`
2. *go to the red ball* (5 steps) `LFFLF`
3. *go to the red ball* (5 steps) `FFFFL`

### GoTo Object: 3/3

1. *go to the yellow key* (3 steps) `LLF`
2. *go to the blue ball* (5 steps) `LFFLF`
3. *go to the grey key* (5 steps) `FFFFL`

### GoTo Local: 3/3

1. *go to the yellow key* (3 steps) `LLF`
2. *go to the grey ball* (9 steps) `LFLFFFFLF`
3. *go to a green box* (8 steps) `FFFFFLFF`

### GoTo Red/Blue: 3/3

1. *go to the red ball* (3 steps) `LFL`
2. *go to the blue ball* (4 steps) `RFFF`
3. *go to the blue ball* (5 steps) `FFRFF`

### Open Door: 3/3

1. *open a door on your left* (5 steps) `LFFLT`
2. *open the yellow door* (6 steps) `FLFFFT`
3. *open the blue door* (5 steps) `LFLFT`

### Open Colored Door: 3/3

1. *open the red door* (10 steps) `LLFFFFLFFT`
2. *open the yellow door* (10 steps) `LFFFLFFFFT`
3. *open the blue door* (7 steps) `LFLFFFT`

### Pickup: 3/3

1. *pick up the red ball* (11 steps) `LLFRFFFFLFP`
2. *pick up the key on your left* (6 steps) `FFFLFP`
3. *pick up the red ball* (9 steps) `RFFRFFLFP`

### Pickup + Distractors: 3/3

1. *pick up a box* (6 steps) `LLFFFP`
2. *pick up the grey key* (4 steps) `RFRP`
3. *pick up the red key* (6 steps) `RFFLFP`

### Put Next To: 3/3

1. *put the purple ball next to the grey box* (7 steps) `RFFLPLD`
2. *put the green key next to the blue ball* (8 steps) `RFRPFRFD`
3. *put the purple box next to the purple ball* (11 steps) `RFRFFLPFLLD`

### GoTo Maze (Open): 3/3

1. *go to the purple ball* (28 steps) `FFFFRFFFFFFFRFFLFFFFFFFFFRFF`
2. *go to the grey key* (36 steps) `LFLFFFLFFFFFFFFFFRFFFFFFFFFLFFFFFFFR`
3. *go to the yellow ball* (18 steps) `LLFFFFFFRFFFFFFLFF`

### Unlock Door: 3/3

1. *open the red door* (29 steps) `RTFFFFFFFLFFPLLFFLTFFFFFLFFFT`
2. *open a yellow door* (37 steps) `FRPLLFLFFFTFFRFLFFFFFRFTFFFFFFRFFFFFT`
3. *open the red door* (55 steps) `FFFLFTFFFFLFFFFFTFFRFLFRFFTFFFFFFFLFPLFFFFRFFFTFFFFFLFT`

### Unlock + Pickup: 3/3

1. *pick up the red box* (21 steps) `LFPLFFRFTFFFFRFFDLFRP`
2. *pick up the purple box* (18 steps) `LFLPFRFFTRDLFFFLFP`
3. *pick up the blue box* (20 steps) `FFRFPRFFTRDLFFFFFLFP`

### GoTo Maze (Closed): 3/3

1. *go to the purple ball* (30 steps) `FFFFRFFFFFTFFRFFLFFFFFTFFFFRFF`
2. *go to the grey key* (40 steps) `LFLFTFFLFFFTFFFFFFFRFFFFFTFFFFLTFFFFFFFR`
3. *go to the yellow ball* (20 steps) `LLFFFTFFFRFTFFFFFLFF`

### Key Corridor: 3/3

1. *pick up the ball* (48 steps) `FFFFFFFFFLTFFFLPLFFFRFFFFFFFFFFFFFLFFFTFFFFDLFRP`
2. *pick up the ball* (33 steps) `LFFFFLFTFFFLPLFFFRFFFFFLFFFTLDRFP`
3. *pick up the ball* (39 steps) `FFFFRFTFFRPRFFLFFFFFFFFFFRFFFTRDLFFFLFP`

### Blocked Unlock: 3/3

1. *pick up the box* (28 steps) `LLFPLLFRDRFLPRFRTFFDRFFFLFFP`
2. *pick up the box* (25 steps) `RFFFRFPFDRFRPRFTFFLFDRFLP`
3. *pick up the box* (25 steps) `FLFPLDLFLPLFFTRDLFFFFFLFP`

### Boss (No Unlock): 3/3

1. *put the blue key next to a ball* (7 steps) `LFPLFFD`
2. *go to the purple box behind you* (3 steps) `RFR`
3. *pick up the ball on your left and put the purple key next to the blue key* (101 steps) `FFLFFPDLLFRFFFFFTFFFFFFLFTFFFLFFRFFFFTFFRFLFFFFFRFFTFFRFFFLFFFFFRFFTFFRFFPLLFFLFFFLFFRFFFFLFFFFFFFLFD`

### Boss Level: 3/3

1. *put the blue key next to a ball* (7 steps) `LFPLFFD`
2. *go to the purple box behind you* (3 steps) `RFR`
3. *pick up a green box and put a grey box next to the green door* (51 steps) `LLFLFTFFFFFFLFFFTFFFFFFRFTFFFLPRDRFFLPLFFLFFFFLFFFD`

### Nightmare: Key Chain: 3/3 (layout varies per run)

1. *pick up the yellow ball* (50 steps) `RFRPRFRFFTFFFFRFDLFLPLLFLTFFFDLFRFFRPLTLDRFFFFFLFP`
2. *pick up the red ball* (44 steps) `RFFPLFLFFTFFFDLFRPFFRFLTFFDLFPRFFFTFFFFDLFRP`
3. *pick up the red ball* (55 steps) `FLPLFRFFFTFFFDLFRFFRPLLFRTFFFFRFFDRFRPRFFRFLTFFDLFRFFRP`

### Nightmare: Mega Maze: 3/3 (layout varies per run)

1. *go to the red ball* (42 steps) `FTFFFFLTFFFFRFTFFFFLFTFFRFLFFFTFFFFRTFFFRF`
2. *go to the red ball* (46 steps) `LLFFLFFFTFFRFTFFFFLFFFTFFFFFRFTFFFFLTFFRFTFFFF`
3. *go to the red ball* (45 steps) `RFFLTFFLFFRFFFTFFLFTFFFFRFFFTFFFLFTFFFFFTFFRF`

### Nightmare: Backtrack: 3/3 (layout varies per run)

1. *pick up the blue ball* (54 steps) `RFRTFFLFRFFFTFFFPLLFFFLFRFFFFFLFRFFFTFFRFFFLFFFTFFDLFP`
2. *pick up the blue ball* (58 steps) `FLFFFTFFRFLFFFTFFLPLFFRFLFFFFFRFLFFFTFFLFFFRFFFTFFFFRDRFLP`
3. *pick up the blue ball* (62 steps) `FRFFLTFFLFFRFFFTFFFRFPLLFLFFFFFLFFRFFFRFFFLFFFTFFLFFRFFFTLDRFP`

### Nightmare: Compound: 3/3

1. *put the blue ball next to the green box, then pick up the red key* (35 steps) `FFLPLFRFTFFFFFLDLFFFFFRFFFLFFFFTFFP`
2. *put the blue ball next to the green box, then pick up the red key* (42 steps) `LFFFFLFFPLLFLTFFLFDLLFRFFRFLFFFFTFFFFFFLFP`
3. *put the blue ball next to the green box, then pick up the red key* (45 steps) `FLFFFPLLFFFRFTFFFFFRDRFFFFFLFFFRFFFFTFFFFFRFP`

### Impossible: Labyrinth: 3/3

1. *go to the red ball* (70 steps) `LLFFLFRTFFFFLTFFFFTFFFRTFFFFLFRTFFFFLTFFFFLFRTFFFFRFTFFFLTFFRFLFRTFFFL`
2. *go to the red ball* (61 steps) `LLTFFRFTFFLFRFFTFFLFTFFFRFFLFTFFFRTFFFLFTFFFFTFFFFRFTFFFFTFFF`
3. *go to the red ball* (63 steps) `LTFFFLTFFLFRFFTFFRFFLFFRTFFFFTFFFFLTFFFRTFFFLFTFFFFRFTFFFLTFFFL`

### Ultra: The Gauntlet: 3/3 (layout varies per run)

1. *put the red ball next to the blue box, then pick up the green ball* (309 steps) `FRPRFFFRFTRDRFFFLPLFFFFFRFLDPRDLFLPFRFFTRDRFFFLFPLLFRFFFFFRFDPFLFFDRFRFPRFFFRFFTLLDLFPRFFRFLFFFFFFLFFFTFFDLFFPRFFRFFTLFTFFFFLDLFFFFFPLLFFFFLFFRDLLPRFRFLTLFLFDLPFLFFFDLLFFFPLLFFFRFTFFFFLFFFTLLFFDRFLFRFFFFRPRFFFFLFDRFLFFFPLLFDLFRFFRFFRPRFFLFFLFRFFFFDLLFFFFLFRFFRFFLFRFFFFLFFFFFRFFFFFFFFFFFFRFFFFFRFLFFFLFRFFFFRP`
2. *put the red ball next to the blue box, then pick up the green ball* (194 steps) `LLFPRFLFFTRDLLPRFFFFFRDLLFPRTLDLLFPLLFRFFFFFRFFTFFDLLFFLFFPRFFRFFTRFFFFRFDLFFPRFFRFFLTLFDLLFLFPLLFRFLFRFLFFRFTFFFFFTFFFLTLFFFFFFFFDLFRFFRPRFFLFRFFFFFFFFLFFFFLDLFFFFRFFFFFFFFLFRFFRFLFFFFFRFFFFFLP`
3. *put the red ball next to the blue box, then pick up the green ball* (314 steps) `LFFPLLFFRTLLDLFFFRFPLLFLFFFRFFFRFFDLFRPLLFFRFTRDRFFLFFPLLFFRFFFFRFDPFLFFDRFRFPLLFFTLLFDRFRPLFFLFFFFFLFFLFRFTFFRFFLFDLFRFFRPRFFFRFLFFLFRFFFRFFFRFFFTFFLFFFRFFFTFFFFFTFFFFFLTLFFFFFFFFFFFFLFFDRFLFRFFFFFLFFFLFFLFRFFFRFFLFPLLFRFFLFFLFRFFFRFFFRFFFFFLFFFRFFFFFFFFFFFFFLFFLFRFFDRFRFFFFRFFFFFFFFFFFFFLFFFRFFFRFFRFLFFFFFFLFFP`

### Ultra: Labyrinth+: 3/3 (layout varies per run)

1. *put the red ball next to the blue box, then pick up the yellow ball* (139 steps) `LFLFPLFFTFFLFTFFRFFLFRTFFFFTFFFFTFFLFRFFLTFFLFRFFTFFFFRFTFFFLTFFLFTFFRFLFFRFTFFFRDPLDRFPRDRFRPRFFTFDLLFFFTFFRFLFPFTFFFFLFDRTFFLFRFFRFLTFFRP`
2. *put the red ball next to the blue box, then pick up the yellow ball* (121 steps) `LFFLPLFLFTRDRFPLLFFFFFTFFLFRFFTFFRFFLFFRTFFLTFFRFLFFRFTFFLTFFRFFTFFFLFFRFTFFFFTFFFFRDRFFFFFFFFFLFFRFFFFFTFFFFRFFLTFFFFLFP`
3. *put the red ball next to the blue box, then pick up the yellow ball* (159 steps) `FRPLFRFTFFFFLTFFFFRTFFFRFLFTFFFFRFTFFFFLTFFLFFRFFRFLTFFFFLFTFFLFRFFLFTFFRTFFFFLFFTFFFRTFFFFTFFRFLFFRTFFFLTFFRFLFRTFDLLFLFRFFRFLTFFRFLFFTFFLFRFFTFFLFRFFRFLTFFLP`

## Blind: 25/25

### Blind: Maze Navigation: 5/5

1. *go to the purple ball* (30 steps) `FFFFRFFFFFTFFRFFLFFFFFTFFFFRFF`
2. *go to the grey key* (40 steps) `LFLFTFFLFFFTFFFFFFFRFFFFFTFFFFLTFFFFFFFR`
3. *go to the yellow ball* (20 steps) `LLFFFTFFFRFTFFFFFLFF`
4. *go to the blue ball* (15 steps) `RFFRFFFTFFFFFRF`
5. *go to the grey ball* (7 steps) `RTFFFRF`

### Blind: Unlock + Pickup: 5/5

1. *pick up the red box* (21 steps) `LFPLFFRFTFFFFRFFDLFRP`
2. *pick up the purple box* (18 steps) `LFLPFRFFTRDLFFFLFP`
3. *pick up the blue box* (20 steps) `FFRFPRFFTRDLFFFFFLFP`
4. *pick up the purple box* (16 steps) `FLPLFFLTLDRFFFFP`
5. *pick up the yellow box* (18 steps) `FLFFPLFTRDLFFFFLFP`

### Blind: Key Chain: 5/5 (layout varies per run)

1. *pick up the green ball* (50 steps) `RFRPRFRFFTFFFFRFDLFLPLLFLTFFFDLFRFFRPLTLDRFFFFFLFP`
2. *pick up the yellow ball* (44 steps) `RFFPLFLFFTFFFDLFRPFFRFLTFFDLFPRFFFTFFFFDLFRP`
3. *pick up the red ball* (55 steps) `FLPLFRFFFTFFFDLFRFFRPLLFRTFFFFRFFDRFRPRFFRFLTFFDLFRFFRP`
4. *pick up the red ball* (52 steps) `FFRFFPLLFRTFFFFRDLLPRFRFLTFFDLFRFFPRFFLFTFFFLFFDRFLP`
5. *pick up the yellow ball* (47 steps) `RFRPLFTLDRFFLPLLFLFFFTLDRFFLFFPLLFLFFFTLDRFFLFP`

### Blind: Compound Mission: 5/5

1. *put the blue ball next to the green box, then pick up the red key* (35 steps) `FFLPLFRFTFFFFFLDLFFFFFRFFFLFFFFTFFP`
2. *put the blue ball next to the green box, then pick up the red key* (42 steps) `LFFFFLFFPLLFLTFFLFDLLFRFFRFLFFFFTFFFFFFLFP`
3. *put the blue ball next to the green box, then pick up the red key* (45 steps) `FLFFFPLLFFFRFTFFFFFRDRFFFFFLFFFRFFFFTFFFFFRFP`
4. *put the blue ball next to the green box, then pick up the red key* (33 steps) `FFRPRFFTFFFFDLLFFFFLFFRFFFFTFFRFP`
5. *put the blue ball next to the green box, then pick up the red key* (36 steps) `FPRFFFFLFTFFFFLDLFFFFRFFLFFFFTFFFLFP`

### Blind: Labyrinth: 5/5

1. *go to the red ball* (70 steps) `LLFFLFRTFFFFLTFFFFTFFFRTFFFFLFRTFFFFLTFFFFLFRTFFFFRFTFFFLTFFRFLFRTFFFL`
2. *go to the red ball* (61 steps) `LLTFFRFTFFLFRFFTFFLFTFFFRFFLFTFFFRTFFFLFTFFFFTFFFFRFTFFFFTFFF`
3. *go to the red ball* (63 steps) `LTFFFLTFFLFRFFTFFRFFLFFRTFFFFTFFFFLTFFFRTFFFLFTFFFFRFTFFFLTFFFL`
4. *go to the red ball* (56 steps) `RFFRTFFFFTFFLTFFFFTFFRFLFFTFFFFTFFRFTFFFFLFFTFFRTFFFFTFF`
5. *go to the red ball* (57 steps) `LTFFLTFFRFLFFTFFRFTFFFFTFFFFTFFFLFFTFFRFLFRTFFFFLFTFFFFTF`

## Fog: 23/25

### Fog: GoTo Object: 5/5

1. *go to the yellow key* (3 steps) `LLF`
2. *go to the blue ball* (5 steps) `LFFLF`
3. *go to the grey key* (9 steps) `LLLLFFFFL`
4. *go to the red box* (5 steps) `LLLFL`
5. *go to the purple key* (8 steps) `LLLFFFFL`

### Fog: Maze Navigation: 5/5

1. *go to the purple ball* (65 steps) `LLLLFFFFTRLFFFFRFFFFLFFRFTFFLFTFFRRFFFFFFFLFRTFFLFFFFRFFLTFFFFRFF`
2. *go to the grey key* (54 steps) `LLLLLFLFTFFLFFFTFFRLFFFLTRFRFFFFFLFTRTFFRLFFLTFFFFFFFR`
3. *go to the yellow ball* (24 steps) `LLLRFFFTLRFFFRFTFFFFFLFF`
4. *go to the blue ball* (59 steps) `LLLLFLTFFLFFFFRFFFLTFFLRFFFFFTLRFFFFLLFRFFFTFFRLFFLFTFFFFLF`
5. *go to the grey ball* (9 steps) `LLLTFFFRF`

### Fog: Unlock Door: 5/5

1. *open the red door* (41 steps) `LLLTLRFFFFLRFFFTFFLLFFRFFPLLFFLFFFFFLFFFT`
2. *open a yellow door* (95 steps) `LLLLLFLFFTFFLRFFFFLLLFLFRFTFFRFFFFFLLFFFFFLFFLFRFFLFFFFFFFFFRFPLLFLFFFFFRFLFFFFFRFFFFFFFRFFFFFT`
3. *open the red door* (117 steps) `LLLLLFLFFTFFLFFFFRRFFFLFFFFFTFFLFFFRRFFFRFFLFRFFFFFFFFFFFFLTFFLFFFFRFFLFTFFRFLFRFFTFFLFFFFRFLTRFFFFRFPRFFFFRFFFFFFLFT`
4. *open a purple door* (74 steps) `LLLLLFRTLLFFFRFTFFRFFFLLFFFLFFFFFFFTFFLRFLFFFTFFRLFFLFTFFRLFFFFRFFFTFFFLFT`
5. *open a red door* (23 steps) `LLLFRFLFFTFFRLLFFTFFFLT`

### Fog: Mega Maze: 3/5 (layout varies per run)

1. *go to the red ball* (71 steps) `LLLLFTFFRLFFLTFFFLFFTRFFTFFRLFFFLTFFFFRTFFRFFTFFLFFFRFFFTFFRFLFFFTFFFRF`
2. *go to the red ball* (87 steps) `LLLFFRFFFTLLFRFTFFRFTFFLFFFRFFFTFFRLFLTLLFFFTLLFRFFTFFFLFFTLLFFFLFFRTRFFRFFFFFRFFLFFFTF`
3. *go to the red ball* (139 steps) `LLLFFLTFFFLFFRFFTLFTFFLRFFFRTFFFLTFFLFTFFRFFFTFFRTLLFFFTFFFLTLLLLFFLFRFFFTFFFRLFLTFFLFFRFFFFFRFLFFFTFFFLFTRFFRFFFTLLFLFFRFFFFLFRFFFRFLTFFRF`
4. *go to the red ball* (113 steps) `LLLLLFRFFTLFTFFLRFFRTLLFRFTFFFFFTRFTFFFFFLTLLFLTFFFFFTLLFRFTLFLFFFTFFFFLFFTRFTFFFLTLFFFLFFRFFFFFRFLFFFFFFFRFTFFRF`
5. *go to the red ball* (71 steps) `LLLLRFRTFFRLFFLTFFLFFTFFRLFFFRFFFTFFRLFRFFFTFFLFFTFFLTLLLFFRFFFTFFFFFTF`

### Fog: Labyrinth: 5/5

1. *go to the red ball* (237 steps) `LLLFTFFFRFFTFFLFRFFTLTLLFFTFFLTFFFFTFFFFTFFLTRFFTFFLTLFFFFFFFRTFFLFRFFTFFFFLTLLFFLTFFRTFFFFTRTFFLTLFFFFTFFLFRFFTLFTFFRTFFLFFTFFFLTFFFFTFFRFTFFFFTRTFFLTLLFLFFTLFLFFFFRFFFLFFTRFRFFTFFRFLFFLFRTRFRFFLFFFLFRFFTFFRFLFFTFFLFFRFFFFFLFFRFLFRTFFFL`
2. *go to the red ball* (89 steps) `LLTLRFFRFTFFRTFFLFFTFFFFTFFLTFFLTLFFFLFFTFFFFTLFTFFFFTRTFFLTFFFFTFFLTRFFTFFLTLLFLFFTFFFFR`
3. *go to the red ball* (82 steps) `LLLLLTFFFLTLLFFLFTFFFFTFFFFTFFFLFFTFFRFTFFFRTLLFFLFRTFFLTRFFTFFRFFLFFTFFLFRFFTFFFL`
4. *go to the red ball* (219 steps) `LLLFFTRTFFLTRFFTFFLTFFFFTFFRFFTLLFRFFTFFFFTFFRFTFFFRTFFLFTFFRFFTFFFFTLLFRFFTFFRFTLLFFTLLFFFFLFRFFTFFRFTFFLFFRFFTFFRFFTLLFRFFTFFRFLFFFFFFRFFFFTFFLTLLFLFFTFFFFTLFTLLFLFFFFTLFTFFFFRTRFFFFFLFFRFTFFFLFFRFTFFFRFFLFTFFFRTLFTFF`
5. *go to the red ball* (83 steps) `LLLLLTFFLTFFLTLLFLFFTRFTFFFFTFFLTFFLTLLFFTFFRTLFLFFTLLFLFTFFRFTLLFFTFFRFFLFFTFFFFTF`

## Trap: 20/20

### Trap: Red Herring: 5/5 (layout varies per run)

1. *pick up the green ball* (21 steps) `LLFFLFPRFRFTRDLFFRFFP`
2. *pick up the green ball* (23 steps) `RFFFRFFPRFFRFFFTRDLFFLP`
3. *pick up the green ball* (24 steps) `FFRFFPRFFLFFTFFLFFFDRFLP`
4. *pick up the grey ball* (20 steps) `FRFPLLFLFFTFFLDRFFLP`
5. *pick up the green ball* (20 steps) `LLFFFFRFFPLTRDLFFFFP`

### Trap: Shuttle: 5/5 (layout varies per run)

1. *put the yellow ball next to the purple box* (51 steps) `FFLPLFFTRDLFFRPFLFFFTLLFDRFLFFFFRFPLLFLFFFFRFLFFFFD`
2. *put the red ball next to the blue box* (54 steps) `FLPRFLFTLDLFFFRFPLLFLFFFFFFLFFDRFPLFRFTRDRFPLLFFFFFFRD`
3. *put the blue ball next to the red box* (57 steps) `FLPFDRPLLFRFLTLFDLFLPFLFFFFFDRFLPLFFFRFTLLFDLFFLPLFFRFFFD`
4. *put the green ball next to the blue box* (58 steps) `FLPLFFLFTLDRFFPLFFFRFFFTLLFDLFFFRFFFFFPLLFFFFFLFFFRFFFFRFD`
5. *put the green ball next to the purple box* (51 steps) `LFFFLPFFFRTRFRFDLFRPRFFRFFFFRFFDLFRPLFTRDRFFLPLFFFD`

### Trap: One-Way Corridor: 5/5 (layout varies per run)

1. *pick up the yellow ball* (47 steps) `RFFFRPLLFLFFFTFFFDLFRFFRPLTLDRFFFPRFLFFTFFDRFLP`
2. *pick up the grey ball* (50 steps) `RFFPLFLFFTFFLFDRFPFRFLFTRDLFFLFPFRFFRFLFTFFFFDLFRP`
3. *pick up the red ball* (55 steps) `FLPLFRFFFTLDRFFLFRFFFRPLLFRTLLDLLFFFRPFFFLFFTFFDLFRFFRP`
4. *pick up the red ball* (51 steps) `FFFRPRFFFTLDRFFLFRFFPRFFFLFTFFFFDLFFPLLFLFTLDRFFLFP`
5. *pick up the green ball* (44 steps) `RFRFPLFFTLDRFFFPFFTFFRDLFRFFRPLLFFTLDRFFFFLP`

### Trap: Tight Labyrinth: 5/5

1. *go to the red ball* (60 steps) `RFTFFRFLFFTFFFFTFFFFRFTFFFFTFFFLTFFRFTFFFFLFFTFFFRTFFFFTFFFL`
2. *go to the red ball* (57 steps) `LLTFFFFTFFRFTFFLFFTFFFRFFTFFFFTFFFLFTFFFFTFFFFRFTFFFFTFFF`
3. *go to the red ball* (57 steps) `FFLTFFFFTFFFRTFFFLFTFFFFRFTFFFFTFFLTFFFFTFFFFRFFTFFFFTFFF`
4. *go to the red ball* (56 steps) `RFRTFFFFTFFLFRFFTFFFFLTFFFFTFFFFRTFFFFTFFLTFFFFTFFFFTFFF`
5. *go to the red ball* (53 steps) `LTFFFFTFFFLTFFFFTFFRFTFFFFTFFFLFFTFFFRFTFFFFLFTFFFFTF`
