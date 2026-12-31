"""The steel of the Auckland Harbour Bridge and its piers, over the decks that src/layers.py makes. All places and heights measured in the laser survey (class 17); sizes of the members are by eye from its points."""
import numpy as np
O, U = np.array([-1433.02, 2543.23]), np.array([.46290, .88641]); W = np.array([-U[1], U[0]])          # start of the bridge in the south, along it, to its left
TOP = np.array([(610, 41.4), (625, 42.2), (640, 44.9), (655, 48.4), (670, 52.2), (685, 55.8), (700, 59.0), (715, 60.8), (730, 62.3), (745, 63.3), (760, 63.9), (775, 64.3), (790, 64.4), (805, 64.4), (820, 64.3), (835, 63.9), (850, 63.3), (865, 62.3), (880, 60.8), (895, 58.9), (910, 56.0), (925, 52.1), (940, 48.5), (955, 45.0), (970, 42.3), (985, 41.4)])      # metres along, height of the upper chord
FEET = np.array([(600, 39.7), (650, 42.2), (700, 44.6), (750, 46.3), (797, 46.8), (850, 46.0), (900, 44.5), (950, 42.0), (1000, 39.4)])                                     # the deck between the trusses
MID, PANEL = 797.5, 15.25                          # crown, metres from one upright to the next; every second one ends in a peak of the bracing
PIER = [(157., 8.), (375., 27.), (498., 33.5), (675.5, 43.), (919.5, 42.), (1000., 38.)]                # metres along, about the deck's height


def side(s, left): return -1.5 - (s - 100) * .0218 + (4.7 if left else -10.) - .0022 * (s - 700)     # the trusses run a little askew to the line O-U
def at(s, left, z): return np.r_[O + U * s + W * side(s, left), z]


def build(B):
    """B: the builder (src/build.py), for its materials and shapes."""
    G = B.colour('bridge_grey', (128, 134, 134), .55); up = lambda s: float(np.interp(s, *TOP.T)) - .4; low = lambda s: float(np.interp(s, *FEET.T)) + .3; n = 0; K = np.arange(-10, 11); S = MID + K * PANEL
    for left in (True, False):
        for a, b in zip(S, S[1:]): B.box(at(a, left, up(a)), at(b, left, up(b)), .42, G, 'wall' if min(up(a) - low(a), up(b) - low(b)) < 3 else None); B.box(at(a, left, low(a)), at(b, left, low(b)), .3, G, 'wall')
        for e, i in ((S[0], 0), (S[-1], 1)): q = 612. if i == 0 else 983.; B.box(at(q, left, up(q) - .6), at(e, left, up(e)), .42, G, 'wall')
        for k, s in zip(K, S):
            if up(s) - low(s) < 2: continue
            B.box(at(s, left, low(s)), at(s, left, up(s)), .16, G, 'wall'); n += 1
            for t, h in ((s - PANEL, k - 1), (s + PANEL, k + 1)):          # the bracing: from a peak at every odd upright down to its neighbours
                if k % 2 and S[0] <= t <= S[-1]: B.box(at(s, left, up(s)), at(t, left, low(t)), .24, G, 'wall')
    for k, s in zip(K, S):                          # overhead, only where a lorry fits below
        if up(s) - low(s) < 8: continue
        a, b = at(s, True, up(s)), at(s, False, up(s)); B.box(a, b, .22, G)
        c, d = a - (0, 0, 3.4), b - (0, 0, 3.4); B.box(c, d, .14, G) if up(s) - low(s) > 11 else None
        if k < K[-1] and up(s + PANEL) - low(s + PANEL) >= 8: e, f = at(s + PANEL, True, up(s + PANEL)), at(s + PANEL, False, up(s + PANEL)); B.box(a, f, .1, G); B.box(b, e, .1, G)
    for left in (True, False): B.box(at(MID, left, up(MID)), at(MID, left, 75.), .07, B.WHITE)            # flagpoles
    for s, h in PIER:
        for left in (True, False):                   # two shafts under each pair of girders, and a cap
            for o in ((3., -3.) if s < 1000 else (0.,)): c = at(s, left, 0)[:2] + W * ((8. if left else -7.) + 0 * o) * .6 + U * o * .5; B.box(np.r_[c, -4.], np.r_[c, h - 6.], 1.3, B.CONC)
        a, b = at(s, True, h - 5.), at(s, False, h - 5.); w = (b - a) / np.linalg.norm(b - a); B.box(a - w * 9, b + w * 9, 1.4, B.CONC)
    B.lap(f'Harbour Bridge: {n} uprights, {len(PIER)} piers')
