"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Registry of hard-set generator families. ENABLED holds families whose solver reproduces every
  train and test pair of the real public-eval puzzle (gate.py re-checks this before any build).
  da515329 (spiral), 7b80bb43 (repair the lines), 446ef5d2 (jigsaw) and 9bbf930d (marble corridors), notes tagged
  'read', were
  coded and gated on 19-Oct-2026 and are enabled.
  WAITING lists the hard-set puzzles with no generator yet and why: 'read' notes need a solver that
  passes the gate first; 'partial' notes must not drive a generator at all (plan section 3). The four
  never-solved tasks from Jack Cole's Unsolved Atlas are listed too: hard test only, never trained on.
  b9e38dc0 from that atlas (spill) was coded and gated on 19-Oct-2026 and is enabled.
SRP/DRY check: Pass - one table; the notes themselves live in arc-explainer shared/arc2HardSet.ts.
"""
from __future__ import annotations

from ..common import Family
from .corridors import FAMILY as CORRIDORS
from .jigsaw import FAMILY as JIGSAW
from .marble_maze import FAMILY as MARBLE_MAZE
from .onion_rooms import FAMILY as ONION_ROOMS
from .repair_lines import FAMILY as REPAIR_LINES
from .spill import FAMILY as SPILL
from .spiral import FAMILY as SPIRAL
from .torn_picture import FAMILY as TORN_PICTURE

ENABLED: dict[str, Family] = {f.name: f for f in (MARBLE_MAZE, TORN_PICTURE, ONION_ROOMS, SPIRAL, REPAIR_LINES, JIGSAW, CORRIDORS, SPILL)}

# id -> (nickname, note status, what has to happen before a generator may exist)
WAITING: dict[str, tuple[str, str, str]] = {
    "8b7bacbf": ("Fill the chain", "partial", "solver must fix the corner-touch link rule and pass all six pairs"),
    "e12f9a14": ("Leaky boxes", "read", "partly coded 19-Oct: leaks that would meet or cross bend into their summed direction (two slants -> straight, slant + straight -> a two-up-one-over staircase) and run side by side; boxes cut by the grid edge leak too; but one corner hole in train[2] does not leak and no rule found explains it; 3 of 6 pairs reproduced"),
    "195c6913": ("Follow the trail", "read", "partly coded 19-Oct: recipe = 2x2 blocks top-left, edge mark = the lone 2x2 block; each trail walks from a left-edge marker repeating the recipe, marks the outside cell it hits and turns alternately up and right, stopping when that turn is blocked; 2 of 5 pairs reproduced; one test trail stops with its turn open, unexplained"),
    "abc82100": ("Color keys", "partial", "no generator: spray extent not pinned down"),
    "5545f144": ("Dot panels", "partial", "no generator: selection rule unknown; 19-Oct look: the kept shape is not simply the one every panel shares"),
    "d35bdbdc": ("Boxes eat boxes", "partial", "19-Oct: each box points to the box whose frame is its middle colour; walking each chain from its start, every other box eats the next and takes its middle colour, leftovers vanish - fits all 3 train pairs but 0 of 3 tests, which add plus-shaped boxes and need the grey wire to pick the pairs; not coded"),
    "88bcf3b4": ("Swing the tail", "partial", "no generator: free-tail bends unknown; 19-Oct look: the new tail is not a mirror and changes length as it hugs the other object"),
    "a32d8b75": ("Wallpaper stamps", "partial", "no generator: stamp assignment unknown"),
    "21897d95": ("Pass the color along", "partial", "no generator: arrow direction after the turn unknown (looked at again 19-Oct, not attempted)"),
    "faa9f03d": ("Roads", "partial", "no generator: crossing winner unknown (looked at again 19-Oct, not attempted)"),
    "2b83f449": ("Strike through", "partial", "no generator: end-cap rows unknown"),
    # Jack Cole's atlas extras (never solved by his runs or the frontier harness); b9e38dc0 is enabled (spill)
    "de809cff": ("Ringed holes", "atlas", "partly coded 19-Oct: a background hole inside one of two colour regions becomes an 8 ringed 3x3 by the other region's colour; lone specks are repainted to their surroundings; 2 of 3 pairs reproduced; which cell of a speck cluster is the stray one is unresolved"),
    "4e34c42c": ("Strip joins", "atlas", "19-Oct look: pieces join into one strip where an end column of one equals an end column of the next, some pieces turned, one piece redundant; not coded"),
    "16b78196": ("Docking", "atlas", "19-Oct look: loose shapes slot into the notches of a wide band and stack onto each other; not coded"),
}

# The eighteen hard-set puzzles (arc.markbarney.net/api/arc2/hard-set, read 19-Oct-2026) and the four
# never-solved tasks Jack's atlas adds. All are public eval, so leakage.py rejects anything near them
# like every other eval task; these lists only split the ruler's report.
HARD_SET = (
    "13e47133", "269e22fb", "88e364bc", "abc82100", "8b7bacbf", "da515329",
    "d35bdbdc", "88bcf3b4", "e12f9a14", "9bbf930d",
    "2b83f449", "446ef5d2", "195c6913", "faa9f03d", "21897d95", "5545f144", "7b80bb43", "a32d8b75",
)
JACK_ATLAS_EXTRA = ("16b78196", "4e34c42c", "b9e38dc0", "de809cff")
