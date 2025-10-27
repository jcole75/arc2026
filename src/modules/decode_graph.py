"""Dynamic validator for ARC grid output strings."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
import string
from typing import Optional, Sequence, Set


class Stage(Enum):
    TOTAL = auto()
    HEIGHT = auto()
    WIDTH = auto()
    PALETTE = auto()
    ROW_CONTENT = auto()
    ROW_SEPARATOR = auto()
    END_READY = auto()
    DONE = auto()


HEADER_DIGITS = set(string.digits)
DEFAULT_SYMBOLS = set(string.digits)


@dataclass
class DecodeState:
    stage: Stage = Stage.TOTAL
    total_str: str = ""
    height_str: str = ""
    width_str: str = ""
    palette_str: str = ""
    expected_rows: Optional[int] = None
    expected_cols: Optional[int] = None
    total_expected: Optional[int] = None
    row_index: int = 0
    col_index: int = 0
    complete_rows: int = 0
    palette_sequence: list[str] = field(default_factory=list)
    encountered_order: list[str] = field(default_factory=list)
    encountered_set: Set[str] = field(default_factory=set)

    def copy(self) -> "DecodeState":
        return DecodeState(
            stage=self.stage,
            total_str=self.total_str,
            height_str=self.height_str,
            width_str=self.width_str,
            palette_str=self.palette_str,
            expected_rows=self.expected_rows,
            expected_cols=self.expected_cols,
            total_expected=self.total_expected,
            row_index=self.row_index,
            col_index=self.col_index,
            complete_rows=self.complete_rows,
            palette_sequence=list(self.palette_sequence),
            encountered_order=list(self.encountered_order),
            encountered_set=set(self.encountered_set),
        )


class ArcDecodeGraph:
    def __init__(
        self,
        *,
        symbol_candidates: Optional[Sequence[str]] = None,
        allow_trailing_period: bool = True,
        enforce_header_consistency: bool = True,
    ) -> None:
        char_pool: Set[str] = set(DEFAULT_SYMBOLS)
        if symbol_candidates:
            for candidate in symbol_candidates:
                if not isinstance(candidate, str):
                    continue
                for ch in candidate:
                    if ch.isdigit() or ch.isalpha():
                        char_pool.add(ch)
        self.symbol_candidates = char_pool
        self.allow_trailing_period = allow_trailing_period
        self.enforce_header_consistency = enforce_header_consistency

    def start_state(self) -> DecodeState:
        return DecodeState()

    def allowed_characters(self, state: DecodeState) -> Set[str]:
        stage = state.stage
        if stage in {Stage.TOTAL, Stage.HEIGHT, Stage.WIDTH}:
            allowed = set(HEADER_DIGITS)
            if (stage == Stage.TOTAL and state.total_str) or (stage == Stage.HEIGHT and state.height_str) or (stage == Stage.WIDTH and state.width_str):
                allowed.add(" ")
            return allowed
        if stage == Stage.PALETTE:
            allowed = set(self.symbol_candidates)
            if state.palette_str:
                allowed.add(" ")
            return allowed
        if stage == Stage.ROW_CONTENT:
            palette = set(state.palette_sequence) if state.palette_sequence else self.symbol_candidates
            return palette
        if stage == Stage.ROW_SEPARATOR:
            return {" "}
        if stage == Stage.END_READY:
            return {"."} if self.allow_trailing_period else set()
        return set()

    def is_terminal(self, state: DecodeState) -> bool:
        if state.stage not in {Stage.END_READY, Stage.DONE}:
            return False
        return len(state.encountered_order) == len(state.palette_sequence)

    def advance(self, state: DecodeState, char: str) -> Optional[DecodeState]:
        if len(char) != 1:
            raise ValueError("advance expects single character")
        if char not in self.allowed_characters(state):
            return None

        nxt = state.copy()
        stage = state.stage

        if stage == Stage.TOTAL:
            if char == " ":
                if not state.total_str:
                    return None
                nxt.stage = Stage.HEIGHT
            else:
                nxt.total_str += char
            return nxt

        if stage == Stage.HEIGHT:
            if char == " ":
                if not state.height_str:
                    return None
                nxt.stage = Stage.WIDTH
            else:
                nxt.height_str += char
            return nxt

        if stage == Stage.WIDTH:
            if char == " ":
                if not state.width_str:
                    return None
                if self.enforce_header_consistency and not self._finalize_header(nxt):
                    return None
                nxt.stage = Stage.PALETTE
            else:
                nxt.width_str += char
            return nxt

        if stage == Stage.PALETTE:
            if char == " ":
                if not state.palette_str:
                    return None
                if not nxt.palette_sequence:
                    nxt.palette_sequence = list(nxt.palette_str)
                nxt.stage = Stage.ROW_CONTENT
                nxt.row_index = 0
                nxt.col_index = 0
                nxt.encountered_order = []
                nxt.encountered_set = set()
            else:
                if char in nxt.palette_sequence:
                    return None
                nxt.palette_str += char
                nxt.palette_sequence.append(char)
            return nxt

        if stage == Stage.ROW_CONTENT:
            if char not in nxt.palette_sequence:
                return None
            if char not in nxt.encountered_set:
                expected_index = len(nxt.encountered_order)
                if expected_index >= len(nxt.palette_sequence) or char != nxt.palette_sequence[expected_index]:
                    return None
                nxt.encountered_order.append(char)
                nxt.encountered_set.add(char)
            nxt.col_index += 1
            if nxt.expected_cols is not None and nxt.col_index > nxt.expected_cols:
                return None
            if nxt.expected_cols is not None and nxt.col_index == nxt.expected_cols:
                nxt.complete_rows += 1
                if nxt.expected_rows is not None and nxt.complete_rows == nxt.expected_rows:
                    if len(nxt.encountered_order) != len(nxt.palette_sequence):
                        return None
                    nxt.stage = Stage.END_READY if self.allow_trailing_period else Stage.DONE
                else:
                    nxt.stage = Stage.ROW_SEPARATOR
                nxt.col_index = 0
                nxt.row_index += 1
            return nxt

        if stage == Stage.ROW_SEPARATOR:
            nxt.stage = Stage.ROW_CONTENT
            return nxt

        if stage == Stage.END_READY:
            nxt.stage = Stage.DONE
            return nxt

        return None

    def validate(self, text: str) -> bool:
        state = self.start_state()
        for ch in text:
            nxt = self.advance(state, ch)
            if nxt is None:
                return False
            state = nxt
        return self.is_terminal(state)

    def _finalize_header(self, state: DecodeState) -> bool:
        try:
            total_val = int(state.total_str)
            height_val = int(state.height_str)
            width_val = int(state.width_str)
        except (TypeError, ValueError):
            return False
        if height_val <= 0 or width_val <= 0 or total_val <= 0:
            return False
        expected_total = width_val * height_val + max(height_val - 1, 0)
        if expected_total != total_val:
            return False
        state.expected_rows = height_val
        state.expected_cols = width_val
        state.total_expected = expected_total
        return True


def build_arc_decode_graph(
    *,
    symbol_candidates: Optional[Sequence[str]] = None,
    allow_trailing_period: bool = True,
    enforce_header_consistency: bool = True,
) -> ArcDecodeGraph:
    return ArcDecodeGraph(
        symbol_candidates=symbol_candidates,
        allow_trailing_period=allow_trailing_period,
        enforce_header_consistency=enforce_header_consistency,
    )
