"""Find-a-panel popup for the dashboard (Ctrl+F / Ctrl+Shift+F / toolbar Find).

A small frameless popup with a search box over a list of the dashboard's
panels.  Typing filters and ranks the list; Up / Down move the selection,
Enter (or a click) brings the chosen panel to the front, Esc closes.

Matching (:func:`rank_panels`) is case-insensitive and forgiving: every word
typed must match the panel's label or id, as a prefix, the start of a word,
a substring, or failing those as letters in order ("tw awg" finds
"Tweezer AWG", "rq" finds "Run Queue").  A panel can also have search words
("queue" finds "Monitor"): those match from the start of a word only, and
sort below a match in the label.  Better matches sort first; ties keep the
Panels-menu order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from PyQt6.QtCore import QEvent, QPoint, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from waxx.util.dashboard import theme


@dataclass(frozen=True)
class PanelEntry:
    """One row of the finder: a panel's id, what to show, and its state."""

    panel_id: str
    label: str
    icon: Optional[str] = None
    note: str = ""          # "hidden", "popped out", ... shown dimmed after the label
    words: str = ""         # extra search words, not shown

    def display(self) -> str:
        text = f"{self.icon}  {self.label}" if self.icon else self.label
        return f"{text}    ({self.note})" if self.note else text


_WORD_SPLIT = re.compile(r"[\s_\-./:()\[\]]+")


def _term_score(term: str, text: str) -> int:
    """How well one lower-case *term* matches lower-case *text* (0 = not at all)."""
    if not term:
        return 1
    if text == term:
        return 100
    if text.startswith(term):
        return 80
    words = [w for w in _WORD_SPLIT.split(text) if w]
    if any(w.startswith(term) for w in words):
        return 60
    if term in text:
        return 40
    # Letters in order ("rq" -> "run queue"); a tighter span scores higher.
    pos = -1
    first = None
    for ch in term:
        pos = text.find(ch, pos + 1)
        if pos < 0:
            return 0
        if first is None:
            first = pos
    span = pos - first + 1
    return max(1, 20 - (span - len(term)))


#: Score of a term that starts one of the panel's extra search words: below a
#: match in the label or id, above scattered letters.
_WORDS_SCORE = 30


def match_score(query: str, entry: PanelEntry) -> int:
    """Score *entry* against *query* (0 = no match).  Every word of the query
    must match the label, the id or a search word; the scores add up."""
    terms = [t for t in query.lower().split() if t]
    if not terms:
        return 1
    haystacks = (entry.label.lower(), entry.panel_id.lower())
    words = entry.words.lower().split()
    total = 0
    for term in terms:
        best = max(_term_score(term, h) for h in haystacks)
        if best < _WORDS_SCORE and any(w.startswith(term) for w in words):
            best = _WORDS_SCORE
        if best == 0:
            return 0
        total += best
    # The whole query as typed matching the label outright beats word-by-word.
    whole = " ".join(terms)
    if len(terms) > 1 and entry.label.lower().startswith(whole):
        total += 50
    return total


def rank_panels(query: str, entries: Iterable[PanelEntry]) -> list[PanelEntry]:
    """The entries matching *query*, best first (stable for equal scores)."""
    scored = [(match_score(query, e), i, e) for i, e in enumerate(entries)]
    return [e for s, _i, e in sorted((x for x in scored if x[0] > 0),
                                     key=lambda x: (-x[0], x[1]))]


class PanelFinder(QFrame):
    """Popup: a search box and the matching panels.  Emits :attr:`chosen`
    with a panel id when the user picks one, then closes."""

    chosen = pyqtSignal(str)

    def __init__(self, entries: Sequence[PanelEntry], parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("PanelFinder")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setStyleSheet(
            f"QFrame#PanelFinder {{ background: {theme.BG_BUTTON};"
            f" border: 1px solid {theme.ACCENT}; border-radius: 4px; }}"
        )
        self._entries = list(entries)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Find panel…  (Enter: bring to front, Esc: close)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._refilter)
        self.search.installEventFilter(self)
        lay.addWidget(self.search)

        self.list = QListWidget(self)
        self.list.setUniformItemSizes(True)
        self.list.itemActivated.connect(self._on_item_activated)
        self.list.itemClicked.connect(self._on_item_activated)
        lay.addWidget(self.list)

        self.empty = QLabel("No panel matches.", self)
        self.empty.setStyleSheet(f"QLabel {{ color: {theme.FG_MUTED}; padding: 4px; }}")
        self.empty.hide()
        lay.addWidget(self.empty)

        self.setFixedWidth(380)
        self._refilter("")

    # ------------------------------------------------------------------

    def popup_at(self, top_center: QPoint) -> None:
        """Show with the top edge centred on *top_center* (global coords)."""
        self.adjustSize()
        self.move(top_center.x() - self.width() // 2, top_center.y())
        self.show()
        self.raise_()
        self.activateWindow()
        self.search.setFocus(Qt.FocusReason.PopupFocusReason)

    def matches(self) -> list[str]:
        """The panel ids now listed, top first."""
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def current_id(self) -> Optional[str]:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    # ------------------------------------------------------------------

    def _refilter(self, text: str) -> None:
        self.list.clear()
        for entry in rank_panels(text, self._entries):
            item = QListWidgetItem(entry.display())
            item.setData(Qt.ItemDataRole.UserRole, entry.panel_id)
            if entry.note:
                item.setForeground(Qt.GlobalColor.gray)
            self.list.addItem(item)
        n = self.list.count()
        self.list.setVisible(n > 0)
        self.empty.setVisible(n == 0)
        if n:
            self.list.setCurrentRow(0)
            row_h = max(18, self.list.sizeHintForRow(0))
            self.list.setFixedHeight(min(n, 12) * row_h + 2 * self.list.frameWidth() + 2)
        self.adjustSize()

    def _choose(self, panel_id: Optional[str]) -> None:
        if panel_id is None:
            return
        self.close()
        self.chosen.emit(panel_id)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        self._choose(item.data(Qt.ItemDataRole.UserRole))

    def _move(self, step: int) -> None:
        n = self.list.count()
        if n:
            self.list.setCurrentRow(min(n - 1, max(0, self.list.currentRow() + step)))

    def eventFilter(self, obj, ev):  # noqa: N802 - Qt API
        if obj is self.search and ev.type() == QEvent.Type.KeyPress:
            key = ev.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._choose(self.current_id())
                return True
            if key == Qt.Key.Key_Down:
                self._move(1)
                return True
            if key == Qt.Key.Key_Up:
                self._move(-1)
                return True
            if key in (Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
                self._move(5 if key == Qt.Key.Key_PageDown else -5)
                return True
            if key == Qt.Key.Key_Escape:
                self.close()
                return True
        return super().eventFilter(obj, ev)
