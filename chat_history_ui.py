"""
chat_history_ui.py - the CHAT HISTORY panel, like the chat sidebar in Claude.

Goes in the `core/` folder. Opened from the 💬 button in the HUD header.

    left   : + NEW CHAT, a search box, and every saved chat grouped by date
             (PINNED / TODAY / YESTERDAY / PREVIOUS 7 DAYS / EARLIER), newest first,
             each with its topic title, date, and message count;
    right  : the chat you picked, word for word, with its summary, and buttons to
             RENAME, PIN and DELETE it.

Search looks inside the chats as well as at their titles: type a word you used
("snapchat", "practical 4") and the chats that contain it are listed with the
matching line, and the words are highlighted in the transcript.

The panel refreshes itself every few seconds while it is open, so a chat you
are having right now shows up and grows live.

All drawing uses the HUD's own palette (ui.C), so it follows the colour theme.
"""

from __future__ import annotations

import html
import re
import sys
import time
from datetime import datetime

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QTextBrowser, QVBoxLayout, QWidget,
)

from memory import chat_store


_CLASS_CACHE = {}


def open_chat_history(win) -> None:
    """Open (or re-open) the panel over the HUD. `win` is the main window."""
    old = getattr(win, "_chat_overlay", None)
    if old is not None:
        try:
            old.hide()
            old.deleteLater()
        except Exception:
            pass
    ui_mod = sys.modules[type(win).__module__]
    cls = _overlay_class(ui_mod)
    cw = win.centralWidget()
    ov = cls(parent=cw, win=win, ui_mod=ui_mod)
    w = max(640, min(960, cw.width() - 60))
    h = max(420, min(620, cw.height() - 60))
    ov.setGeometry(max(0, (cw.width() - w) // 2), max(0, (cw.height() - h) // 2), w, h)
    ov.show()
    ov.raise_()
    win._chat_overlay = ov


def _overlay_class(ui_mod):
    """Build the overlay class once, on top of the HUD's own _HudOverlay."""
    key = id(ui_mod)
    if key in _CLASS_CACHE:
        return _CLASS_CACHE[key]
    Base = ui_mod._HudOverlay

    class ChatHistoryOverlay(Base):
        def __init__(self, parent=None, win=None, ui_mod=None):
            super().__init__(parent)
            self._win = win
            self.C = ui_mod.C
            self._sel_id = None
            self._query = ""
            self._seen = None
            self._renaming = False
            self._del_armed = False
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            self._style()
            self._build()
            self._populate(select_first=True)
            self._timer = QTimer(self)
            self._timer.setInterval(4000)
            self._timer.timeout.connect(self._tick)
            self._timer.start()
            self._search_timer = QTimer(self)
            self._search_timer.setSingleShot(True)
            self._search_timer.setInterval(220)
            self._search_timer.timeout.connect(self._do_search)

        # ── look ────────────────────────────────────────────────────────────

        def _style(self):
            C = self.C
            self.setObjectName("ChatHistoryOverlay")
            self.setStyleSheet(f"""
                #ChatHistoryOverlay {{
                    background: rgba(0, 6, 10, 248);
                    border: 1px solid {C.BORDER_B};
                    border-radius: 6px;
                }}
            """)

        def _btn(self, text, danger=False):
            C = self.C
            b = QPushButton(text)
            b.setFixedHeight(26)
            b.setFont(QFont("Courier New", 8))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            col = C.RED if danger else C.PRI
            b.setStyleSheet(f"""
                QPushButton {{ background: transparent; color: {C.TEXT_MED};
                    border: 1px solid {C.BORDER}; border-radius: 4px; padding: 0 10px; }}
                QPushButton:hover {{ color: {col}; border-color: {col}; background: {C.PRI_GHO}; }}
            """)
            return b

        def _label(self, text, size=8, bold=False, color=None):
            l = QLabel(text)
            l.setFont(QFont("Courier New", size, QFont.Weight.Bold if bold else QFont.Weight.Normal))
            l.setStyleSheet(f"color: {color or self.C.TEXT_MED}; background: transparent;")
            return l

        def _build(self):
            C = self.C
            root = QVBoxLayout(self)
            root.setContentsMargins(16, 12, 16, 14)
            root.setSpacing(8)

            top = QHBoxLayout()
            top.addWidget(self._label("💬  CHAT HISTORY", 12, True, C.PRI))
            self._stats = self._label("", 7, False, C.TEXT_DIM)
            top.addSpacing(12)
            top.addWidget(self._stats)
            top.addStretch()
            close = self._btn("✕")
            close.setFixedWidth(30)
            close.clicked.connect(self._close)
            top.addWidget(close)
            root.addLayout(top)

            sep = QFrame()
            sep.setFrameShape(QFrame.Shape.HLine)
            sep.setStyleSheet(f"color: {C.BORDER}; margin: 0;")
            root.addWidget(sep)

            body = QHBoxLayout()
            body.setSpacing(12)
            root.addLayout(body, 1)

            # ── left: new chat, search, list ──
            left = QVBoxLayout()
            left.setSpacing(6)
            self._new_btn = self._btn("＋  NEW CHAT")
            self._new_btn.clicked.connect(self._new_chat)
            left.addWidget(self._new_btn)

            self._search = QLineEdit()
            self._search.setPlaceholderText("Search every chat…")
            self._search.setFont(QFont("Courier New", 8))
            self._search.setFixedHeight(28)
            self._search.setClearButtonEnabled(True)
            self._search.setStyleSheet(f"""
                QLineEdit {{ background: {C.PANEL}; color: {C.TEXT}; border: 1px solid {C.BORDER};
                    border-radius: 4px; padding: 0 8px; }}
                QLineEdit:focus {{ border-color: {C.PRI_DIM}; }}
            """)
            self._search.textChanged.connect(lambda _t: self._search_timer.start())
            left.addWidget(self._search)

            self._list = QListWidget()
            self._list.setFont(QFont("Courier New", 8))
            self._list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
            self._list.setStyleSheet(f"""
                QListWidget {{ background: {C.PANEL}; border: 1px solid {C.BORDER};
                    border-radius: 4px; outline: 0; color: {C.TEXT_MED}; }}
                QListWidget::item {{ padding: 6px 8px; border-bottom: 1px solid {C.BORDER}; }}
                QListWidget::item:selected {{ background: {C.PRI_GHO}; color: {C.WHITE};
                    border-left: 2px solid {C.PRI}; }}
                QListWidget::item:hover {{ background: {C.PANEL2}; }}
                QScrollBar:vertical {{ background: transparent; width: 6px; }}
                QScrollBar::handle:vertical {{ background: {C.BORDER_B}; border-radius: 3px; min-height: 20px; }}
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            """)
            self._list.currentItemChanged.connect(self._on_pick)
            left.addWidget(self._list, 1)
            lw = QWidget()
            lw.setLayout(left)
            lw.setFixedWidth(300)
            body.addWidget(lw)

            # ── right: title row, summary, transcript ──
            right = QVBoxLayout()
            right.setSpacing(6)

            row = QHBoxLayout()
            self._title = self._label("", 11, True, C.WHITE)
            self._title.setWordWrap(True)
            self._title_edit = QLineEdit()
            self._title_edit.setFont(QFont("Courier New", 10))
            self._title_edit.setFixedHeight(28)
            self._title_edit.setStyleSheet(f"""
                QLineEdit {{ background: {C.PANEL}; color: {C.WHITE}; border: 1px solid {C.PRI_DIM};
                    border-radius: 4px; padding: 0 8px; }}
            """)
            self._title_edit.hide()
            self._title_edit.returnPressed.connect(self._commit_rename)
            row.addWidget(self._title, 1)
            row.addWidget(self._title_edit, 1)
            self._rename_btn = self._btn("✎ RENAME")
            self._rename_btn.clicked.connect(self._start_rename)
            self._pin_btn = self._btn("📌 PIN")
            self._pin_btn.clicked.connect(self._toggle_pin)
            self._del_btn = self._btn("🗑 DELETE", danger=True)
            self._del_btn.clicked.connect(self._delete)
            for b in (self._rename_btn, self._pin_btn, self._del_btn):
                row.addWidget(b)
            right.addLayout(row)

            self._meta = self._label("", 7, False, C.TEXT_DIM)
            right.addWidget(self._meta)
            self._summary = self._label("", 8, False, C.TEXT_MED)
            self._summary.setWordWrap(True)
            right.addWidget(self._summary)

            self._view = QTextBrowser()
            self._view.setFont(QFont("Courier New", 9))
            self._view.setOpenExternalLinks(False)
            self._view.setStyleSheet(f"""
                QTextBrowser {{ background: {C.PANEL}; color: {C.TEXT}; border: 1px solid {C.BORDER};
                    border-radius: 4px; padding: 8px; }}
                QScrollBar:vertical {{ background: transparent; width: 6px; }}
                QScrollBar::handle:vertical {{ background: {C.BORDER_B}; border-radius: 3px; min-height: 20px; }}
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            """)
            right.addWidget(self._view, 1)
            rw = QWidget()
            rw.setLayout(right)
            body.addWidget(rw, 1)

        # ── data → widgets ─────────────────────────────────────────────────

        @staticmethod
        def _group_of(row, now):
            if row.get("pinned"):
                return "PINNED"
            d0 = datetime.fromtimestamp(now).date()
            d = datetime.fromtimestamp(row["updated"]).date()
            days = (d0 - d).days
            if days <= 0:
                return "TODAY"
            if days == 1:
                return "YESTERDAY"
            if days < 7:
                return "PREVIOUS 7 DAYS"
            if days < 30:
                return "PREVIOUS 30 DAYS"
            return d.strftime("%B %Y").upper()

        @staticmethod
        def _when(ts):
            d = datetime.fromtimestamp(ts)
            today = datetime.now().date()
            if d.date() == today:
                return d.strftime("%H:%M")
            if (today - d.date()).days < 7:
                return d.strftime("%a %H:%M")
            return d.strftime("%d %b %Y")

        def _populate(self, select_first=False):
            C = self.C
            q = self._query.strip()
            rows = chat_store.search_conversations(q, 200) if q else chat_store.list_conversations(500)
            st = chat_store.stats()
            self._seen = (st["chats"], st["messages"])
            self._stats.setText(f"{st['chats']} chats · {st['messages']} messages · stored on this PC only")

            keep = self._sel_id
            self._list.blockSignals(True)
            self._list.clear()
            now = time.time()
            last_group = None
            target_item = None
            for r in rows:
                g = self._group_of(r, now)
                if g != last_group:
                    h = QListWidgetItem(g)
                    h.setFlags(Qt.ItemFlag.NoItemFlags)
                    f = QFont("Courier New", 7, QFont.Weight.Bold)
                    h.setFont(f)
                    h.setForeground(self._qcolor(C.PRI_DIM))
                    self._list.addItem(h)
                    last_group = g
                title = (r["title"] or "New chat").strip()
                line2 = f"{self._when(r['updated'])} · {r['msg_count']} msg"
                text = f"{'📌 ' if r.get('pinned') else ''}{title}\n{line2}"
                if q and r.get("snippet"):
                    snip = re.sub(r"\s+", " ", re.sub(r"[«»]", "", r["snippet"])).strip()
                    text += f"\n“{snip[:70]}{'…' if len(snip) > 70 else ''}”"
                it = QListWidgetItem(text)
                it.setData(Qt.ItemDataRole.UserRole, int(r["id"]))
                self._list.addItem(it)
                if keep is not None and int(r["id"]) == keep:
                    target_item = it
            self._list.blockSignals(False)

            if target_item is None and select_first:
                for i in range(self._list.count()):
                    it = self._list.item(i)
                    if it.data(Qt.ItemDataRole.UserRole) is not None:
                        target_item = it
                        break
            if target_item is not None:
                self._list.setCurrentItem(target_item)
                self._load(int(target_item.data(Qt.ItemDataRole.UserRole)))
            else:
                self._sel_id = None
                self._show_empty(q)

        def _qcolor(self, hexcol):
            from PyQt6.QtGui import QColor
            return QColor(hexcol)

        def _show_empty(self, q):
            self._title.setText("")
            self._meta.setText("")
            self._summary.setText("")
            msg = ("No chat matches that search." if q else
                   "No chats yet. Everything you and L.E.O.N say from now on is saved here, "
                   "with a topic title, in the order it happened.")
            self._view.setHtml(f"<p style='color:{self.C.TEXT_DIM}'>{html.escape(msg)}</p>")
            for b in (self._rename_btn, self._pin_btn, self._del_btn):
                b.setEnabled(False)

        def _load(self, conv_id):
            C = self.C
            conv = chat_store.get_conversation(conv_id)
            if conv is None:
                self._show_empty("")
                return
            self._sel_id = conv_id
            self._loaded_count = conv["msg_count"]
            self._cancel_rename()
            self._disarm_delete()
            for b in (self._rename_btn, self._pin_btn, self._del_btn):
                b.setEnabled(True)
            self._pin_btn.setText("📌 UNPIN" if conv["pinned"] else "📌 PIN")
            self._title.setText(conv["title"] or "New chat")
            d1 = datetime.fromtimestamp(conv["created"]).strftime("%a %d %b %Y, %H:%M")
            d2 = datetime.fromtimestamp(conv["updated"]).strftime("%H:%M")
            self._meta.setText(f"#{conv['id']}  ·  {d1} → {d2}  ·  {conv['msg_count']} messages"
                               + (f"  ·  {conv['topics']}" if conv["topics"] else ""))
            self._summary.setText(conv["summary"] or "")
            self._summary.setVisible(bool(conv["summary"]))

            name = (getattr(self._win, "_assistant_name", "") or "JARVIS").upper()
            toks = chat_store._tokens(self._query) if self._query.strip() else []
            parts = []
            last_day = None
            for m in conv["messages"]:
                dt = datetime.fromtimestamp(m["ts"])
                day = dt.strftime("%A, %d %B %Y")
                if day != last_day:
                    parts.append(f"<p style='color:{C.PRI_DIM}; margin:10px 0 2px 0;'>── {html.escape(day)} ──</p>")
                    last_day = day
                is_user = m["role"] == "user"
                who = "YOU" if is_user else name
                col = C.PRI if is_user else C.ACC
                body = html.escape(m["text"]).replace("\n", "<br>")
                for t in toks:
                    body = re.sub(f"({re.escape(html.escape(t))})",
                                  f"<span style='background:{C.PRI_DIM}; color:{C.WHITE};'>\\1</span>",
                                  body, flags=re.IGNORECASE)
                parts.append(
                    f"<p style='margin:6px 0;'><span style='color:{C.TEXT_DIM};'>{dt.strftime('%H:%M')}</span> "
                    f"<b style='color:{col};'>{html.escape(who)}</b><br>"
                    f"<span style='color:{C.WHITE if is_user else C.TEXT};'>{body}</span></p>")
            self._view.setHtml("".join(parts))
            if toks:
                self._view.moveCursor(self._view.textCursor().MoveOperation.Start)
                self._view.find(toks[0])
            else:
                sb = self._view.verticalScrollBar()
                sb.setValue(sb.maximum())

        # ── actions ────────────────────────────────────────────────────────

        def _on_pick(self, cur, _prev):
            if cur is None:
                return
            cid = cur.data(Qt.ItemDataRole.UserRole)
            if cid is not None:
                self._load(int(cid))

        def _do_search(self):
            self._query = self._search.text()
            self._populate(select_first=True)

        def _new_chat(self):
            chat_store.new_chat()
            self._summary.setVisible(True)
            self._summary.setText("The next thing you say starts a new chat. "
                                  "It will appear in the list as soon as you do.")
            try:
                self._win._log.append_log("SYS: New chat — the next message starts a fresh conversation.")
            except Exception:
                pass

        def _start_rename(self):
            if self._sel_id is None:
                return
            self._renaming = True
            self._title_edit.setText(self._title.text())
            self._title.hide()
            self._title_edit.show()
            self._title_edit.setFocus()
            self._title_edit.selectAll()

        def _commit_rename(self):
            if self._renaming and self._sel_id is not None:
                new = self._title_edit.text().strip()
                if new:
                    chat_store.rename(self._sel_id, new)
            self._cancel_rename()
            self._populate()

        def _cancel_rename(self):
            self._renaming = False
            self._title_edit.hide()
            self._title.show()

        def _toggle_pin(self):
            if self._sel_id is None:
                return
            conv = chat_store.get_conversation(self._sel_id)
            if conv is not None:
                chat_store.set_pinned(self._sel_id, not conv["pinned"])
                self._populate()

        def _disarm_delete(self):
            self._del_armed = False
            self._del_btn.setText("🗑 DELETE")

        def _delete(self):
            if self._sel_id is None:
                return
            if not self._del_armed:
                self._del_armed = True
                self._del_btn.setText("SURE? CLICK AGAIN")
                QTimer.singleShot(3000, self._disarm_delete)
                return
            chat_store.delete(self._sel_id)
            self._sel_id = None
            self._disarm_delete()
            self._populate(select_first=True)

        def _tick(self):
            """Pick up chats that are happening right now."""
            if self._renaming or not self.isVisible():
                return
            st = chat_store.stats()
            if (st["chats"], st["messages"]) != self._seen:
                self._populate()

        def keyPressEvent(self, e):
            if e.key() == Qt.Key.Key_Escape:
                if self._renaming:
                    self._cancel_rename()
                else:
                    self._close()
                return
            super().keyPressEvent(e)

        def _close(self):
            try:
                self._timer.stop()
            except Exception:
                pass
            self.hide()
            self.deleteLater()

    _CLASS_CACHE[key] = ChatHistoryOverlay
    return ChatHistoryOverlay
