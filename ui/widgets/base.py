import tkinter as tk
from tkinter import ttk
from ui.style import COLORS, FONT_UI_SMALL


class Card(ttk.Frame):
    def __init__(self, parent, title="", padding=10):
        super().__init__(parent, style="Card.TFrame")
        self.configure(padding=padding)
        if title:
            self._title_label = ttk.Label(self, text=title, style="Section.TLabel")
            self._title_label.pack(anchor="w", pady=(0, 8))
        self._content = ttk.Frame(self)
        self._content.pack(fill="both", expand=True)

    def add(self, widget, **kwargs):
        widget.pack(side=tk.TOP, **kwargs)
        return widget

    def grid_add(self, widget, **kwargs):
        kwargs.setdefault("in_", self._content)
        widget.grid(**kwargs)
        return widget

    def pack_content(self, **kwargs):
        self._content.pack(fill="both", expand=True, **kwargs)


class Badge(ttk.Label):
    def __init__(self, parent, text="", color=None, **kwargs):
        if color is None:
            color = COLORS["bg_tertiary"]
        style_name = "Badge.TLabel"
        _style = ttk.Style()
        _style.configure(style_name, background=color, foreground="#1a1a1a" if color == COLORS["bg_tertiary"] else "white", font=FONT_UI_SMALL, padding=[6, 2])
        super().__init__(parent, text=text, style=style_name)


class StatusBar(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.configure(style="Card.TFrame")
        self._label = ttk.Label(self, text="", style="Small.TLabel")
        self._label.pack(side="left", padx=10)
        self._right = ttk.Label(self, text="", style="Small.TLabel")
        self._right.pack(side="right", padx=10)
        self.pack(fill="x", side="bottom")

    def set_left(self, text):
        self._label.configure(text=text)

    def set_right(self, text):
        self._right.configure(text=text)


class SectionHeader(ttk.Frame):
    def __init__(self, parent, title, **kwargs):
        super().__init__(parent, **kwargs)
        ttk.Label(self, text=title, style="Title.TLabel").pack(side="left")

    def add_action(self, widget):
        widget.pack(side="right")
        return widget