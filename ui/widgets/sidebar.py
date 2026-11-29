import tkinter as tk
from tkinter import ttk
from ui.style import FONT_UI_SMALL


class Sidebar(ttk.Frame):
    def __init__(self, parent, controller, **kwargs):
        super().__init__(parent, style="Card.TFrame", **kwargs)
        self.controller = controller
        self.configure(width=220)
        self.pack(side="left", fill="y")
        self._build()

    def _build(self):
        header = ttk.Frame(self, style="Card.TFrame")
        header.pack(fill="x", pady=(15, 12), padx=10)
        ttk.Label(header, text="Loterías", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Sistema de Predicción", style="Small.TLabel").pack(anchor="w")

        nav_frame = ttk.Frame(self, style="Card.TFrame")
        nav_frame.pack(fill="x", padx=10)

        self.nav_buttons = {}
        pages = [
            ("🏠  Dashboard", "dashboard"),
            ("🎯  Predicción", "prediction"),
            ("🕷️  Scraper", "scraper"),
        ]
        for label, page_id in pages:
            btn = ttk.Button(
                nav_frame,
                text=label,
                style="Nav.TButton",
                command=lambda p=page_id: self.controller.show_page(p),
            )
            btn.pack(fill="x", pady=3)
            self.nav_buttons[page_id] = btn

        self._lottery_label = ttk.Label(self, text="", style="Small.TLabel")
        self._lottery_label.pack(fill="x", padx=10, pady=(15, 5))

        self._lottery_combo = ttk.Combobox(self, state="readonly", width=24, font=FONT_UI_SMALL)
        self._lottery_combo.pack(fill="x", padx=10, pady=(0, 10))
        self._lottery_combo.bind("<<ComboboxSelected>>", self._on_lottery_change)

        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=10, pady=10)

        footer = ttk.Frame(self, style="Card.TFrame")
        footer.pack(fill="x", side="bottom", pady=(10, 15), padx=10)
        ttk.Label(footer, text="38 animales | Loterías", style="Muted.TLabel").pack(anchor="w")

    def _on_lottery_change(self, event=None):
        sel = self._lottery_combo.get()
        if sel:
            self.controller.set_lottery(sel)

    def set_lottery(self, name):
        try:
            vals = list(self._lottery_combo["values"])
            if name in vals:
                self._lottery_combo.current(vals.index(name))
        except Exception:
            pass
        self._lottery_label.configure(text=f"🎲 Lotería: {name}")
        self._highlight_active()

    def set_lotteries(self, names, current):
        self._lottery_combo["values"] = names
        if current in names:
            self._lottery_combo.current(names.index(current))

    def _highlight_active(self):
        active = self.controller.current_page
        for page_id, btn in self.nav_buttons.items():
            try:
                if page_id == active:
                    btn.configure(style="NavActive.TButton")
                else:
                    btn.configure(style="Nav.TButton")
            except Exception:
                pass