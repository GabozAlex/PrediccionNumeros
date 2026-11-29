import tkinter as tk
from tkinter import ttk

COLORS = {
    "bg_primary": "#f2f4f7",
    "bg_secondary": "#e6eaf0",
    "bg_tertiary": "#d6dbe6",
    "bg_card": "#ffffff",
    "bg_input": "#ffffff",
    "accent": "#2563eb",
    "accent_hover": "#3b82f6",
    "success": "#059669",
    "success_hover": "#10b981",
    "warning": "#d97706",
    "warning_hover": "#f59e0b",
    "text_primary": "#1e293b",
    "text_secondary": "#475569",
    "text_muted": "#64748b",
    "border": "#cbd5e1",
    "tree_even": "#f1f5f9",
    "tree_odd": "#ffffff",
    "tree_select": "#bfdbfe",
    "scrollbar_bg": "#e2e8f0",
    "scrollbar_button": "#94a3b8",
}

# Fallbacks: en Linux puede no existir Segoe UI; en Windows normalmente sí.
FONTS = {
    "title": ("Segoe UI", 16, "bold"),
    "section": ("Segoe UI", 12, "bold"),
    "label": ("Segoe UI", 10),
    "button": ("Segoe UI", 10, "bold"),
    "button_small": ("Segoe UI", 9, "bold"),
    "small": ("Segoe UI", 8),
    "small_italic": ("Segoe UI", 8, "italic"),
    "tree": ("Segoe UI", 9),
    "tree_header": ("Segoe UI", 9, "bold"),
}

FONT_UI = ("Segoe UI", 10)
FONT_UI_SMALL = ("Segoe UI", 9)
FONT_UI_BOLD = ("Segoe UI", 10, "bold")
# Monoespaciada para logs/resultados (consola)
FONT_MONO = ("Consolas", 9)


def apply_scrolledtext_style(widget):
    """Aplica estilo coherente a tk.Text usado con Scrollbar o ScrolledText (post-creation)."""
    try:
        widget.configure(
            background=COLORS["bg_input"],
            foreground=COLORS["text_primary"],
            insertbackground=COLORS["text_primary"],
            font=FONT_MONO,
            padx=6,
            pady=6,
        )
    except Exception:
        pass


def center_window(win, parent=None, minsize=None):
    """Centra un Toplevel respecto a parent o a la pantalla."""
    try:
        win.update_idletasks()
        if minsize:
            try:
                win.minsize(*minsize)
            except Exception:
                pass
        w = win.winfo_width()
        h = win.winfo_height()
        if w < 50 or h < 50:
            # force a reasonable geometry calc
            win.geometry("")
            win.update_idletasks()
            w = win.winfo_width()
            h = win.winfo_height()
        if parent is not None:
            try:
                parent.update_idletasks()
                x = parent.winfo_rootx() + (parent.winfo_width() // 2) - (w // 2)
                y = parent.winfo_rooty() + (parent.winfo_height() // 2) - (h // 2)
            except Exception:
                sw = win.winfo_screenwidth()
                sh = win.winfo_screenheight()
                x = (sw // 2) - (w // 2)
                y = (sh // 2) - (h // 2)
        else:
            sw = win.winfo_screenwidth()
            sh = win.winfo_screenheight()
            x = (sw // 2) - (w // 2)
            y = (sh // 2) - (h // 2)
        x = max(0, x)
        y = max(0, y)
        win.geometry(f"+{x}+{y}")
    except Exception:
        pass


def setup_style():
    style = ttk.Style()
    style.theme_use("clam")

    style.configure(".", background=COLORS["bg_primary"], foreground=COLORS["text_primary"])
    style.configure("TFrame", background=COLORS["bg_primary"])
    style.configure("TLabel", background=COLORS["bg_primary"], foreground=COLORS["text_primary"], font=FONTS["label"])
    style.configure("Title.TLabel", background=COLORS["bg_primary"], foreground=COLORS["text_primary"], font=FONTS["title"])
    style.configure("Section.TLabel", background=COLORS["bg_primary"], foreground=COLORS["text_primary"], font=FONTS["section"])
    style.configure("Small.TLabel", background=COLORS["bg_primary"], foreground=COLORS["text_secondary"], font=FONTS["small"])
    style.configure("Muted.TLabel", background=COLORS["bg_primary"], foreground=COLORS["text_muted"], font=FONTS["small_italic"])

    style.configure("TNotebook", background=COLORS["bg_primary"])
    style.configure("TNotebook.Tab", background=COLORS["bg_secondary"], foreground=COLORS["text_primary"], padding=[14, 6], font=FONTS["label"])
    style.map(
        "TNotebook.Tab",
        background=[("selected", COLORS["bg_card"]), ("active", "#efefef")],
        foreground=[("selected", COLORS["text_primary"]), ("active", COLORS["text_primary"])],
    )


    style.configure("TButton", background=COLORS["bg_tertiary"], foreground=COLORS["text_primary"], font=FONTS["button"], padding=[10, 6])
    style.map(
        "TButton",
        background=[("active", "#e2e2e2"), ("pressed", COLORS["bg_tertiary"]), ("!disabled", COLORS["bg_tertiary"])],
        foreground=[("!disabled", COLORS["text_primary"])],
    )

    style.configure("Accent.TButton", background=COLORS["accent"], foreground="white", font=FONTS["button"], padding=[10, 6])
    style.map("Accent.TButton", background=[("active", COLORS["accent_hover"]), ("pressed", COLORS["accent"]), ("!disabled", COLORS["accent"])], foreground=[("!disabled", "white")])

    style.configure("Success.TButton", background=COLORS["success"], foreground="white", font=FONTS["button"], padding=[10, 6])
    style.map("Success.TButton", background=[("active", COLORS["success_hover"]), ("pressed", COLORS["success"]), ("!disabled", COLORS["success"])], foreground=[("!disabled", "white")])

    style.configure("Warning.TButton", background=COLORS["warning"], foreground="#1a1a1a", font=FONTS["button"], padding=[10, 6])
    style.map("Warning.TButton", background=[("active", COLORS["warning_hover"]), ("pressed", COLORS["warning"]), ("!disabled", COLORS["warning"])], foreground=[("!disabled", "#1a1a1a")])

    style.configure("TEntry", fieldbackground=COLORS["bg_input"], foreground=COLORS["text_primary"], font=FONTS["label"], padding=[8, 4], borderwidth=1, relief="flat")
    style.configure("TCombobox", fieldbackground=COLORS["bg_input"], foreground=COLORS["text_primary"], font=FONTS["label"], padding=[6, 4])
    style.map("TCombobox", fieldbackground=[("readonly", COLORS["bg_input"])])

    style.configure("TScrollbar", background=COLORS["scrollbar_bg"], troughcolor=COLORS["bg_primary"])
    style.configure("Vertical.TScrollbar", background=COLORS["scrollbar_bg"], troughcolor=COLORS["bg_primary"])

    style.configure("Treeview", background=COLORS["bg_card"], foreground=COLORS["text_primary"], font=FONTS["tree"], rowheight=26, borderwidth=1, selectbackground=COLORS["tree_select"], fieldbackground=COLORS["bg_card"])
    style.configure("Treeview.Heading", background=COLORS["bg_secondary"], foreground=COLORS["text_primary"], font=FONTS["tree_header"], padding=[6, 5])
    style.map("Treeview", background=[("selected", COLORS["tree_select"])])

    style.configure("Card.TFrame", background=COLORS["bg_card"])
    style.configure("TLabelFrame", background=COLORS["bg_primary"], foreground=COLORS["text_primary"])
    style.configure("TLabelFrame.Label", background=COLORS["bg_primary"], foreground=COLORS["text_primary"], font=FONTS["label"])

    style.configure("Nav.TButton", background=COLORS["bg_secondary"], foreground=COLORS["text_primary"], font=FONT_UI_SMALL, padding=[10, 8], anchor="w")
    style.map("Nav.TButton", background=[("active", "#dde4ef")], foreground=[("!disabled", COLORS["text_primary"])])
    style.configure("NavActive.TButton", background="#dbeafe", foreground=COLORS["accent"], font=FONT_UI_BOLD, padding=[10, 8], anchor="w")
    style.map("NavActive.TButton", background=[("active", "#bfdbfe")], foreground=[("!disabled", COLORS["accent"])])

    style.configure("TCheckbutton", background=COLORS["bg_primary"], foreground=COLORS["text_primary"])
    style.configure("TRadiobutton", background=COLORS["bg_primary"], foreground=COLORS["text_primary"])

    return style


def apply_colors(root):
    root.configure(bg=COLORS["bg_primary"])