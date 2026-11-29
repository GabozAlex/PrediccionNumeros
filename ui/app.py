import tkinter as tk
from tkinter import ttk
import os
from ui.style import COLORS, setup_style, apply_colors
from ui.widgets.sidebar import Sidebar
from ui.widgets.prediction import PredictionTab
from ui.widgets.dashboard import DashboardTab
from ui.widgets.scraper import ScraperTab
from ui.dialogs.progress import ProgressDialog
from ui.widgets.base import StatusBar


class AppController:
    def __init__(self, root):
        self.root = root
        self.current_page = "dashboard"
        self.current_lottery = None

        loterias = self._get_lotteries()
        self.current_lottery = loterias[0] if loterias else None

        setup_style()
        self._build_ui()

    def _get_lotteries(self):
        from ui import LOTTERY_MODULES
        return list(LOTTERY_MODULES.keys())

    def _build_ui(self):
        apply_colors(self.root)
        self.root.title("Sistema de Predicción de Loterías")
        self.root.geometry("1100x700")
        self.root.minsize(900, 600)

        self.sidebar = Sidebar(self.root, self)

        content = ttk.Frame(self.root)
        content.pack(side="left", fill="both", expand=True)

        self.pages = {}
        self.pages["dashboard"] = DashboardTab(content, self)
        self.pages["prediction"] = PredictionTab(content, self)
        self.pages["scraper"] = ScraperTab(content, self)

        for page in self.pages.values():
            page.pack_forget()
        self.pages["dashboard"].pack(fill="both", expand=True)

        self.status = StatusBar(self.root)
        self.status.set_left("Listo")
        self.status.set_right("38 animales")

        loterias = self._get_lotteries()
        self.sidebar.set_lotteries(loterias, self.current_lottery)
        if self.current_lottery:
            try:
                self.status.set_left(f"Lotería: {self.current_lottery}")
            except Exception:
                pass

    def show_page(self, page_id):
        for pid, page in self.pages.items():
            page.pack_forget()
        self.pages[page_id].pack(fill="both", expand=True)
        self.current_page = page_id
        self.sidebar._highlight_active()

    def set_lottery(self, name):
        self.current_lottery = name
        for page in self.pages.values():
            try:
                page.set_lottery(name)
            except Exception:
                pass
        try:
            self.sidebar.set_lottery(name)
        except Exception:
            pass
        try:
            self.status.set_left(f"Lotería: {name}")
        except Exception:
            pass

    def set_status_left(self, text):
        try:
            self.status.set_left(str(text))
        except Exception:
            pass

    def set_status_right(self, text):
        try:
            self.status.set_right(str(text))
        except Exception:
            pass

    def get_lotteries(self):
        return self._get_lotteries()

    def get_analizador(self):
        from ui import LOTTERY_MODULES
        mod = LOTTERY_MODULES.get(self.current_lottery)
        if mod:
            return mod.analizador
        return None

    def get_excel_path(self, loteria_name):
        from ui import LOTTERY_MODULES
        mod = LOTTERY_MODULES.get(loteria_name)
        if mod:
            return mod.CONFIG.get('excel_file', '')
        return ""

    def file_exists(self, path):
        return os.path.exists(path)

    def load_data(self, excel):
        from utils import load_and_prepare_data
        analizador = self.get_analizador()
        if analizador is None:
            return None
        datos = load_and_prepare_data(excel, analizador)
        return datos