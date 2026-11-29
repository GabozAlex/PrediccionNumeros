import tkinter as tk
import threading
import pandas as pd
import os
from tkinter import ttk, messagebox, simpledialog, scrolledtext
import datetime
import io
import contextlib
import scrape_all
import lotto_activo_unificado
from ui.style import apply_scrolledtext_style, center_window
from ui.widgets.tooltips import ToolTip

class ScraperTab(ttk.Frame):
    def __init__(self, parent, controller, **kwargs):
        super().__init__(parent, **kwargs)
        self.controller = controller
        self._build()

    def _build(self):
        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="Extracción de Datos (Scraper)", style="Title.TLabel").pack(pady=(0, 12), anchor="w")

        controls_frame = ttk.LabelFrame(main_frame, text="Controles", padding=12)
        controls_frame.pack(fill="x", pady=(0, 12))

        row = ttk.Frame(controls_frame)
        row.pack(fill="x", pady=5)
        ttk.Label(row, text="Lotería:", width=10).pack(side="left")
        loterias = self.controller.get_lotteries()
        self.combo_loteria = ttk.Combobox(row, values=loterias, state="readonly", width=25)
        self.combo_loteria.pack(side="left", padx=5)
        if loterias:
            self.combo_loteria.current(0)

        btn_row = ttk.Frame(controls_frame)
        btn_row.pack(fill="x", pady=5)
        b1 = ttk.Button(btn_row, text="📅 Scrapear por Día", command=self._scrapear_dia)
        b1.pack(side="left", padx=5)
        ToolTip(b1, "Descarga/actualiza datos de un día (según scraper).")
        b2 = ttk.Button(btn_row, text="📆 Scrapear por Rango", command=self._scrapear_rango)
        b2.pack(side="left", padx=5)
        ToolTip(b2, "Descarga/actualiza datos en un rango de fechas.")
        b3 = ttk.Button(btn_row, text="✍️ Agregar Sorteo Manual", command=self._agregar_manual)
        b3.pack(side="left", padx=5)
        ToolTip(b3, "Añade un sorteo manualmente al Excel de la lotería.")

        log_frame = ttk.LabelFrame(main_frame, text="Log", padding=12)
        log_frame.pack(fill="both", expand=True)
        self.text_log = scrolledtext.ScrolledText(log_frame, wrap="word")
        apply_scrolledtext_style(self.text_log)
        try:
            self.text_log.tag_configure("err", foreground="#b91c1c")
            self.text_log.tag_configure("ok", foreground="#047857")
            self.text_log.tag_configure("info", foreground="#1d4ed8")
        except Exception:
            pass
        self.text_log.pack(fill="both", expand=True)

    def _scrapear_dia(self):
        hoy = datetime.date.today().strftime("%Y-%m-%d")
        dia = simpledialog.askstring("Scrapear por Día", "Fecha (YYYY-MM-DD):", initialvalue=hoy, parent=self)
        if not dia:
            return
        self._scrapear_con_progreso(f"Scrapeando {dia}...", dia, dia)

    def _scrapear_rango(self):
        hoy = datetime.date.today()
        default_start = (hoy - datetime.timedelta(days=30)).strftime("%Y-%m-%d")
        start = simpledialog.askstring("Fecha inicio", "Fecha inicio (YYYY-MM-DD):", initialvalue=default_start, parent=self)
        if not start:
            return
        end = simpledialog.askstring("Fecha fin", "Fecha fin (YYYY-MM-DD):", initialvalue=hoy.strftime('%Y-%m-%d'), parent=self)
        if not end:
            return
        self._scrapear_con_progreso("Scrapeando por Rango...", start, end)

    def _agregar_manual(self):
        dialog = tk.Toplevel(self)
        dialog.title("Agregar Sorteo Manual")
        dialog.geometry("360x300")
        dialog.transient(self)
        center_window(dialog, self, minsize=(340, 280))

        main = ttk.Frame(dialog, padding=15)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="Agregar Sorteo Manual", style="Title.TLabel").pack(pady=(0, 15))

        ttk.Label(main, text="Fecha (YYYY-MM-DD):").pack(anchor="w")
        entry_fecha = ttk.Entry(main)
        entry_fecha.pack(fill="x", pady=(0, 8))
        entry_fecha.insert(0, datetime.date.today().strftime("%Y-%m-%d"))

        ttk.Label(main, text="Hora (HH:MM, ej: 14:00):").pack(anchor="w")
        entry_hora = ttk.Entry(main)
        entry_hora.pack(fill="x", pady=(0, 8))

        ttk.Label(main, text="Número o Animal:").pack(anchor="w")
        entry_valor = ttk.Entry(main)
        entry_valor.pack(fill="x", pady=(0, 15))

        msg_label = ttk.Label(main, text="", foreground="green")
        msg_label.pack()

        def guardar():
            fecha_str = entry_fecha.get().strip()
            hora_str = entry_hora.get().strip()
            valor = entry_valor.get().strip()
            if not fecha_str or not hora_str or not valor:
                msg_label.configure(text="Todos los campos son obligatorios.", foreground="red")
                return
            try:
                fecha_dt = datetime.datetime.strptime(fecha_str, "%Y-%m-%d").date()
            except ValueError:
                msg_label.configure(text="Fecha inválida. Use YYYY-MM-DD.", foreground="red")
                return
            analizador = self.controller.get_analizador()
            if analizador is None:
                msg_label.configure(text="Analizador no disponible.", foreground="red")
                return
            num_int = None
            try:
                num_int = int(valor)
                if num_int < 0 or num_int > 37:
                    msg_label.configure(text="Número debe ser 0-37.", foreground="red")
                    return
            except ValueError:
                animal_key = valor.strip().upper()
                if hasattr(analizador, 'animal_a_num_int') and animal_key in analizador.animal_a_num_int:
                    num_int = analizador.animal_a_num_int[animal_key]
                elif hasattr(analizador, 'ANIMAL_A_NUM_INT') and animal_key in analizador.ANIMAL_A_NUM_INT:
                    num_int = analizador.ANIMAL_A_NUM_INT[animal_key]
                else:
                    msg_label.configure(text=f"Animal '{valor}' no reconocido.", foreground="red")
                    return

            if hasattr(analizador, 'num_int_a_animal'):
                animal_name = analizador.num_int_a_animal.get(num_int, "?")
            elif hasattr(analizador, 'NUM_INT_A_ANIMAL'):
                animal_name = analizador.NUM_INT_A_ANIMAL.get(num_int, "?")
            else:
                animal_name = "?"
            try:
                hora_dt = datetime.datetime.strptime(f"{fecha_str} {hora_str}", "%Y-%m-%d %H:%M")
            except ValueError:
                msg_label.configure(text="Formato de hora inválido.", foreground="red")
                return

            nueva_fila = pd.DataFrame([{
                'Fecha': fecha_dt, 'Hora': hora_str + ":00", 'Animal': animal_name,
                'Numero': num_int, 'Num_Int': num_int,
                'Timestamp': hora_dt, 'Solo_hora': hora_dt.strftime('%I:%M %p'),
            }])

            loteria_name = self.combo_loteria.get()
            excel = self.controller.get_excel_path(loteria_name)
            if not excel:
                msg_label.configure(text="No se pudo determinar el archivo.", foreground="red")
                return
            try:
                if os.path.exists(excel):
                    df_existente = pd.read_excel(excel)
                    df_final = pd.concat([df_existente, nueva_fila], ignore_index=True)
                else:
                    df_final = nueva_fila
                df_final = df_final.sort_values(['Fecha', 'Hora']).reset_index(drop=True)
                df_final.to_excel(excel, index=False)
                msg_label.configure(text=f"Sorteo guardado: {animal_name} ({num_int}) a las {hora_str} el {fecha_str}", foreground="green")
            except Exception as e:
                msg_label.configure(text=f"Error al guardar: {e}", foreground="red")

        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill="x", pady=(8, 0))
        ttk.Button(btn_frame, text="Cerrar", command=dialog.destroy).pack(side="right", padx=5)
        ttk.Button(btn_frame, text="Guardar", command=guardar, style="Accent.TButton").pack(side="right", padx=5)

    def _scrapear_con_progreso(self, title, start, end):
        dialog = tk.Toplevel(self)
        dialog.title(title)
        dialog.geometry("500x320")
        dialog.transient(self)
        center_window(dialog, self, minsize=(420, 240))
        txt = scrolledtext.ScrolledText(dialog, wrap="word")
        apply_scrolledtext_style(txt)
        txt.pack(fill="both", expand=True, padx=10, pady=10)
        txt.insert("end", f"{title}\nRango: {start} → {end}\n\n")

        def tarea():
            scrape_all.import_scrapers()
            loteria_name = self.combo_loteria.get()
            lot = None
            for l in scrape_all.LOTTERIES:
                if l.get('name') == loteria_name:
                    lot = l
                    break

            def safe_insert(text):
                try:
                    txt.after(0, lambda t=text: txt.insert("end", t))
                except Exception:
                    pass
            if lot is None:
                safe_insert(f"No se encontró la lotería: {loteria_name}\n")
                safe_insert("\nPuede cerrar esta ventana.\n")
                return
            try:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    if loteria_name == "Lotto Activo Unificado":
                        sources = ["Lotto Activo", "Lotto Activo Rd Int", "Lotto Activo RD"]
                        for l2 in scrape_all.LOTTERIES:
                            if l2.get('name') in sources:
                                scrape_all.scrape_lottery(l2, start, end)
                        lotto_activo_unificado.regenerar_cache()
                    else:
                        scrape_all.scrape_lottery(lot, start, end)
                safe_insert(output.getvalue())
            except Exception as e:
                safe_insert(f"ERROR: {e}\n")
            finally:
                safe_insert("\nPuede cerrar esta ventana.\n")

        t = threading.Thread(target=tarea, daemon=True)
        t.start()

    def set_lottery(self, name):
        loterias = self.controller.get_lotteries()
        if name in loterias:
            self.combo_loteria.current(loterias.index(name))

    def set_sensitive(self, state):
        self.combo_loteria.configure(state="readonly" if state else "disabled")
