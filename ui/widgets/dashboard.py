import tkinter as tk
from tkinter import ttk, scrolledtext
import io
import contextlib
import datetime
import os
import threading

import pandas as pd
import numpy as np
from ui.style import apply_scrolledtext_style
from ui.widgets.tooltips import ToolTip

DASH_METODOS = [
    "GxHora",
    "Markov Global",
    "Frecuencia x Hora",
    "Markov x Hora",
    "Markov x Dia",
]


class DashboardTab(ttk.Frame):
    def __init__(self, parent, controller, **kwargs):
        super().__init__(parent, **kwargs)
        self.controller = controller
        self._dash_cache = {}
        self._dash_busy = False
        self._build()

    def _build(self):
        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="Dashboard de Análisis", style="Title.TLabel").pack(pady=(0, 12), anchor="w")

        control_frame = ttk.LabelFrame(main_frame, text="Controles", padding=12)
        control_frame.pack(fill="x", pady=(0, 12))

        row = ttk.Frame(control_frame)
        row.pack(fill="x", pady=(0, 6))
        ttk.Label(row, text="Lotería:", width=10).pack(side="left")
        loterias = self.controller.get_lotteries()
        self.combo_loteria = ttk.Combobox(row, values=loterias, state="readonly", width=25)
        self.combo_loteria.pack(side="left", padx=5)
        if loterias:
            self.combo_loteria.current(0)
        self.combo_loteria.bind("<<ComboboxSelected>>", self._on_lottery_change)

        ttk.Label(row, text="Método:", width=8).pack(side="left", padx=(15, 0))
        self.combo_metodo = ttk.Combobox(row, values=DASH_METODOS, state="readonly", width=22)
        self.combo_metodo.pack(side="left", padx=5)
        self.combo_metodo.current(0)

        ttk.Label(row, text="Top:", width=4).pack(side="left", padx=(15, 0))
        self.combo_top = ttk.Combobox(row, values=["Top 5", "Top 10", "Top 15", "Top 20", "Top 25", "Top 38 (Completo)"], state="readonly", width=14)
        self.combo_top.pack(side="left", padx=5)
        self.combo_top.current(5)

        btn_row = ttk.Frame(control_frame)
        btn_row.pack(fill="x", pady=(8, 2))
        ttk.Label(btn_row, text="Análisis:", style="Small.TLabel").pack(side="left", padx=(0, 6))
        for text, cmd, tip in [
            ("📅 Aciertos por Día", self._aciertos_dia, "Aciertos por día de la semana (método y Top actuales)."),
            ("⏰ Aciertos por Hora", self._aciertos_hora, "Aciertos por franja horaria (método y Top actuales)."),
            ("📉 Fallos por Día", self._fallos_dia, "Fallos por día de la semana (método y Top actuales)."),
            ("📉 Fallos por Hora", self._fallos_hora, "Fallos por franja horaria (método y Top actuales)."),
            ("📋 Resultados del Día", self._resultados_dia, "Últimos registros y sorteos del día en el Excel cargado."),
        ]:
            b = ttk.Button(btn_row, text=text, command=cmd)
            b.pack(side="left", padx=2)
            ToolTip(b, tip)

        btn_row2 = ttk.Frame(control_frame)
        btn_row2.pack(fill="x", pady=(4, 0))
        ttk.Label(btn_row2, text="Comparar:", style="Small.TLabel").pack(side="left", padx=(0, 6))
        bcmp = ttk.Button(btn_row2, text="📊 Comparar todos (tablas)", command=self._comparar_todos_b)
        bcmp.pack(side="left", padx=2)
        ToolTip(bcmp, "Tabla cruzada de todos los métodos con el Top seleccionado (puede tardar).")

        res_frame = ttk.LabelFrame(main_frame, text="Resultados", padding=10)
        res_frame.pack(fill="both", expand=True, pady=(0, 0))
        self.tree_resumen = ttk.Treeview(res_frame, show="headings", height=6)
        self.tree_resumen.pack(fill="x", pady=(0, 6))
        self.text_resultados = scrolledtext.ScrolledText(res_frame, wrap="word")
        apply_scrolledtext_style(self.text_resultados)
        self.text_resultados.pack(fill="both", expand=True)
        bclr = ttk.Button(res_frame, text="🧹 Limpiar resultados", command=self._limpiar_resultados)
        bclr.pack(anchor="e", pady=(8, 0))
        ToolTip(bclr, "Borra el resumen y el texto de resultados actual.")

    def _on_lottery_change(self, event=None):
        self._dash_cache.clear()
        sel = self.combo_loteria.get()
        if sel:
            self.controller.set_lottery(sel)

    def _current_top_k(self):
        val = self.combo_top.get() if hasattr(self, 'combo_top') else "Top 38 (Completo)"
        mapping = {"Top 5": 5, "Top 10": 10, "Top 15": 15, "Top 20": 20, "Top 25": 25, "Top 38 (Completo)": 38}
        return mapping.get(val, 38)

    def _file_sig(self, path):
        try:
            st = os.stat(path)
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return (None, None)

    def _calc_hits_by_method(self, analizador, datos, metodo, top_k=None):
        df = datos.copy()
        if top_k is None:
            top_k = self._current_top_k()
        if len(df) < 10:
            return []
        if 'Fecha' not in df.columns or 'Solo_hora' not in df.columns or 'Num_Int' not in df.columns:
            return []
        if 'Dia_Semana' not in df.columns:
            try:
                df['Dia_Semana'] = pd.to_datetime(df['Fecha'].astype(str)).dt.day_name()
            except Exception:
                df['Dia_Semana'] = pd.to_datetime(df['Fecha']).dt.day_name()
        hits = []
        horas = []
        dias = []
        if metodo == "GxHora":
            for i in range(1, len(df)):
                if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                    continue
                df_train = df.iloc[:i].copy()
                if len(df_train) < 2:
                    continue
                trans_prob, trans_total = analizador._transiciones_markov(df_train)
                d_prep = analizador.preparar_datos_markov(df_train)
                _, _, trans_h, total_h = analizador.construir_matrices_markov(d_prep, incluir_trasnocho=False)
                prev, act = df.iloc[i - 1], df.iloc[i]
                num_real = act['Num_Int']
                hit = analizador._eval_gxhora_hit(prev, act, num_real, trans_prob, trans_total, trans_h, total_h, df_train, top_k=top_k)
                hits.append(bool(hit))
                horas.append(act['Solo_hora'])
                dias.append(act['Dia_Semana'])
        elif metodo == "Markov Global":
            for i in range(1, len(df)):
                if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                    continue
                df_train = df.iloc[:i].copy()
                if len(df_train) < 2:
                    continue
                trans_prob, trans_total = analizador._transiciones_markov(df_train)
                prev, act = df.iloc[i - 1], df.iloc[i]
                num_real = act['Num_Int']
                ul = int(prev['Num_Int'])
                scores = {}
                if ul in trans_total and trans_total[ul] > 0:
                    for n in range(38):
                        p = trans_prob.get((ul, n), 0)
                        if p > 0:
                            scores[n] = p
                top = sorted(scores, key=scores.get, reverse=True)[:top_k]
                hits.append(num_real in top)
                horas.append(act['Solo_hora'])
                dias.append(act['Dia_Semana'])
        elif metodo == "Frecuencia x Hora":
            for i in range(1, len(df)):
                if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                    continue
                df_train = df.iloc[:i].copy()
                if len(df_train) < 2:
                    continue
                freq_hora = analizador._frecuencias_hora(df_train, 'Solo_hora')
                act = df.iloc[i]
                num_real = act['Num_Int']
                hora_real = act['Solo_hora']
                scores = {}
                if hora_real in freq_hora:
                    for n, p in freq_hora[hora_real].items():
                        scores[n] = p
                top = sorted(scores, key=scores.get, reverse=True)[:top_k]
                hits.append(num_real in top)
                horas.append(hora_real)
                dias.append(act['Dia_Semana'])
        elif metodo == "Markov x Hora":
            for i in range(1, len(df)):
                if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                    continue
                df_train = df.iloc[:i].copy()
                if len(df_train) < 2:
                    continue
                trans_prob, trans_total = analizador._transiciones_markov(df_train)
                d_prep = analizador.preparar_datos_markov(df_train)
                _, _, trans_h, total_h = analizador.construir_matrices_markov(d_prep, incluir_trasnocho=False)
                prev, act = df.iloc[i - 1], df.iloc[i]
                num_real = act['Num_Int']
                hit = analizador._add_markov_hora_hit(df_train, i, prev, act, num_real, trans_h, total_h, trans_prob, trans_total)
                hits.append(bool(hit))
                horas.append(act['Solo_hora'])
                dias.append(act['Dia_Semana'])
        elif metodo == "Markov x Dia":
            for i in range(1, len(df)):
                if df.iloc[i - 1]['Fecha'] != df.iloc[i]['Fecha']:
                    continue
                df_train = df.iloc[:i].copy()
                if len(df_train) < 5:
                    continue
                matrices = analizador.get_matriz_markov_por_dia(df_train)
                prev, act = df.iloc[i - 1], df.iloc[i]
                num_real = act['Num_Int']
                dia = act['Dia_Semana']
                ul = int(prev['Num_Int'])
                hit = False
                if dia in matrices:
                    tp_d, tt_d = matrices[dia]
                    scores = {}
                    if ul in tt_d and tt_d[ul] > 0:
                        for n in range(38):
                            p = tp_d.get((ul, n), 0)
                            if p > 0:
                                scores[n] = p
                    top = sorted(scores, key=scores.get, reverse=True)[:top_k]
                    hit = num_real in top
                hits.append(hit)
                horas.append(act['Solo_hora'])
                dias.append(dia)
        else:
            return []
        return list(zip(hits, horas, dias))

    def _build_cross_table_text(self, rows_by_m, kind, top_k=38):
        DIA_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        methods = list(DASH_METODOS)
        lines = []
        tk_label = f"Top-{top_k}"
        if kind == 'acierto_dia':
            lines.append(f'Aciertos por Dia (cruzado, {tk_label})')
            header = f"{'Dia':<12}" + ''.join(f"{m[:16]:<18}" for m in methods)
            lines.append(header)
            lines.append('-' * len(header))
            for dia_en in DIA_ORDER:
                row = f"{DIA_NOMBRE.get(dia_en, dia_en):<12}"
                for m in methods:
                    rows = rows_by_m.get(m) or []
                    sub = [(h, hr, d) for h, hr, d in rows if d == dia_en]
                    if not sub:
                        row += f"{'-':<18}"
                        continue
                    hits = [h for h, _, _ in sub]
                    pct = sum(hits) / len(hits) * 100
                    row += f"{pct:6.1f}% ({len(hits)}){'':<4}"
                lines.append(row.rstrip())
            lines.append('')
            globs = []
            for m in methods:
                rows = rows_by_m.get(m) or []
                if not rows:
                    globs.append(f"{m}: -")
                else:
                    hits = [h for h, _, _ in rows]
                    globs.append(f"{m}: {sum(hits)/len(hits)*100:.1f}% ({len(hits)})")
            lines.append('Global por metodo: ' + ' | '.join(globs))
        elif kind == 'acierto_hora':
            lines.append(f'Aciertos por Hora (cruzado, {tk_label})')
            header = f"{'Hora':<12}" + ''.join(f"{m[:16]:<18}" for m in methods)
            lines.append(header)
            lines.append('-' * len(header))
            for hname in HORA_ORDER:
                row = f"{hname:<12}"
                for m in methods:
                    rows = rows_by_m.get(m) or []
                    sub = [(h, hr, d) for h, hr, d in rows if hr == hname]
                    if not sub:
                        row += f"{'-':<18}"
                        continue
                    hits = [h for h, _, _ in sub]
                    pct = sum(hits) / len(hits) * 100
                    row += f"{pct:6.1f}% ({len(hits)}){'':<4}"
                lines.append(row.rstrip())
            lines.append('')
            globs = []
            for m in methods:
                rows = rows_by_m.get(m) or []
                if not rows:
                    globs.append(f"{m}: -")
                else:
                    hits = [h for h, _, _ in rows]
                    globs.append(f"{m}: {sum(hits)/len(hits)*100:.1f}% ({len(hits)})")
            lines.append('Global por metodo: ' + ' | '.join(globs))
        elif kind == 'fallo_dia':
            lines.append(f'Fallos por Dia (cruzado, {tk_label})')
            header = f"{'Dia':<12}" + ''.join(f"{m[:16]:<18}" for m in methods)
            lines.append(header)
            lines.append('-' * len(header))
            for dia_en in DIA_ORDER:
                row = f"{DIA_NOMBRE.get(dia_en, dia_en):<12}"
                for m in methods:
                    rows = rows_by_m.get(m) or []
                    sub = [(h, hr, d) for h, hr, d in rows if d == dia_en]
                    if not sub:
                        row += f"{'-':<18}"
                        continue
                    hits = [h for h, _, _ in sub]
                    pct = (1 - (sum(hits) / len(hits))) * 100
                    row += f"{pct:6.1f}% ({len(hits)}){'':<4}"
                lines.append(row.rstrip())
            lines.append('')
            globs = []
            for m in methods:
                rows = rows_by_m.get(m) or []
                if not rows:
                    globs.append(f"{m}: -")
                else:
                    hits = [h for h, _, _ in rows]
                    pct = (1 - (sum(hits) / len(hits))) * 100
                    globs.append(f"{m}: {pct:.1f}% ({len(hits)})")
            lines.append('Global por metodo: ' + ' | '.join(globs))
        elif kind == 'fallo_hora':
            lines.append(f'Fallos por Hora (cruzado, {tk_label})')
            header = f"{'Hora':<12}" + ''.join(f"{m[:16]:<18}" for m in methods)
            lines.append(header)
            lines.append('-' * len(header))
            for hname in HORA_ORDER:
                row = f"{hname:<12}"
                for m in methods:
                    rows = rows_by_m.get(m) or []
                    sub = [(h, hr, d) for h, hr, d in rows if hr == hname]
                    if not sub:
                        row += f"{'-':<18}"
                        continue
                    hits = [h for h, _, _ in sub]
                    pct = (1 - (sum(hits) / len(hits))) * 100
                    row += f"{pct:6.1f}% ({len(hits)}){'':<4}"
                lines.append(row.rstrip())
            lines.append('')
            globs = []
            for m in methods:
                rows = rows_by_m.get(m) or []
                if not rows:
                    globs.append(f"{m}: -")
                else:
                    hits = [h for h, _, _ in rows]
                    pct = (1 - (sum(hits) / len(hits))) * 100
                    globs.append(f"{m}: {pct:.1f}% ({len(hits)})")
            lines.append('Global por metodo: ' + ' | '.join(globs))
        return '\n'.join(lines)

    def _set_controls_busy(self, busy: bool):
        state = "disabled" if busy else "readonly"
        try:
            self.combo_loteria.configure(state=state)
        except Exception:
            pass
        try:
            self.combo_metodo.configure(state=state)
        except Exception:
            pass
        try:
            self.combo_top.configure(state=state)
        except Exception:
            pass

    def _comparar_todos_b(self):
        if self._dash_busy:
            return
        self._set_resumen_tree([])
        self.text_resultados.delete("1.0", "end")
        loteria = self.combo_loteria.get()
        if not loteria:
            return
        analizador = self.controller.get_analizador()
        if analizador is None:
            self.text_resultados.insert("end", "Analizador no disponible.")
            return
        excel = self.controller.get_excel_path(loteria)
        if not excel or not self.controller.file_exists(excel):
            self.text_resultados.insert("end", f"Archivo no encontrado: {excel}")
            return
        top_k = self._current_top_k()
        sig = self._file_sig(excel)
        cache_key = ("ALL", loteria, excel, sig, top_k)
        if cache_key in self._dash_cache:
            cached = self._dash_cache[cache_key]
            self._apply_compare_result(cached["rows_by_m"], cached.get("errors", []), loteria, top_k)
            return
        self._dash_busy = True
        self._set_controls_busy(True)
        try:
            self.controller.set_status_left(f"{loteria}: calculando comparación Top-{top_k}…")
        except Exception:
            pass

        def worker():
            try:
                datos = self.controller.load_data(excel)
                if datos is None or len(datos) < 2:
                    self.after(0, lambda: self._finish_compare_error("Datos insuficientes.", loteria))
                    return
                rows_by_m = {}
                errors = []
                for m in DASH_METODOS:
                    try:
                        rows_by_m[m] = self._calc_hits_by_method(analizador, datos, m, top_k=top_k)
                    except Exception as e:
                        rows_by_m[m] = []
                        errors.append(f"{m}: {e}")
                self._dash_cache[cache_key] = {"rows_by_m": rows_by_m, "errors": errors}
                self.after(0, lambda: self._apply_compare_result(rows_by_m, errors, loteria, top_k))
            except Exception as e:
                err = str(e)
                self.after(0, lambda msg=err: self._finish_compare_error(f"ERROR: {msg}", loteria))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_compare_error(self, msg, loteria):
        self._dash_busy = False
        self._set_controls_busy(False)
        self.text_resultados.delete("1.0", "end")
        self.text_resultados.insert("end", msg)
        try:
            self.controller.set_status_left("Error en comparación")
        except Exception:
            pass

    def _apply_compare_result(self, rows_by_m, errors, loteria, top_k):
        self._dash_busy = False
        self._set_controls_busy(False)
        self.text_resultados.delete("1.0", "end")
        out = []
        out.append("=" * 90)
        out.append(f"  COMPARACION TODOS LOS METODOS (Top-{top_k}) - {loteria}")
        counts = [len(rows_by_m[m]) for m in DASH_METODOS if rows_by_m.get(m)]
        if counts:
            out.append(f"  Sorteos analizados (min/max): {min(counts)} / {max(counts)}")
        if errors:
            out.append("  Errores por metodo: " + "; ".join(errors))
        out.append("=" * 90)
        resumen_rows = []
        for m in DASH_METODOS:
            rows = rows_by_m.get(m) or []
            if not rows:
                resumen_rows.append({"Método": m, "Muestras": 0, "Aciertos %": "-", "Fallos %": "-"})
            else:
                hits = [h for h, _, _ in rows]
                n = len(hits)
                acc = sum(hits) / n * 100.0
                fail = (1 - sum(hits) / n) * 100.0
                resumen_rows.append({"Método": m, "Muestras": n, "Aciertos %": f"{acc:.1f}", "Fallos %": f"{fail:.1f}"})
        self._set_resumen_tree(resumen_rows)
        try:
            self.controller.set_status_left(f"{loteria}: comparación Top-{top_k} lista")
        except Exception:
            pass
        out.append('')
        out.append(self._build_cross_table_text(rows_by_m, 'acierto_dia', top_k=top_k))
        out.append('')
        out.append(self._build_cross_table_text(rows_by_m, 'acierto_hora', top_k=top_k))
        out.append('')
        out.append(self._build_cross_table_text(rows_by_m, 'fallo_dia', top_k=top_k))
        out.append('')
        out.append(self._build_cross_table_text(rows_by_m, 'fallo_hora', top_k=top_k))
        out.append('')
        self.text_resultados.insert("end", '\n'.join(out))

    def _print_aciertos_por_dia(self, analizador, datos, metodo):
        top_k = self._current_top_k()
        rows = self._calc_hits_by_method(analizador, datos, metodo, top_k=top_k)
        if not rows:
            print("No se generaron resultados")
            return
        DIA_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        df_res = pd.DataFrame([{'dia': d, 'hit': h} for h, _, d in rows])
        print(f"\n{'='*60}")
        print(f"  ACIERTOS POR DIA - Metodo: {metodo} (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Dia':<12} {'% Acierto':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for dia_en in DIA_ORDER:
            sub = df_res[df_res['dia'] == dia_en]
            if len(sub) == 0:
                continue
            pct = sub['hit'].mean() * 100
            print(f"{DIA_NOMBRE[dia_en]:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['hit'].mean()*100:.1f}%")
        if not df_res.empty:
            best_dia = df_res.groupby('dia')['hit'].mean().idxmax()
            best_val = df_res.groupby('dia')['hit'].mean().max() * 100
            print(f"  Mejor dia: {DIA_NOMBRE.get(best_dia, best_dia)} ({best_val:.1f}%)")
        print(f"\n{'='*60}\n")

    def _print_aciertos_por_hora(self, analizador, datos, metodo):
        top_k = self._current_top_k()
        rows = self._calc_hits_by_method(analizador, datos, metodo, top_k=top_k)
        if not rows:
            print("No se generaron resultados")
            return
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        df_res = pd.DataFrame([{'hora': h, 'hit': hi} for hi, h, _ in rows])
        print(f"\n{'='*60}")
        print(f"  ACIERTOS POR HORA - Metodo: {metodo} (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Hora':<12} {'% Acierto':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for h in HORA_ORDER:
            sub = df_res[df_res['hora'] == h]
            if len(sub) == 0:
                continue
            pct = sub['hit'].mean() * 100
            print(f"{h:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['hit'].mean()*100:.1f}%")
        if not df_res.empty:
            best_h = df_res.groupby('hora')['hit'].mean().idxmax()
            best_val = df_res.groupby('hora')['hit'].mean().max() * 100
            print(f"  Mejor hora: {best_h} ({best_val:.1f}%)")
        print(f"\n{'='*60}\n")

    def _print_fallos_por_dia(self, analizador, datos, metodo):
        top_k = self._current_top_k()
        rows = self._calc_hits_by_method(analizador, datos, metodo, top_k=top_k)
        if not rows:
            print("No se generaron resultados")
            return
        DIA_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        DIA_NOMBRE = {'Monday':'Lunes','Tuesday':'Martes','Wednesday':'Miercoles','Thursday':'Jueves','Friday':'Viernes','Saturday':'Sabado','Sunday':'Domingo'}
        df_res = pd.DataFrame([{'dia': d, 'fallo': (not h)} for h, _, d in rows])
        print(f"\n{'='*60}")
        print(f"  FALLOS POR DIA - Metodo: {metodo} (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Dia':<12} {'% Fallo':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for dia_en in DIA_ORDER:
            sub = df_res[df_res['dia'] == dia_en]
            if len(sub) == 0:
                continue
            pct = sub['fallo'].mean() * 100
            print(f"{DIA_NOMBRE[dia_en]:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['fallo'].mean()*100:.1f}%")
        print(f"\n{'='*60}\n")

    def _print_fallos_por_hora(self, analizador, datos, metodo):
        top_k = self._current_top_k()
        rows = self._calc_hits_by_method(analizador, datos, metodo, top_k=top_k)
        if not rows:
            print("No se generaron resultados")
            return
        HORA_ORDER = ['08:00 AM','09:00 AM','10:00 AM','11:00 AM','12:00 PM','01:00 PM',
                      '02:00 PM','03:00 PM','04:00 PM','05:00 PM','06:00 PM','07:00 PM']
        df_res = pd.DataFrame([{'hora': h, 'fallo': (not hi)} for hi, h, _ in rows])
        print(f"\n{'='*60}")
        print(f"  FALLOS POR HORA - Metodo: {metodo} (Top-{top_k})")
        print(f"  Basado en {len(df_res)} sorteos analizados")
        print(f"{'='*60}")
        print(f"\n{'Hora':<12} {'% Fallo':<12} {'Sorteos':<8}")
        print(f"{'-'*32}")
        for h in HORA_ORDER:
            sub = df_res[df_res['hora'] == h]
            if len(sub) == 0:
                continue
            pct = sub['fallo'].mean() * 100
            print(f"{h:<12} {pct:<12.1f}% {len(sub):<8}")
        print(f"\n  Global: {df_res['fallo'].mean()*100:.1f}%")
        print(f"\n{'='*60}\n")

    def _run_analysis(self, func, *args, **kwargs):
        if self._dash_busy:
            return
        self._set_resumen_tree([])
        self.text_resultados.delete("1.0", "end")
        loteria = self.combo_loteria.get()
        analizador = self.controller.get_analizador()
        if analizador is None:
            return
        excel = self.controller.get_excel_path(loteria)
        if not excel or not self.controller.file_exists(excel):
            self.text_resultados.insert("end", f"Archivo no encontrado: {excel}")
            try:
                self.controller.set_status_left("Archivo no encontrado")
            except Exception:
                pass
            return
        top_k = self._current_top_k()
        sig = self._file_sig(excel)
        metodo = self.combo_metodo.get() or DASH_METODOS[0]
        cache_key = (metodo, loteria, excel, sig, top_k)
        if cache_key in self._dash_cache:
            output = self._dash_cache[cache_key]
            self.text_resultados.insert("end", output)
            try:
                self.controller.set_status_left(f"{loteria}: análisis listo (caché)")
            except Exception:
                pass
            return
        self._dash_busy = True
        self._set_controls_busy(True)
        try:
            self.controller.set_status_left(f"{loteria}: calculando {metodo}…")
        except Exception:
            pass

        def worker():
            try:
                datos = self.controller.load_data(excel)
                if datos is None or len(datos) < 2:
                    self.after(0, lambda: self._finish_run_error("Datos insuficientes.", loteria))
                    return
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    func(analizador, datos, *args, **kwargs)
                text = output.getvalue()
                self._dash_cache[cache_key] = text
                self.after(0, lambda t=text: self._finish_run_ok(t, loteria))
            except Exception as e:
                err = str(e)
                self.after(0, lambda msg=err: self._finish_run_error(f"ERROR: {msg}", loteria))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_run_ok(self, text, loteria):
        self._dash_busy = False
        self._set_controls_busy(False)
        self.text_resultados.delete("1.0", "end")
        self.text_resultados.insert("end", text)
        try:
            self.controller.set_status_left(f"{loteria}: análisis listo")
        except Exception:
            pass

    def _finish_run_error(self, msg, loteria):
        self._dash_busy = False
        self._set_controls_busy(False)
        self.text_resultados.delete("1.0", "end")
        self.text_resultados.insert("end", msg)
        try:
            self.controller.set_status_left("Error en análisis")
        except Exception:
            pass

    def _aciertos_dia(self):
        metodo = self.combo_metodo.get() or DASH_METODOS[0]
        self._run_analysis(lambda a, d: self._print_aciertos_por_dia(a, d, metodo))

    def _aciertos_hora(self):
        metodo = self.combo_metodo.get() or DASH_METODOS[0]
        self._run_analysis(lambda a, d: self._print_aciertos_por_hora(a, d, metodo))

    def _fallos_dia(self):
        metodo = self.combo_metodo.get() or DASH_METODOS[0]
        self._run_analysis(lambda a, d: self._print_fallos_por_dia(a, d, metodo))

    def _fallos_hora(self):
        metodo = self.combo_metodo.get() or DASH_METODOS[0]
        self._run_analysis(lambda a, d: self._print_fallos_por_hora(a, d, metodo))

    def _limpiar_resultados(self):
        self.tree_resumen.delete(*self.tree_resumen.get_children())
        self.text_resultados.delete("1.0", "end")

    def _set_resumen_tree(self, rows):
        """rows: list of tuples/dicts with keys Metodo, Muestras, Aciertos%, Fallos%."""
        self.tree_resumen.delete(*self.tree_resumen.get_children())
        if not rows:
            self.tree_resumen.configure(columns=())
            self.tree_resumen["show"] = "headings"
            return
        cols = list(rows[0].keys())
        self.tree_resumen.configure(columns=cols, show="headings")
        for c in cols:
            self.tree_resumen.heading(c, text=c)
            if c == "Método":
                self.tree_resumen.column(c, width=160, anchor="w", stretch=True)
            else:
                self.tree_resumen.column(c, width=110, anchor="center", stretch=False)
        for r in rows:
            self.tree_resumen.insert("", "end", values=[r.get(c, "") for c in cols])

    def _resultados_dia(self):
        loteria = self.combo_loteria.get()
        excel = self.controller.get_excel_path(loteria)
        if not excel or not self.controller.file_exists(excel):
            self._set_resumen_tree([])
            self.text_resultados.insert("end", f"Archivo no encontrado: {excel}")
            return
        try:
            df = pd.read_excel(excel)
            if df.empty:
                self._set_resumen_tree([])
                self.text_resultados.insert("end", "No hay datos.")
                return
            last = df.tail(10)
            self._set_resumen_tree([])
            self.text_resultados.insert("end", f"Archivo: {excel}\nÚltimos 10 registros:\n")
            self.text_resultados.insert("end", last.to_string(index=False) + "\n")
            try:
                df['Fecha'] = pd.to_datetime(df['Fecha']).dt.date
                today = datetime.date.today()
                df_today = df[df['Fecha'] == today]
                if df_today.empty:
                    self.text_resultados.insert("end", f"\nNo hay sorteos registrados para hoy ({today}).\n")
                else:
                    registros = df_today[['Hora', 'Animal', 'Numero']].sort_values('Hora')
                    self.text_resultados.insert("end", f"\nSORTEOS HOY ({today}) ({len(registros)}):\n")
                    self.text_resultados.insert("end", registros.to_string(index=False) + "\n")
            except Exception:
                pass
        except Exception as e:
            self._set_resumen_tree([])
            self.text_resultados.insert("end", f"ERROR: {e}")

    def set_lottery(self, name):
        loterias = self.controller.get_lotteries()
        if name in loterias:
            self.combo_loteria.current(loterias.index(name))

    def set_sensitive(self, state):
        self.combo_loteria.configure(state="readonly" if state else "disabled")