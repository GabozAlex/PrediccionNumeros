import tkinter as tk
from tkinter import ttk, messagebox

from ui.style import apply_scrolledtext_style, center_window
from ui.widgets.tooltips import ToolTip

METODOS_BASE = [
    "GxHora", "Markov", "Markov x Hora", "Markov x Dia",
    "Frecuencia x Hora", "Frecuencia Global", "Híbrido Inteligente"
]


def metodos_ml_disponibles():
    """{etiqueta_combo: slug} de los modelos ML con dependencias instaladas."""
    try:
        from loteria_ml import modelos_disponibles
        disponibles = modelos_disponibles()
    except Exception:
        return {}

    metodos = {f"ML: {label}": slug for slug, label in disponibles.items()}
    if 'random_forest' in disponibles:
        metodos["ML + Markov (RF)"] = "random_forest+markov"
    return metodos


METODO_INFO = {
    "Markov": {
        "titulo": "Markov (transiciones globales)",
        "que_hace": "Usa las probabilidades de transición entre números/animales consecutivos en todo el historial (pares que salieron después de otro). Ordena los números con mayor probabilidad de seguir al último resultado.",
        "como_se_muestra": "Tabla: #, Num, Animal. “Ver top por hora” muestra, por cada hora, el top basado en esa lógica con el marcador Score (peso/combinación mostrado por el backend según el método). “Último sorteo” indica el último registro usado.",
        "notas": "No separa por hora del día salvo que el método lo indique (este es global). Top aplica el filtro que elijas (Top 5–25) en la tabla principal.",
    },
    "Markov x Hora": {
        "titulo": "Markov x Hora",
        "que_hace": "Combina transiciones de Markov con el contexto de la hora (parejas/horarios). Prioriza números que suelen aparecer después del último resultado en la franja horaria.",
        "como_se_muestra": "Tabla principal: #, Num, Animal (Top elegido). “Ver top por hora” abre un desglose por hora: #, Num, Animal, Score por esa hora/franja.",
        "notas": "Útil si hay patrones horarios fuertes; depende de datos suficientes por hora.",
    },
    "Markov x Dia": {
        "titulo": "Markov x Día",
        "que_hace": "Usa matrices de transición por día de la semana (lunes, martes, etc.) según el historial. Busca qué suele seguir al último número ese día.",
        "como_se_muestra": "Tabla principal: #, Num, Animal. Puede incluir “por hora” en los datos según implementación; si aparece en “Ver top por hora”, verás #, Num, Animal, Score.",
        "notas": "Si un día tiene pocos datos, la predicción puede ser menos estable.",
    },
    "Frecuencia x Hora": {
        "titulo": "Frecuencia x Hora",
        "que_hace": "Clasifica animales/números por frecuencia histórica en cada hora del día (lo más frecuente en esa hora).",
        "como_se_muestra": "Tabla principal: ranking por hora o combinación según el backend (ver etiqueta “Último sorteo”). “Ver top por hora” muestra #, Num, Animal, Score (frecuencia/puntaje por hora).",
        "notas": "Método estadístico simple; no usa la secuencia Markov directa como núcleo.",
    },
    "Frecuencia Global": {
        "titulo": "Frecuencia Global",
        "que_hace": "Cuenta apariciones históricas totales de cada número/animal en todo el dataset y los ordena de mayor a menor frecuencia.",
        "como_se_muestra": "Tabla: #, Num, Animal con Top elegido. Suele no tener desglose útil por hora en “Ver top por hora” (puede mostrar info limitada).",
        "notas": "Ignora hora y secuencia; solo popularidad histórica global.",
    },
    "Híbrido Inteligente": {
        "titulo": "Híbrido Inteligente",
        "que_hace": "Combina varias señales (por ejemplo Markov + hora + frecuencias u otros pesos definidos en el analizador) para un ranking combinado.",
        "como_se_muestra": "Tabla principal: #, Num, Animal. “Ver top por hora” puede mostrar #, Num, Animal, Score si el backend incluye `por_hora`.",
        "notas": "El significado exacto del Score depende del modelo interno (probabilidad combinada/puntaje).",
    },
}


class PredictionTab(ttk.Frame):
    def __init__(self, parent, controller, **kwargs):
        super().__init__(parent, **kwargs)
        self.controller = controller
        self.last_prediction_data = None
        self._build()

    def _build(self):
        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="Predicción de Próximo Sorteo", style="Title.TLabel").pack(pady=(0, 12), anchor="w")

        pred_frame = ttk.LabelFrame(main_frame, text="Predicción", padding=12)
        pred_frame.pack(fill="x", pady=(0, 12))

        row0 = ttk.Frame(pred_frame)
        row0.pack(fill="x", pady=5)
        ttk.Label(row0, text="Lotería:", width=12).pack(side="left")
        loterias = self.controller.get_lotteries()
        self.combo_loteria = ttk.Combobox(row0, values=loterias, state="readonly", width=25)
        self.combo_loteria.pack(side="left", padx=5)
        if loterias:
            self.combo_loteria.current(0)
        self.combo_loteria.bind("<<ComboboxSelected>>", self._on_lottery_change)

        row1 = ttk.Frame(pred_frame)
        row1.pack(fill="x", pady=5)
        ttk.Label(row1, text="Método:", width=12).pack(side="left")
        self.combo_metodo = ttk.Combobox(row1, values=(
            METODOS_BASE + list(metodos_ml_disponibles().keys())
        ), state="readonly", width=26)
        self.combo_metodo.pack(side="left", padx=5)
        self.combo_metodo.current(0)

        ttk.Label(row1, text="Top:").pack(side="left", padx=(15, 0))
        self.combo_top_k = ttk.Combobox(row1, values=["Top 5", "Top 10", "Top 15", "Top 20", "Top 25"],
                                             state="readonly", width=7)
        self.combo_top_k.pack(side="left", padx=5)
        self.combo_top_k.current(4)
        self.combo_top_k.bind("<<ComboboxSelected>>", self._on_top_k_change)

        self.btn_predecir = ttk.Button(row1, text="🔮 Predecir", command=self._predecir, style="Accent.TButton")
        self.btn_predecir.pack(side="left", padx=10)
        ToolTip(self.btn_predecir, "Calcula el Top según el método y la lotería seleccionados.")

        self.btn_ver_top = ttk.Button(row1, text="🕐 Ver top por hora", command=self._ver_top_por_hora)
        self.btn_ver_top.pack(side="left", padx=5)
        ToolTip(self.btn_ver_top, "Muestra el desglose por hora si el método lo incluye (usa la última predicción).")

        self.btn_info = ttk.Button(row1, text="ℹ️ Info método", command=self._mostrar_info_metodo)
        self.btn_info.pack(side="left", padx=5)
        ToolTip(self.btn_info, "Explica qué hace el método seleccionado y cómo se interpreta la tabla.")

        self.btn_comparar = ttk.Button(row1, text="⚖️ Comparar", command=self._comparar_metodos)
        self.btn_comparar.pack(side="left", padx=5)
        ToolTip(self.btn_comparar, "Enfrenta dos métodos sobre los mismos datos: coincidencias en el Top y Scores lado a lado.")

        self.btn_reentrenar = ttk.Button(row1, text="♻️ Reentrenar", command=self._reentrenar_ml)
        self.btn_reentrenar.pack(side="left", padx=5)
        ToolTip(self.btn_reentrenar, "Vuelve a entrenar con todo el historial el modelo ML del método seleccionado.")

        self.lbl_ultimo = ttk.Label(main_frame, text="", style="Small.TLabel", anchor="w", wraplength=900)
        self.lbl_ultimo.pack(fill="x", pady=(0, 5))
        try:
            self.lbl_ultimo.bind("<Configure>", lambda e: self.lbl_ultimo.configure(wraplength=max(200, e.width - 8)))
        except Exception:
            pass

        results_frame = ttk.LabelFrame(main_frame, text="Resultados", padding=12)
        results_frame.pack(fill="both", expand=True, pady=(0, 8))

        tree_frame = ttk.Frame(results_frame)
        tree_frame.pack(fill="both", expand=True)

        columns = ("#", "Num", "Animal", "Score")
        self.tree_resultados = ttk.Treeview(tree_frame, columns=columns, show="headings", height=14)
        self.tree_resultados.heading("#", text="#")
        self.tree_resultados.heading("Num", text="Num")
        self.tree_resultados.heading("Animal", text="Animal")
        self.tree_resultados.heading("Score", text="Score")
        self.tree_resultados.column("#", width=40, anchor="center")
        self.tree_resultados.column("Num", width=50, anchor="center")
        self.tree_resultados.column("Animal", width=160, anchor="w")
        self.tree_resultados.column("Score", width=70, anchor="center")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree_resultados.yview)
        self.tree_resultados.configure(yscrollcommand=vsb.set)
        self.tree_resultados.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.lbl_aviso = ttk.Label(main_frame, text="", style="Muted.TLabel", anchor="w", wraplength=900)
        self.lbl_aviso.pack(fill="x", pady=(0, 6))
        try:
            self.lbl_aviso.bind("<Configure>", lambda e: self.lbl_aviso.configure(wraplength=max(200, e.width - 8)))
        except Exception:
            pass

        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.pack(fill="x", pady=(0, 5))
        self.status_label = ttk.Label(bottom_frame, text="Listo", style="Small.TLabel")
        self.status_label.pack(side="left", padx=10)
        ttk.Button(bottom_frame, text="Limpiar", command=self._limpiar).pack(side="right", padx=5)

    def _on_lottery_change(self, event=None):
        """Sincroniza la lotería elegida aquí con el resto de la app."""
        sel = self.combo_loteria.get()
        if sel:
            self.controller.set_lottery(sel)

    def _on_top_k_change(self, event=None):
        if self.last_prediction_data:
            self._mostrar_prediccion(self.last_prediction_data)

    def set_status(self, msg):
        self.status_label.configure(text=msg)
        self.update_idletasks()

    def _current_top_k(self):
        return {"Top 5": 5, "Top 10": 10, "Top 15": 15, "Top 20": 20, "Top 25": 25}.get(
            self.combo_top_k.get(), 25)

    def _predecir(self):
        self._limpiar_tree()
        self.lbl_ultimo.configure(text="")

        metodo = self.combo_metodo.get()
        top_k = 38

        loteria = self.combo_loteria.get()
        analizador = self.controller.get_analizador()
        if analizador is None:
            return

        excel = self.controller.get_excel_path(loteria)
        if not excel or not self.controller.file_exists(excel):
            messagebox.showerror("Error", f"Archivo no encontrado: {excel}")
            return

        try:
            self.set_status("Cargando datos...")
            try:
                self.controller.set_status_left(f"{loteria}: cargando datos…")
            except Exception:
                pass
            datos = self.controller.load_data(excel)
            if datos is None or len(datos) < 2:
                messagebox.showerror("Error", "Datos insuficientes")
                return
        except Exception as e:
            messagebox.showerror("Error", f"Error cargando datos: {e}")
            try:
                self.controller.set_status_left("Error al cargar datos")
            except Exception:
                pass
            return

        try:
            self.set_status("Recalculando predicción...")
            try:
                self.controller.set_status_left(f"{loteria}: {metodo}…")
            except Exception:
                pass
            data = self._calcular_metodo(metodo, analizador, datos, top_k=top_k)
            if data is None:
                self.set_status("Listo")
                return

            self.last_prediction_data = data
            self._mostrar_prediccion(data)
            total = len(self.tree_resultados.get_children())
            self.set_status(f"{total} animales mostrados")
            try:
                self.controller.set_status_left(f"{loteria}: {total} en Top")
            except Exception:
                pass
        except Exception as e:
            messagebox.showerror("Error", f"Error en predicción: {e}")
            self.set_status("Error")
            try:
                self.controller.set_status_left("Error en predicción")
            except Exception:
                pass
        self.set_status("Listo")

    def _calcular_metodo(self, metodo, analizador, datos, top_k=38, interactivo=True):
        """Ejecuta un método y devuelve su estructura de predicción.

        `interactivo=False` evita diálogos (por ejemplo, al comparar dos métodos).
        """
        if metodo == "GxHora":
            return analizador.generar_prediccion_gxhora(datos, top_k=top_k)
        if metodo == "Markov":
            return analizador.generar_prediccion_markov(datos, top_k=top_k)
        if metodo == "Markov x Hora":
            return analizador.generar_prediccion_markov_hora(datos, top_k=top_k)
        if metodo == "Markov x Dia":
            return analizador.prediccion_markov_dia_semana(datos, top_k=top_k)
        if metodo == "Frecuencia x Hora":
            return analizador.probabilidad_maxima_por_hora(datos)
        if metodo == "Frecuencia Global":
            return analizador.frecuencia_global(datos)
        if metodo == "Híbrido Inteligente":
            return analizador.predecir_hibrido(datos, top_k=top_k)
        if metodo in metodos_ml_disponibles():
            return self._predecir_ml(analizador, datos, metodo, top_k, interactivo=interactivo)
        raise ValueError(f"Método desconocido: {metodo}")

    def _mostrar_prediccion(self, data, top_k=None):
        if not data or 'top' not in data:
            return
        if top_k is None:
            top_k = self._current_top_k()
        self._limpiar_tree()
        for item in data.get('top', [])[:top_k]:
            self.tree_resultados.insert('', 'end', values=(
                item.get('rank', ''), item.get('num', ''), item.get('animal', ''),
                item.get('score', '')
            ))
        # Actualizar label "Último sorteo" con nombre de lotería
        u = data.get('ultimo', {})
        if u:
            loteria = self.combo_loteria.get()
            txt = f"{loteria} | Último sorteo: {u.get('fecha','')}  {u.get('hora','')}  —  {u.get('animal','')} (#{u.get('num','')})"
            self.lbl_ultimo.configure(text=txt)
        self._actualizar_aviso(data)

    def _actualizar_aviso(self, data):
        """Aviso de incertidumbre junto al Score: métricas honestas del modelo."""
        modelo = data.get('modelo')
        if not modelo:
            self.lbl_aviso.configure(
                text="Método estadístico: el Score no es una probabilidad calibrada. "
                     "Contrasta siempre con el azar (Top-25 ≈ 67,6 % con 37 clases)."
            )
            return

        metricas = data.get('metricas') or {}
        partes = []
        top25 = metricas.get('top25')
        base = metricas.get('baseline_top25')
        if top25 is not None:
            txt = f"Holdout Top-25 {top25 * 100:.1f} %"
            if base:
                delta = (top25 - base) * 100
                txt += f" vs azar {base * 100:.1f} % ({delta:+.1f} pts)"
                if delta < 1.8:
                    txt += "; dentro del ruido (<1,8 pts)"
                else:
                    txt += "; un solo holdout no basta para declararlo señal"
            partes.append(txt)
        else:
            partes.append("sin métricas de holdout disponibles")

        hasta = data.get('entrenado_hasta')
        if hasta:
            partes.append(f"entrenado hasta {str(hasta)[:10]}")
            if self._modelo_desactualizado(hasta, data.get('ultimo', {})):
                partes.append("⚠️ no incluye los últimos sorteos: usa ♻️ Reentrenar")

        self.lbl_aviso.configure(text="⚠️ " + " · ".join(partes) + ".")

    @staticmethod
    def _modelo_desactualizado(entrenado_hasta, ultimo):
        try:
            import pandas as pd
            hasta = pd.to_datetime(entrenado_hasta, errors='coerce')
            fecha = pd.to_datetime(ultimo.get('fecha'), errors='coerce')
            if pd.isna(hasta) or pd.isna(fecha):
                return False
            return hasta.normalize() < fecha.normalize()
        except Exception:
            return False

    def _predecir_ml(self, analizador, datos, metodo, top_k, interactivo=True):
        """Predice con un modelo ML; si no está entrenado, ofrece entrenarlo."""
        slug = metodos_ml_disponibles().get(metodo)
        if slug is None:
            messagebox.showerror("Error", f"Modelo no disponible: {metodo}")
            return None

        combinar_markov = slug.endswith('+markov')
        slug_base = slug[:-len('+markov')] if combinar_markov else slug

        try:
            self.set_status(f"Prediciendo con {metodo}…")
            return analizador.predecir_con_modelo(
                slug_base, datos, top_k=top_k, combinar_markov=combinar_markov
            )
        except FileNotFoundError:
            if not interactivo:
                return None
        except Exception as e:
            messagebox.showerror("Error", f"Error usando el modelo: {e}")
            return None

        if not interactivo:
            return None

        if not messagebox.askyesno(
            "Modelo no entrenado",
            f"No hay un modelo '{slug_base}' entrenado para esta lotería "
            "con el conjunto de features actual (o quedó desactualizado).\n\n"
            "¿Entrenarlo ahora? Se ejecuta en segundo plano y, al terminar, "
            "la predicción se recalcula sola."
        ):
            return None

        from ui.dialogs.progress import ProgressDialog
        self.set_status(f"Entrenando {metodo}…")
        ProgressDialog(
            self, f"Entrenando {metodo}", analizador.entrenar_modelo,
            args=(slug_base, datos), on_done=self._predecir,
        )
        return None

    def _reentrenar_ml(self):
        """Reentrena con todo el historial el modelo ML del método actual."""
        metodo = self.combo_metodo.get()
        slug = metodos_ml_disponibles().get(metodo, '')
        slug_base = slug[:-len('+markov')] if slug.endswith('+markov') else slug
        if not slug_base:
            slug_base = 'random_forest'

        loteria = self.combo_loteria.get()
        analizador = self.controller.get_analizador()
        if analizador is None:
            return
        excel = self.controller.get_excel_path(loteria)
        if not excel or not self.controller.file_exists(excel):
            messagebox.showerror("Error", f"Archivo no encontrado: {excel}")
            return

        if not messagebox.askyesno(
            "Reentrenar modelo",
            f"¿Reentrenar '{slug_base}' con todo el historial de {loteria}?\n\n"
            "Se evaluará en holdout temporal y se guardará una versión nueva. "
            "El modelo anterior no se borra.",
        ):
            return

        try:
            datos = self.controller.load_data(excel)
        except Exception as e:
            messagebox.showerror("Error", f"Error cargando datos: {e}")
            return

        from ui.dialogs.progress import ProgressDialog
        self.set_status(f"Reentrenando {slug_base}…")
        ProgressDialog(
            self, f"Reentrenando {slug_base}", analizador.entrenar_modelo,
            args=(slug_base, datos), on_done=self._predecir,
        )

    def _comparar_metodos(self):
        """Enfrenta dos métodos sobre los mismos datos en una ventana aparte."""
        loteria = self.combo_loteria.get()
        analizador = self.controller.get_analizador()
        if analizador is None:
            return
        excel = self.controller.get_excel_path(loteria)
        if not excel or not self.controller.file_exists(excel):
            messagebox.showerror("Error", f"Archivo no encontrado: {excel}")
            return

        try:
            self.set_status("Cargando datos para comparar…")
            datos = self.controller.load_data(excel)
        except Exception as e:
            messagebox.showerror("Error", f"Error cargando datos: {e}")
            return
        if datos is None or len(datos) < 2:
            messagebox.showerror("Error", "Datos insuficientes")
            return

        metodos = METODOS_BASE + list(metodos_ml_disponibles().keys())
        actual = self.combo_metodo.get()
        top_k = self._current_top_k()

        dialog = tk.Toplevel(self)
        dialog.title(f"Comparar métodos — {loteria}")
        dialog.geometry("820x560")
        dialog.transient(self)
        center_window(dialog, self, minsize=(680, 420))

        frm = ttk.Frame(dialog, padding=10)
        frm.pack(fill="both", expand=True)

        row = ttk.Frame(frm)
        row.pack(fill="x", pady=(0, 8))
        ttk.Label(row, text="Método A:").pack(side="left")
        combo_a = ttk.Combobox(row, values=metodos, state="readonly", width=24)
        combo_a.pack(side="left", padx=6)
        if actual in metodos:
            combo_a.current(metodos.index(actual))
        elif metodos:
            combo_a.current(0)
        ttk.Label(row, text="Método B:").pack(side="left", padx=(12, 0))
        combo_b = ttk.Combobox(row, values=metodos, state="readonly", width=24)
        combo_b.pack(side="left", padx=6)
        if "Markov" in metodos:
            combo_b.current(metodos.index("Markov"))
        elif len(metodos) > 1:
            combo_b.current(1)

        columns = ("#", "Num A", "Animal A", "Score A", "Num B", "Animal B", "Score B", "En B")
        tree = ttk.Treeview(frm, columns=columns, show="headings", height=16)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=70 if col != "Animal A" and col != "Animal B" else 120,
                        anchor="center" if col not in ("Animal A", "Animal B") else "w")
        tree.pack(fill="both", expand=True)

        resumen = ttk.Label(frm, text="", style="Small.TLabel", anchor="w", wraplength=760)
        resumen.pack(fill="x", pady=(8, 0))

        def ejecutar():
            tree.delete(*tree.get_children())
            try:
                a = self._calcular_metodo(combo_a.get(), analizador, datos, top_k=38, interactivo=False)
                b = self._calcular_metodo(combo_b.get(), analizador, datos, top_k=38, interactivo=False)
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo comparar: {e}", parent=dialog)
                return
            if a is None or b is None:
                messagebox.showwarning(
                    "Modelo no entrenado",
                    "Alguno de los métodos ML no tiene modelo entrenado para esta lotería. "
                    "Entrénalo primero con ♻️ Reentrenar.",
                    parent=dialog,
                )
                return

            top_a = {it.get('num'): it for it in a.get('top', [])[:top_k]}
            top_b = {it.get('num'): it for it in b.get('top', [])[:top_k]}
            nums_b = set(top_b)

            coincidencias = 0
            mismo_puesto = 0
            for rank in range(1, top_k + 1):
                it_a = a.get('top', [])[rank - 1] if rank <= len(a.get('top', [])) else {}
                it_b = b.get('top', [])[rank - 1] if rank <= len(b.get('top', [])) else {}
                num_a, num_b = it_a.get('num'), it_b.get('num')
                en_b = "✓" if num_a in nums_b else ""
                if num_a in nums_b:
                    coincidencias += 1
                if num_a == num_b:
                    mismo_puesto += 1
                tree.insert('', 'end', values=(
                    rank,
                    num_a if num_a is not None else '',
                    it_a.get('animal', ''),
                    it_a.get('score', ''),
                    num_b if num_b is not None else '',
                    it_b.get('animal', ''),
                    it_b.get('score', ''),
                    en_b,
                ))

            pct = (coincidencias / top_k * 100) if top_k else 0
            resumen.configure(
                text=f"Top-{top_k}: {coincidencias}/{top_k} números de A están también en B "
                     f"({pct:.0f} %); {mismo_puesto} coinciden en el mismo puesto. "
                     "Un solapamiento alto no implica acierto: compara ambos contra el azar."
            )
            self.set_status("Comparación lista")

        ttk.Button(row, text="Comparar", command=ejecutar, style="Accent.TButton").pack(side="left", padx=(12, 0))
        ejecutar()

    def _mostrar_info_metodo(self):
        metodo = self.combo_metodo.get() or "?"
        if metodo.startswith("ML + Markov"):
            info = {
                "titulo": metodo,
                "que_hace": "Promedio de dos distribuciones sobre los 38 animales: la probabilidad "
                            "del modelo Random Forest entrenado y la probabilidad de transición de "
                            "Markov(1) desde el último resultado. Peso 50/50 por defecto.",
                "como_se_muestra": "Tabla: #, Num, Animal y Score (probabilidad combinada %).",
                "notas": "El ensemble suele acercar el modelo a Markov más que superarlo. Con el "
                         "conjunto limpio de 11 features, su intervalo de confianza al 95 % se "
                         "solapa con el de Markov. Compara siempre contra el azar (25/37 ≈ 67,6 %).",
            }
        elif metodo.startswith("ML: "):
            info = {
                "titulo": metodo,
                "que_hace": "Usa un modelo de Machine Learning entrenado con el historial: "
                            "aprende la relación entre las 11 features del sorteo anterior "
                            "(número previo, lags, media/desviación de 5, color/paridad/grupo previos) "
                            "y el animal que sale después. Devuelve una probabilidad por animal.",
                "como_se_muestra": "Tabla: #, Num, Animal y Score (probabilidad estimada %). "
                                   "El top se ordena de mayor a menor probabilidad.",
                "notas": "Las métricas del modelo (Top-25 y logloss) se calculan con walk-forward: "
                         "siempre sobre sorteos posteriores a los de entrenamiento. En esta lotería "
                         "ningún modelo separa su IC del 95 % del de Markov. Compara el Top-25 con "
                         "el azar (25/37 ≈ 67,6 %); si no lo supera con holgura, no aporta.",
            }
        else:
            info = METODO_INFO.get(metodo, {
                "titulo": metodo,
                "que_hace": "Sin descripción disponible.",
                "como_se_muestra": "La tabla principal muestra #, Num, Animal y Score según el Top seleccionado.",
                "notas": "",
            })
        dialog = tk.Toplevel(self)
        dialog.title(f"Info: {metodo}")
        dialog.geometry("520x420")
        dialog.transient(self)
        center_window(dialog, self, minsize=(420, 300))
        frm = ttk.Frame(dialog, padding=12)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=info["titulo"], style="Section.TLabel", wraplength=480).pack(anchor="w", pady=(0, 8))
        ttk.Label(frm, text="Qué hace", style="Small.TLabel").pack(anchor="w")
        ttk.Label(frm, text=info["que_hace"], wraplength=480, justify="left").pack(anchor="w", pady=(0, 8))
        ttk.Label(frm, text="Cómo se muestra en la app", style="Small.TLabel").pack(anchor="w")
        ttk.Label(frm, text=info["como_se_muestra"], wraplength=480, justify="left").pack(anchor="w", pady=(0, 8))
        if info.get("notas"):
            ttk.Label(frm, text="Notas", style="Small.TLabel").pack(anchor="w")
            ttk.Label(frm, text=info["notas"], wraplength=480, justify="left").pack(anchor="w", pady=(0, 8))
        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=10)
        ttk.Label(
            frm,
            text="Tabla principal: columnas # (posición), Num (número del animal), Animal.\n"
                 "‘Ver top por hora’: ventana con Hora, Top y tabla #, Num, Animal, Score (cuando el método incluye desglose por hora).",
            wraplength=480,
            justify="left",
        ).pack(anchor="w")
        btn_bar = ttk.Frame(frm)
        btn_bar.pack(fill="x", pady=(12, 0))
        ttk.Button(btn_bar, text="Cerrar", command=dialog.destroy).pack(side="right")

    def _ver_top_por_hora(self):
        data = self.last_prediction_data
        if not data or 'por_hora' not in data or not data['por_hora']:
            messagebox.showinfo("Info", "Este método no tiene desglose por hora en los datos actuales.")
            return
        dialog = tk.Toplevel(self)
        dialog.title("Top por Hora")
        dialog.geometry("460x440")
        dialog.transient(self)
        center_window(dialog, self, minsize=(420, 360))

        row = ttk.Frame(dialog, padding=8)
        row.pack(fill="x")
        ttk.Label(row, text="Hora:").pack(side="left")
        horas = list(data.get('por_hora', {}).keys())
        combo_hora = ttk.Combobox(row, values=horas, state="readonly", width=12)
        combo_hora.pack(side="left", padx=8)
        ttk.Label(row, text="Top:").pack(side="left", padx=(15, 0))
        top_values = ["Top 5", "Top 10", "Top 15", "Top 20", "Top 25", "Top 38 (Completo)"]
        combo_top = ttk.Combobox(row, values=top_values, state="readonly", width=14)
        combo_top.pack(side="left", padx=8)
        current_top = self.combo_top_k.get()
        if current_top in top_values:
            combo_top.current(top_values.index(current_top))
        else:
            combo_top.current(3)

        tree = ttk.Treeview(dialog, columns=('#', 'Num', 'Animal', 'Score'), show="headings", height=16)
        tree.heading('#', text='#')
        tree.heading('Num', text='Num')
        tree.heading('Animal', text='Animal')
        tree.heading('Score', text='Score')
        tree.column('#', width=40, anchor="center", stretch=False)
        tree.column('Num', width=50, anchor="center", stretch=False)
        tree.column('Animal', width=140, anchor="w", stretch=True)
        tree.column('Score', width=60, anchor="center", stretch=False)
        tree.pack(fill="both", expand=True, padx=8, pady=8)

        def _top_k_from_combo(val):
            mapping = {"Top 5": 5, "Top 10": 10, "Top 15": 15, "Top 20": 20, "Top 25": 25, "Top 38 (Completo)": 38}
            return mapping.get(val, 38)

        def on_select(event=None):
            h = combo_hora.get()
            top_k = _top_k_from_combo(combo_top.get())
            tree.delete(*tree.get_children())
            for idx, it in enumerate(data.get('por_hora', {}).get(h, [])[:top_k], 1):
                tree.insert('', 'end', values=(idx, it.get('num', ''), it.get('animal', ''), it.get('score', '')))

        combo_hora.bind("<<ComboboxSelected>>", on_select)
        combo_top.bind("<<ComboboxSelected>>", on_select)

        if horas:
            combo_hora.current(0)
            on_select()

    def _limpiar(self):
        self._limpiar_tree()
        self.lbl_ultimo.configure(text="")
        self.lbl_aviso.configure(text="")
        self.last_prediction_data = None
        self.set_status("Listo")

    def _limpiar_tree(self):
        self.tree_resultados.delete(*self.tree_resultados.get_children())

    def set_lottery(self, name):
        loterias = self.controller.get_lotteries()
        if name in loterias:
            self.combo_loteria.current(loterias.index(name))

    def set_sensitive(self, state):
        self.combo_metodo.configure(state=state)
        self.btn_predecir.configure(state=state)