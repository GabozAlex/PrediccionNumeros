# Ruta/lista de resolución (Obsidian) — UI Tk/ttk: menor → mayor impacto

> Copia a tu vault si quieres. Marcado según trabajo realizado en este repo.

## Contexto rápido
- Entradas: `ui/main.py`, `ui/app.py`
- Estilos: `ui/style.py`
- Widgets: `ui/widgets/*.py`
- Diálogos: `ui/dialogs/progress.py`

## Fase 0 — Quick wins
- [x] F0.1 Helper de fuentes/fallbacks (`FONT_UI`, `FONT_MONO`) en `style.py` y uso en widgets.
- [x] F0.2 `apply_scrolledtext_style` para `ScrolledText` (Dashboard, Scraper, Progress).
- [x] F0.3 `center_window` para Toplevels.
- [x] F0.4 `wraplength` dinámico en `lbl_ultimo` (Predicción).
- [x] F0.5 Botón “Limpiar resultados” en Dashboard (+ `Treeview` resumen en F3.1).

## Fase 1 — Consistencia ttk
- [x] F1.1 Sidebar con `ttk.Button` y estilos `Nav.*`.
- [x] F1.2 Estilos de `TNotebook.Tab` (selected/active).
- [x] F1.3 Hover/estados en `TButton`/accent/success/warning.
- [x] F1.4 Treeview: `stretch`/anclas en columnas clave (Predicción/Scraper dialogs).
- [x] F1.5 Badge con contraste legible.

## Fase 2 — Layout y UX
- [x] F2.1 Dashboard: acciones en dos filas (Análisis / Comparar).
- [x] F2.2 Dashboard: `LabelFrame` “Resultados”, resumen + log.
- [x] F2.3 Predicción: centrado/minsize/wrap/columnas; **layout de controles afinado** (grid responsive en esta iteración).
- [x] F2.4 Scraper: centrado, estilo común, mensajes iniciales en diálogo de progreso; tags de color en log/diálogo manual.
- [x] F2.5 StatusBar global con `set_status_left/right` desde app/widgets.

## Fase 3 — Pulido
- [x] F3.1 Resumen tabular (`Treeview`) en Dashboard para “Comparar todos”.
- [x] F3.2 Espaciados/títulos consistentes (Dashboard, Predicción, Scraper).
- [x] F3.3 Tooltips simples en Predicción, Dashboard y Scraper (botones clave).
- [ ] F3.4 Accesibilidad básica (orden de foco / depender menos solo de color). *(parcial: tags de color añadidos)*
- [ ] F3.5 Tema oscuro/paleta alternativa (opcional).

## Mejoras visuales adicionales (esta iteración)
- Iconos/emoji en botones clave (Dashboard, Predicción, Scraper).
- Ajuste de paleta (`bg_secondary`, hover, acentos suaves) y estilos de Treeview/Notebook.
