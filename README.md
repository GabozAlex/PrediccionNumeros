# Sistema de Predicción de Loterías (38 Animales)

Sistema multiplotería para análisis, predicción y scraping de resultados de loterías de animales. Combina métodos estadísticos y utilidades de Machine Learning (según los módulos incluidos).

## Requisitos

- Python 3.8+
- Dependencias en `requirements.txt` (pandas, numpy, openpyxl, scikit-learn, xgboost, lightgbm, requests, beautifulsoup4, lxml, tkinter vía sistema)

Instalación rápida:

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python run.py
```

Alternativa:

```bash
python -m ui.main
```

## Interfaz (resumen)

- **Predicción**: elegir lotería/método/Top y generar predicciones (incluye opciones como GxHora y métodos de frecuencia/Markov según la UI).
- **Dashboard**: tablas y comparativas por método y Top; los cálculos de aciertos usan evaluación temporal **walk-forward** (solo datos anteriores a cada paso) para reducir fuga de datos en el análisis mostrado. Puede tardar con historiales grandes (se ejecuta en segundo plano con caché en memoria).
- **Scraper**: descarga/rango y herramientas de guardado desde la interfaz.

## Notas importantes

- Los porcentajes/“aciertos” son **retrospectivos** (backtest). No garantizan resultados futuros.
- Muestras pequeñas por hora/día producen métricas inestables; revisar conteos junto a los porcentajes.
- Algunos scripts en `scripts/` y pruebas/evaluaciones antiguas pueden estar desalineados con la API actual; el flujo principal es la UI y los módulos `loteria_base.py` / `loteria_ml.py`.

## Estado del proyecto (cierre)

Proyecto entregado como herramienta de análisis/experimento local. Mejoras futuras opcionales: evaluación por ventana deslizante/holdout más explícito, caché/persistencia avanzada y optimizaciones adicionales en análisis masivos.

## Licencia / aviso

Solo fines educativos y de análisis. No garantiza ganancias. Respete términos de uso de cada fuente/lotería; el scraping automatizado puede estar restringido.
