import json
import os
from functools import lru_cache
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, dash_table, Input, Output, State, ALL, no_update

# ---------- Configuración ----------
CSV = "data/data.csv"      # pon aquí tu dataset
TARGET = "Bankrupt?"       # columna 0/1 de bancarrota
TITLE = "Predicción de bancarrota"

# ===================== CONFIGURACIÓN EDITABLE (rediseño) =====================
# 1) Jupyter Book del proyecto  ← REEMPLAZA ESTA URL por la dirección real de tu JBook.
JBOOK_URL = "https://lauraformore.github.io/BancarrotaEmpresarial_VIZ/"
JBOOK_LABEL = "Abrir Jupyter Book"

# 2) Creadoras. Para la foto, copia una imagen a la carpeta assets/ con el nombre indicado en
#    "photo" (sin extensión; vale .jpg .jpeg .png .webp). Deja "" en bio/linkedin/github si aún no los tienes:
#    los enlaces vacíos no se muestran (aparece un aviso discreto "pendiente").
AUTHORS = [
    {"name": "Laura Rivera",    "photo": "laura-rivera",    "bio": "Científica de Datos,  apasionada por transformar datos en información útil mediante análisis, visualización y Business Intelligence", "linkedin": "https://www.linkedin.com/in/laura-s-rivera-figueredo-862451315/", "github": "https://github.com/lauraformore"},
    {"name": "Natalý Cárdenas", "photo": "nataly-cardenas", "bio": "Científica de Datos, apasionada por transformar datos en soluciones estratégicas e innovadoras.", "linkedin": "https://www.linkedin.com/in/n%C3%A1taly-c%C3%A1rdenas-iz%C3%A1quita/", "github": "https://github.com/Nataly-Cardenas"},
]
BIO_PLACEHOLDER = "Espacio para tu presentación profesional: formación, intereses y rol en el proyecto."

# 3) Datos generales
DATASET_FACTS = {"empresas": 6819}                   # solo se usa para avisar si se cargaron datos de demostración
COURSE = "Visualización de Datos · Universidad del Norte"
DASH_HOME = "overview"                               # sección a la que lleva «Explorar el dashboard» (clave de NAV)
DATA_LINKS = [("UCI", "https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction"),
              ("Kaggle", "https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction"),
              ("GitHub", "https://github.com/lauraformore/BancarrotaEmpresarial_VIZ")]

# 4) Paleta de gráficas: 4 colores con significado fijo (tonos medios, legibles sobre fondo claro y oscuro).
#    Los equivalentes de la interfaz están en assets/style.css, bloque :root.
PAL = {"safe": "#2a85b5",    # azul petróleo: empresas sanas y series genéricas
       "aux": "#17a398",     # turquesa: apoyo (solo cuando hay una 2.ª serie)
       "mute": "#8792a8",    # gris neutro: elementos secundarios
       "risk": "#e5384f"}    # alerta: reservado a bancarrota / riesgo
SERIES = [PAL["safe"], PAL["aux"], PAL["mute"]]
GRID = "rgba(128,140,170,.22)"                       # rejilla neutra: funciona en claro y oscuro
FONT = "Manrope, system-ui, sans-serif"
DIVERGING = [[0, PAL["safe"]], [.5, "rgba(140,150,180,.12)"], [1, PAL["risk"]]]   # correlación: petróleo (−) · neutro · alerta (+)
HEAT = [[0, "rgba(42,133,181,0)"], [.5, PAL["safe"]], [1, PAL["aux"]]]             # densidad: transparente → petróleo → turquesa
SYMBOL = {"No bancarrota": "circle", "Bancarrota": "x"}                            # forma además de color (accesibilidad)
DASH = {"No bancarrota": "solid", "Bancarrota": "dash"}                            # trazo además de color

# 5) Textos académicos (tomados tal cual del documento del proyecto). Edítalos aquí si hace falta.
ACADEMIC = {
    "intro": ["Predecir con anticipación el riesgo de bancarrota de una empresa es un problema de alto impacto: permite a inversionistas, entidades financieras y a la propia gerencia tomar decisiones oportunas para prevenir o mitigar pérdidas, en lugar de reaccionar cuando la quiebra ya es inminente. Contar con un modelo que identifique señales tempranas de riesgo financiero, a partir de indicadores contables que las empresas ya reportan, aporta valor tanto para el análisis de crédito como para la supervisión financiera.",
              "Para este proyecto se utiliza el dataset del Taiwan Economic Journal, que reúne información financiera de 6.819 empresas que cotizaron en la Bolsa de Taiwán entre 1999 y 2009. Cada empresa está descrita por 95 ratios financieros (rentabilidad, liquidez, endeudamiento, eficiencia operativa, entre otros) y por una variable objetivo binaria que indica si la empresa terminó en bancarrota o no."],
    "marco": [("Riesgo de insolvencia / quiebra empresarial", "es la probabilidad de que una empresa no pueda cumplir con sus obligaciones financieras (pago de deudas, proveedores, nómina, etc.) y, como consecuencia, entre en un proceso legal de bancarrota. Este riesgo suele acumularse de forma progresiva y deja huellas medibles en los estados financieros de la empresa mucho antes de que la quiebra sea formal."),
              ("Ratios financieros", "son relaciones entre dos cifras del estado financiero de una empresa (por ejemplo, utilidad neta entre activos totales) que permiten comparar el desempeño de empresas de tamaños distintos en una misma escala, y que resumen aspectos como rentabilidad, liquidez, endeudamiento y eficiencia."),
              ("Modelos de clasificación", "dado que el problema consiste en distinguir entre dos categorías (empresa que quiebra vs. empresa que no quiebra) a partir de los ratios financieros, es natural abordarlo como un problema de clasificación binaria supervisada. Un modelo de este tipo aprende, a partir de datos históricos etiquetados, los patrones en los ratios que están asociados con la quiebra, para luego poder estimar el riesgo de empresas nuevas.")],
    "obj_general": "Desarrollar un dashboard con un modelo predictivo de riesgo de bancarrota empresarial, que permita explorar los datos financieros de las empresas y estimar su nivel de riesgo.",
    "obj_especificos": ["Realizar un análisis exploratorio de datos (EDA) que permita entender la calidad, distribución y relaciones entre los ratios financieros del dataset.",
                        "Tratar el desbalance de clases presente en la variable objetivo antes de entrenar los modelos.",
                        "Entrenar y comparar distintos modelos de clasificación para identificar el que mejor predice el riesgo de bancarrota.",
                        "Construir un dashboard interactivo que integre el EDA y, en etapas posteriores, el modelo predictivo."],
    "metodologia": "El proyecto sigue un flujo de trabajo secuencial: primero un análisis exploratorio de datos (EDA), que permite entender la estructura, calidad y relaciones entre las variables; luego un preprocesamiento, donde se tratan los problemas identificados en el EDA (variables redundantes, desbalance de clases, escalas distintas, entre otros); después el modelado, en el que se entrenan y comparan distintos algoritmos de clasificación; y finalmente la construcción del dashboard, que integra los resultados de las etapas anteriores en una herramienta interactiva.",
    "resumen": "Este proyecto desarrolla un análisis integral del riesgo de insolvencia empresarial a partir de indicadores financieros corporativos. En primer lugar, se realiza un análisis exploratorio de datos (EDA) para comprender la estructura del conjunto de datos, estudiar la distribución de las variables, identificar valores faltantes, detectar posibles sesgos y examinar las relaciones entre los indicadores de solvencia y la quiebra empresarial.",
    "estructura": [("1. Análisis Exploratorio (EDA)", "Evaluación de distribuciones, tratamiento de valores faltantes, detección de sesgo y análisis de correlación entre variables financieras."),
                   ("2. Modelado y Predicción", "Entrenamiento de algoritmos supervisados, optimización de hiperparámetros y evaluación de métricas orientadas a la detección de riesgo (Recall / ROC-AUC).")],
}
# ==============================================================================

# ---------- Datos ----------
def load():
    if os.path.exists(CSV):
        d = pd.read_csv(CSV)
        d.columns = d.columns.str.strip()
        return d
    # Datos de demostración si no hay CSV (para que la app corra desde ya)
    rng = np.random.default_rng(0)
    n = 1500
    y = (rng.random(n) < 0.08).astype(int)
    d = pd.DataFrame({
        "ROA": rng.normal(.05, .05, n) - .08 * y,
        "Debt ratio": rng.normal(.4, .1, n) + .15 * y,
        "Current ratio": rng.lognormal(.3, .4, n) - .3 * y,
        "Net profit margin": rng.normal(.06, .05, n) - .09 * y,
        "Asset turnover": rng.gamma(2, .4, n),
        "Equity / liability": rng.normal(.5, .15, n) - .15 * y,
    })
    d.insert(0, TARGET, y)
    return d

df = load()
df[TARGET] = df[TARGET].astype(int)
CAT = [c for c in ["Liability-Assets Flag", "Net Income Flag"] if c in df.columns]   # cualitativas (flags 0/1)
FEATS = [c for c in df.select_dtypes("number").columns if c not in CAT + [TARGET]]   # cuantitativas (ratios)
df["Estado"] = df[TARGET].map({0: "No bancarrota", 1: "Bancarrota"})
COLORS = {"No bancarrota": PAL["safe"], "Bancarrota": PAL["risk"]}
CORR = df[FEATS].corrwith(df[TARGET]).dropna()
BY_ABS = CORR.abs().sort_values(ascending=False)

# ---------- Helpers ----------
def style(fig, h=380):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=36, b=10), legend_title_text="",
                      font=dict(family=FONT, size=12), hoverlabel=dict(font=dict(family=FONT, size=12)), colorway=SERIES,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    # Rejilla y ejes neutros (translúcidos): se ven igual de bien en modo claro y oscuro.
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True)
    fig.update_polars(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor=GRID, linecolor=GRID),
                      angularaxis=dict(gridcolor=GRID, linecolor=GRID))
    return fig

def graph(fig, h=380, text=None):
    kids = [dcc.Graph(figure=style(fig, h), config={"displaylogo": False, "responsive": True})]
    if text:
        kids.append(html.P([html.B("Interpretación: "), text], className="interp"))
    return html.Div(kids, className="card fig-card")

def head(t, q):
    ttl = [x[1] for x in NAV]
    n = f"{ttl.index(t) + 1:02d}" if t in ttl else ""
    return html.Div([html.Span(f"Sección {n}" if n else "", className="eyebrow"), html.H2(t), html.P(q)], className="head")

def kpi(t, v, tone=""):
    return html.Div([html.Div(str(v), className="kv"), html.Div(t, className="kt")], className=f"card kpi {tone}".strip())

def table(d, **kw):
    return dash_table.DataTable(
        data=d.round(4).to_dict("records"),
        columns=[{"name": c, "id": c} for c in d.columns],
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "var(--head)", "color": "var(--text)", "fontWeight": "600", "border": "none"},
        style_cell={"backgroundColor": "var(--card)", "color": "var(--text)", "border": "none",
                    "borderBottom": "1px solid var(--line)", "padding": "8px", "fontSize": "13px", "textAlign": "left"},
        **kw)

def clip(v):
    lo, hi = df[v].quantile([.01, .99])
    return df[df[v].between(lo, hi)]

def picker(id_, value=None):
    return dcc.Dropdown(FEATS, value or FEATS[0], id=id_, clearable=False)

def selector(pref):
    opts = [{"label": "Cuantitativas (ratios)", "value": "num"}]
    if CAT:
        opts.append({"label": "Cualitativas (flags 0/1)", "value": "cat"})
    return html.Div([html.Div("Tipo de variable", className="ctl-label"),
                     dcc.RadioItems(opts, "num", id=f"{pref}-tipo", inline=True, className="radio"),
                     html.Div("Variable", className="ctl-label"),
                     dcc.Dropdown(FEATS, FEATS[0], id=pref, clearable=False)], className="card controls")

def note(title, text):
    return html.Div([html.H4(title), html.P(text)], className="card note")

def rank_biserial(v):
    """Tamaño de efecto (+ = valores mayores en no quebradas; - = mayores en quebradas)."""
    r = df[v].rank()
    n0, n1 = int((df[TARGET] == 0).sum()), int((df[TARGET] == 1).sum())
    u0 = r[df[TARGET] == 0].sum() - n0 * (n0 + 1) / 2
    return 2 * u0 / (n0 * n1) - 1

def out_pct(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return ((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).mean()

def interp_balance():
    b = df[TARGET].mean()
    return (f"El {b:.1%} de las empresas quebró: hay unas {(1 - b) / b:.0f} sanas por cada quebrada. Un modelo que siempre "
            f"prediga «no quiebra» acertaría {1 - b:.0%} de las veces sin detectar ninguna quiebra, por eso conviene evaluar "
            "con recall, F1 o AUC-PR y tratar el desbalance antes de modelar.")

def interp_dist(v):
    s = df[v]; sk = s.skew(); o = out_pct(s)
    forma = "aproximadamente simétrica" if abs(sk) < .5 else ("sesgada a la derecha (cola de valores altos)" if sk > 0 else "sesgada a la izquierda (cola de valores bajos)")
    fuerza = "" if abs(sk) < .5 else (" y de forma marcada" if abs(sk) > 1 else " y de forma moderada")
    extra = ", bastantes: hay que decidir cómo tratarlos antes de modelar." if o > .1 else "."
    return (f"La distribución es {forma}{fuerza} (asimetría {sk:+.2f}); media {s.mean():.4g} y mediana {s.median():.4g}. "
            f"{o:.1%} de las empresas son outliers según la regla IQR{extra} La gráfica recorta el 1 % extremo de cada lado para poder verse.")

def interp_box(v):
    a, b = df[df[TARGET] == 0][v], df[df[TARGET] == 1][v]
    m0, m1 = a.median(), b.median()
    ra, rb = a.quantile([.25, .75]).values, b.quantile([.25, .75]).values
    solapan = ra[0] <= rb[1] and rb[0] <= ra[1]
    pos = "por debajo" if m1 < m0 else "por encima"
    fin = ("se solapan: hay mucha zona compartida entre ambos grupos." if solapan
           else "no se solapan: la variable separa bien a los dos grupos.")
    return (f"La caja de las quebradas está {pos}: mediana {m1:.4g} frente a {m0:.4g} de las no quebradas. "
            f"Sus rangos intercuartílicos ({rb[0]:.4g}–{rb[1]:.4g} y {ra[0]:.4g}–{ra[1]:.4g}) {fin}")

def interp_hist(v):
    r = rank_biserial(v); a = abs(r)
    mag = "despreciable" if a < .1 else "pequeño" if a < .3 else "moderado" if a < .5 else "grande"
    cierre = (" Por sí sola, esta variable casi no separa a los dos grupos." if a < .1 else
              " Hay diferencia, pero con mucho traslape entre ambos grupos." if a < .3 else
              " Los dos grupos se distinguen de forma notable.")
    return (f"Las quebradas se concentran en valores {'menores' if r > 0 else 'mayores'}. El tamaño de efecto "
            f"(r biserial = {r:+.2f}) es {mag}.{cierre} Es una asociación descriptiva, no prueba causalidad.")

def interp_heat(c, n):
    t = c[TARGET].drop(TARGET).abs().sort_values(ascending=False)
    top = ", ".join(f"{k} ({c.loc[k, TARGET]:+.2f})" for k in t.index[:3])
    f = c.drop(index=TARGET, columns=TARGET)
    k = int(((f.abs() >= .9).sum().sum() - len(f)) / 2)
    fuerza = ("ninguna supera 0,3 en valor absoluto: ninguna variable sola explica la quiebra con fuerza"
              if t.iloc[0] < .3 else f"la mayor llega a {t.iloc[0]:.2f}")
    mc = (f"Hay {k} pares de variables con |r| ≥ 0,9: son versiones casi idénticas del mismo ratio (multicolinealidad), a cuidar en modelos lineales."
          if k else "No hay pares de variables con |r| ≥ 0,9, así que no se ve multicolinealidad fuerte.")
    return f"Muestra las {n} variables más asociadas a la quiebra (Pearson). Con Bankrupt? destacan {top}; {fuerza}. {mc}"

def interp_scatter(x, y):
    if x == y:
        return "Elegiste la misma variable en ambos ejes; cambia una para ver la relación."
    r = df[x].corr(df[y]); a = abs(r)
    fuerza = "muy fuerte" if a >= .8 else "fuerte" if a >= .6 else "moderada" if a >= .3 else "débil"
    m = df.groupby(TARGET)[[x, y]].median()
    dx = "menores" if m.loc[1, x] < m.loc[0, x] else "mayores"
    dy = "menores" if m.loc[1, y] < m.loc[0, y] else "mayores"
    return (f"Relación {'positiva' if r > 0 else 'negativa'} {fuerza} entre ambas variables (r = {r:+.2f}). Las quebradas (rojo) tienen "
            f"medianas {dx} en «{x}» y {dy} en «{y}». Si rojo y azul se mezclan, ninguna de las dos variables separa los grupos por sí sola.")

def interp_top():
    top = CORR.reindex(BY_ABS.index[:10]); v = BY_ABS.index[0]; c = CORR[v]; pos = int((top > 0).sum())
    sentido = "a mayor valor, más probabilidad de quiebra" if c > 0 else "a menor valor, más probabilidad de quiebra"
    cierre = ("Las correlaciones son moderadas o débiles: ninguna variable sola basta para predecir, por eso hace falta un modelo multivariado."
              if BY_ABS.iloc[0] < .4 else "Hay al menos una asociación fuerte, pero conviene confirmarla con el modelo.")
    return (f"«{v}» es la variable más asociada a la quiebra (r = {c:+.2f}): {sentido}. De las {len(top)} variables del gráfico, "
            f"{pos} suben con la quiebra y el resto baja. {cierre}")

def interp_cat(v, g):
    if len(g) < 2:
        return f"«{v}» toma un único valor en todas las empresas, así que no distingue entre quebradas y no quebradas y no aporta información."
    hi, lo = g.loc[g["tasa"].idxmax()], g.loc[g["tasa"].idxmin()]
    t = f"Las empresas con {v} = {hi[v]} quiebran en {hi['tasa']:.2%} de los casos, frente a {lo['tasa']:.2%} con {v} = {lo[v]}"
    t += f" (unas {hi['tasa'] / lo['tasa']:.1f} veces más)." if lo["tasa"] > 0 else "."
    if min(hi["n"], lo["n"]) < 30:
        t += " Ojo: uno de los grupos tiene menos de 30 empresas, así que la diferencia puede ser inestable."
    return t + " Es una asociación descriptiva, no prueba causalidad."

# ---------- Gráficas adicionales (cada una con su interpretación) ----------
@lru_cache(None)
def effects():   # r biserial de todas las variables cuantitativas
    return pd.Series({v: rank_biserial(v) for v in FEATS}).dropna()

@lru_cache(None)
def feat_stats():
    return pd.DataFrame({"outliers": {v: out_pct(df[v]) for v in FEATS}, "asimetria": {v: df[v].skew() for v in FEATS}})

def hbar(d, x, y, **kw):
    d = d.copy(); d[y] = d[y].str[:45]
    return px.bar(d, x=x, y=y, orientation="h", **kw)

def ks_stat(v):
    a, b = np.sort(df[df[TARGET] == 0][v].values), np.sort(df[df[TARGET] == 1][v].values)
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, side="right") / len(a) - np.searchsorted(b, x, side="right") / len(b))))

def overview_corr():
    a = CORR.abs()
    fig = px.histogram(CORR.rename("r").reset_index(), x="r", nbins=30, color_discrete_sequence=[PAL["safe"]])
    fig.update_xaxes(title="Correlación con la quiebra (r)")
    cierre = "ninguna variable sola explica la quiebra con fuerza." if a.max() < .3 else "hay variables con una asociación fuerte."
    return graph(fig, 320, f"{int((a < .1).sum())} de las {len(a)} variables tienen |r| < 0,1 con la quiebra y {int((a >= .2).sum())} llegan a 0,2 o más: {cierre}")

def panorama_uni():
    st = feat_stats()
    o = st["outliers"].sort_values().tail(15).rename("Outliers").rename_axis("Variable").reset_index()
    sk = st["asimetria"].reindex(st["asimetria"].abs().sort_values().tail(15).index).rename("Asimetría").rename_axis("Variable").reset_index()
    f1 = hbar(o, "Outliers", "Variable", color_discrete_sequence=[PAL["safe"]]); f1.update_xaxes(tickformat=".0%")
    f2 = hbar(sk, "Asimetría", "Variable", color_discrete_sequence=[PAL["safe"]])
    vo, vs = st["outliers"].idxmax(), st["asimetria"].abs().idxmax()
    t1 = f"«{vo}» tiene {st['outliers'].max():.1%} de outliers (IQR); en {int((st['outliers'] > .1).sum())} de {len(st)} variables más del 10 % de las empresas es outlier."
    t2 = f"«{vs}» es la más asimétrica ({st['asimetria'][vs]:+.1f}); {int((st['asimetria'].abs() > 1).sum())} variables tienen asimetría marcada (|asimetría| > 1): candidatas a transformación o winsorizing."
    return html.Div([html.H4("Panorama de todas las variables cuantitativas"),
                     html.Div([graph(f1, 460, t1), graph(f2, 460, t2)], className="grid2")])

def panorama_bi():
    e = effects()
    t = e.reindex(e.abs().sort_values().tail(15).index).rename("r").rename_axis("Variable").reset_index()
    t["Dirección"] = np.where(t["r"] > 0, "Mayor en no quebradas", "Mayor en quebradas")
    fig = hbar(t, "r", "Variable", color="Dirección",
               color_discrete_map={"Mayor en no quebradas": COLORS["No bancarrota"], "Mayor en quebradas": COLORS["Bancarrota"]})
    top = e.abs().idxmax()
    return html.Div([html.H4("Panorama: qué variables separan mejor a los grupos"),
                     graph(fig, 460, f"«{top}» es la que más separa a los grupos (r biserial = {e[top]:+.2f}); {int((e.abs() >= .3).sum())} de {len(e)} "
                                     "variables tienen efecto moderado o mayor (|r| ≥ 0,3). Selecciónala arriba para ver su detalle.")])

def radar():
    cols = list(BY_ABS.index[:8])
    z = (df[cols] - df[cols].mean()) / df[cols].std()
    zg = z.groupby(df["Estado"]).mean().T
    g = zg.rename_axis("Variable").reset_index().melt(id_vars="Variable", var_name="Estado", value_name="z")
    g["Variable"] = g["Variable"].str[:28]
    fig = px.line_polar(g, r="z", theta="Variable", color="Estado", line_close=True, color_discrete_map=COLORS, line_dash="Estado", line_dash_map=DASH)
    gap = (zg["Bancarrota"] - zg["No bancarrota"]).abs().idxmax()
    return html.Div([html.H4("Perfil de las empresas quebradas vs. no quebradas"),
                     graph(fig, 460, f"Cada eje es una de las 8 variables más asociadas a la quiebra, estandarizada (0 = promedio general). La mayor diferencia "
                                     f"está en «{gap}» ({zg.loc[gap, 'Bancarrota']:+.2f} vs. {zg.loc[gap, 'No bancarrota']:+.2f} desviaciones). "
                                     "Cuanto más separadas estén las dos líneas, más distinto es el perfil financiero de las quebradas.")])

def density(x, y):
    d = df[df[x].between(*df[x].quantile([.01, .99])) & df[y].between(*df[y].quantile([.01, .99]))]
    fig = px.density_heatmap(d, x=x, y=y, nbinsx=40, nbinsy=40, color_continuous_scale=HEAT)
    H, xe, ye = np.histogram2d(d[x], d[y], bins=40)
    i, j = np.unravel_index(H.argmax(), H.shape)
    return graph(fig, 460, f"La mayor concentración de empresas está cerca de {x} ≈ {(xe[i] + xe[i + 1]) / 2:.3g} y {y} ≈ {(ye[j] + ye[j + 1]) / 2:.3g} "
                           f"({H.max() / H.sum():.1%} de las empresas en esa celda). Se recortó el 1 % extremo de cada variable.")

def quartile_chart():
    cols, rows = list(BY_ABS.index[:3]), []
    for v in cols:
        q = pd.qcut(df[v].rank(method="first"), 4, labels=["Q1 (más bajo)", "Q2", "Q3", "Q4 (más alto)"])
        rows += [(v[:30], k, x) for k, x in df.groupby(q, observed=True)[TARGET].mean().items()]
    d = pd.DataFrame(rows, columns=["Variable", "Cuartil", "Tasa"])
    fig = px.bar(d, x="Cuartil", y="Tasa", color="Variable", barmode="group", color_discrete_sequence=SERIES, pattern_shape="Variable", pattern_shape_sequence=["", "/", "x"])
    fig.update_yaxes(tickformat=".0%", title="Tasa de bancarrota")
    r0 = d[d["Variable"] == cols[0][:30]]["Tasa"].values
    return graph(fig, 420, f"En «{cols[0]}» la tasa de quiebra va de {r0[0]:.1%} (cuartil más bajo) a {r0[-1]:.1%} (más alto). Si la tasa sube o baja "
                           "de forma escalonada entre cuartiles, la relación es monótona y la variable sirve para ordenar empresas por riesgo.")

def effect_vs_outliers():
    e, st = effects(), feat_stats()
    d = pd.DataFrame({"Variable": e.index, "Efecto": e.abs().values, "Outliers": st["outliers"].reindex(e.index).values})
    fig = px.scatter(d, x="Outliers", y="Efecto", hover_name="Variable", color_discrete_sequence=[PAL["safe"]])
    fig.update_xaxes(tickformat=".0%"); fig.update_yaxes(title="|r biserial|")
    n = int(((d["Efecto"] >= .3) & (d["Outliers"] > .1)).sum())
    t = (f"{n} variables combinan efecto moderado (≥ 0,3) con más de 10 % de outliers: son de las más útiles, pero piden cuidado al transformarlas."
         if n else "Ninguna variable combina efecto moderado (≥ 0,3) con más de 10 % de outliers.")
    return graph(fig, 420, "Cada punto es una variable: arriba separa mejor a los grupos y a la derecha tiene más outliers. " + t)

@lru_cache(None)
def top_pairs():
    c = df[FEATS].corr().abs(); i, j = np.triu_indices_from(c, k=1)
    p = pd.DataFrame({"a": c.index[i], "b": c.columns[j], "r": c.values[i, j]}).dropna().sort_values("r", ascending=False).head(10)
    p["Par"] = p["a"].str.slice(0, 24) + " ↔ " + p["b"].str.slice(0, 24)
    return p[::-1]

def pairs_graph():
    p = top_pairs()
    fig = px.bar(p, x="r", y="Par", orientation="h", color_discrete_sequence=[PAL["safe"]])
    fig.update_xaxes(title="|r| entre pares de variables (top 10)"); fig.update_yaxes(title="")
    return graph(fig, 420, f"Los pares más correlacionados llegan a |r| = {p['r'].max():.2f}: miden casi lo mismo (multicolinealidad). "
                           "Para un modelo lineal conviene dejar una sola variable por familia.")

@lru_cache(None)
def pca():
    X = df[FEATS].apply(lambda s: s.clip(*s.quantile([.01, .99])))
    Z = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    pcs = pd.DataFrame(U[:, :2] * S[:2], columns=["PC1", "PC2"]); pcs["Estado"] = df["Estado"].values
    return pcs, S ** 2 / np.sum(S ** 2)

def pca_graph():
    pcs, var = pca()
    m = pcs.groupby("Estado")["PC1"].median(); iqr = pcs["PC1"].quantile(.75) - pcs["PC1"].quantile(.25)
    sep = abs(m.get("Bancarrota", 0) - m.get("No bancarrota", 0)) / iqr
    t = (f"PC1 y PC2 resumen {var[:2].sum():.0%} de la varianza de las {len(FEATS)} variables. " +
         ("Las quebradas quedan mezcladas con las sanas: las clases no se separan bien en 2D, lo que sugiere probar modelos que capten relaciones complejas (por ejemplo, de árboles)."
          if sep < .3 else "Las quebradas se desplazan respecto a las sanas, pero con traslape: hay señal, no una separación limpia."))
    fig = px.scatter(pcs, x="PC1", y="PC2", color="Estado", color_discrete_map=COLORS, opacity=.5, symbol="Estado", symbol_map=SYMBOL)
    return graph(fig, 420, t)

def matrix_graph():
    cols = list(BY_ABS.index[:4])
    d = df.sample(min(len(df), 1500), random_state=0)
    fig = px.scatter_matrix(d, dimensions=cols, color="Estado", color_discrete_map=COLORS, opacity=.5, symbol="Estado", symbol_map=SYMBOL,
                            labels={c: c[:16] for c in cols})
    fig.update_traces(diagonal_visible=False, marker_size=3)
    c = df[cols].corr().abs().values[np.triu_indices(4, k=1)]
    return html.Div([html.H4("Las 4 variables más asociadas a la quiebra, cruzadas de a dos"),
                     graph(fig, 620, f"Entre estas variables la correlación media es |r| = {c.mean():.2f}. Si los puntos rojos aparecen en zonas "
                                     "distintas (colas o esquinas) en varios paneles, esas variables aportan señal conjunta; si se mezclan "
                                     "con los azules, ninguna combinación de a dos separa bien a los grupos.")])

# ---------- Secciones ----------
def overview():
    counts = df["Estado"].value_counts().rename_axis("Estado").reset_index(name="n")
    fig = px.pie(counts, names="Estado", values="n", hole=.55, color="Estado", color_discrete_map=COLORS)
    links = DATA_LINKS
    return html.Div([
        head("Overview", "¿Qué empresas estoy viendo?"),
        html.Div([
            html.H4("Sobre el proyecto"),
            html.P("Predecir con anticipación el riesgo de bancarrota permite a inversionistas, entidades financieras y gerencia "
                   "actuar antes de que la quiebra sea inminente. Este proyecto usa datos del Taiwan Economic Journal: 6.819 empresas "
                   "que cotizaron en la Bolsa de Taiwán entre 1999 y 2009, cada una descrita por 95 ratios financieros "
                   "(rentabilidad, liquidez, endeudamiento, eficiencia) y una variable binaria que indica si terminó en bancarrota."),
            html.P("Flujo de trabajo: EDA → preprocesamiento → modelos de clasificación binaria → dashboard. "
                   "Este tablero integra el EDA y, más adelante, el modelo predictivo."),
            html.P([html.B("Laura Rivera · Natalý Cárdenas"), " · Visualización de Datos, Universidad del Norte · Datos y código: "] +
                   [x for n, u in links for x in (html.A(n, href=u, target="_blank"), "  ")]),
        ], className="card note"),
        html.Div([kpi("Empresas", es(len(df))), kpi("Variables cuantitativas", len(FEATS)),
                  kpi("Variables cualitativas", len(CAT)),
                  kpi("Tasa de bancarrota", f"{df[TARGET].mean():.1%}", "tone-risk"),
                  kpi("Valores nulos", es(int(df[FEATS + CAT].isna().sum().sum())))], className="grid5"),
        dots_card(),
        html.Div([graph(fig, 340, interp_balance()),
                  html.Div([html.H4("Muestra de datos"), table(df[[TARGET] + FEATS[:6]].head(8))], className="card")],
                 className="grid2"),
        overview_corr(),
    ])

def uni():
    return html.Div([head("Univariado", "¿Cómo se distribuye esta variable?"),
                     selector("uv"), html.Div(id="uv-out"), panorama_uni()])

def bi():
    return html.Div([head("Bivariado", "¿Qué cambia entre bancarrota y no bancarrota?"),
                     selector("bv"), html.Div(id="bv-out"), panorama_bi()])

def multi():
    return html.Div([
        head("Multivariado", "¿Cómo se relacionan las variables?"),
        html.Div([html.Label("Variables en la matriz (las más asociadas a bancarrota)"),
                  dcc.Slider(3, min(25, len(FEATS)), 1, value=min(10, len(FEATS)), id="mv-n",
                             marks=None, tooltip={"placement": "bottom"})], className="card"),
        html.Div(id="mv-heat"),
        html.Div([html.Div([html.Label("Eje X"), picker("mv-x")]),
                  html.Div([html.Label("Eje Y"), picker("mv-y", FEATS[min(1, len(FEATS) - 1)])])],
                 className="grid2 card"),
        html.Div(id="mv-sc"),
        radar(),
        html.Div([pairs_graph(), pca_graph()], className="grid2"),
        matrix_graph(),
    ])

def insights():
    top = CORR.reindex(BY_ABS.index[:10]).sort_values().reset_index()
    top.columns = ["Variable", "Correlación"]
    top["Signo"] = np.where(top["Correlación"] > 0, "Sube con bancarrota", "Baja con bancarrota")
    fig = px.bar(top, x="Correlación", y="Variable", orientation="h", color="Signo",
                 color_discrete_map={"Sube con bancarrota": PAL["risk"], "Baja con bancarrota": PAL["safe"]})
    b = df[TARGET].mean()
    v = BY_ABS.index[0]
    return html.Div([
        head("Insights", "¿Qué descubrimos?"),
        findings(),
        html.Div([
            kpi("Variable más asociada", v), kpi("Correlación con bancarrota", f"{CORR[v]:+.2f}"),
            kpi("Desbalance", f"1 de cada {round(1 / b) if b else '—'} quebró", "tone-risk"),
        ], className="grid3"),
        graph(fig, 420, interp_top()),
        html.Div([quartile_chart(), effect_vs_outliers()], className="grid2"),
        conclusions(),
    ])

def explorer():
    cols = [TARGET] + FEATS + CAT
    return html.Div([
        head("Data Explorer", "¿Quiero investigar por mi cuenta?"),
        html.Div([dcc.Dropdown(cols, cols[:8], id="ex-cols", multi=True),
                  html.Button([icon("download"), "Descargar CSV"], id="ex-btn", className="btn"), dcc.Download(id="ex-dl")],
                 className="card bar"),
        html.Div(dash_table.DataTable(
            id="ex-tbl", page_size=15, sort_action="native", filter_action="native",
            style_table={"overflowX": "auto"},
            style_header={"backgroundColor": "var(--head)", "color": "var(--text)", "fontWeight": "600", "border": "none"},
            style_cell={"backgroundColor": "var(--card)", "color": "var(--text)", "border": "none",
                        "borderBottom": "1px solid var(--line)", "padding": "8px", "fontSize": "13px"},
            style_filter={"backgroundColor": "var(--card)", "color": "var(--text)"}), className="card"),
    ])

# ---------- Rediseño: componentes nuevos (portada, hallazgos, metodología, creadoras) ----------
def es(x):   # 6819 -> "6.819"
    return f"{x:,}".replace(",", ".")

def icon(name):
    return html.I(className=f"ic ic-{name}", **{"aria-hidden": "true"})

def jbook_link(cls="btn btn-ghost"):
    pending = "REEMPLAZAR" in JBOOK_URL
    kids = [icon("book"), html.Span(JBOOK_LABEL), icon("external")]
    if pending:
        kids.append(html.Span("URL pendiente", className="chip"))
    return html.A(kids, href=JBOOK_URL, target="_blank", rel="noopener noreferrer", className=cls + (" is-pending" if pending else ""),
                  title="URL del Jupyter Book pendiente: edita JBOOK_URL en app.py" if pending else "Se abre en una pestaña nueva")

@lru_cache(None)
def n_collinear():   # pares de ratios con |r| >= 0,9
    c = df[FEATS].corr().abs().values
    return int(np.triu(c >= .9, k=1).sum())

def waffle():   # un punto = una empresa (datos reales, posiciones barajadas con semilla fija)
    n = len(df); cols = int(np.ceil(np.sqrt(n * 2.4))); rows = int(np.ceil(n / cols))
    y = df[TARGET].values.copy(); np.random.default_rng(7).shuffle(y)
    idx = np.arange(n); xs, ys = idx % cols, rows - 1 - idx // cols
    ok, bad = y == 0, y == 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs[ok], y=ys[ok], mode="markers", hoverinfo="skip", name="No bancarrota",
                             marker=dict(size=4, color=PAL["safe"], opacity=.4)))
    fig.add_trace(go.Scatter(x=xs[bad], y=ys[bad], mode="markers", hoverinfo="skip", name="Bancarrota",
                             marker=dict(size=7, color=PAL["risk"], line=dict(width=2, color="rgba(255,77,109,.3)"))))
    fig.update_xaxes(visible=False, range=[-1, cols]); fig.update_yaxes(visible=False, range=[-1, rows])
    fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=0, b=0), dragmode=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return dcc.Graph(figure=fig, config={"staticPlot": True, "displayModeBar": False}, className="waffle")


def dots_card():   # un punto = una empresa (antes en la portada; ahora acompaña al Overview)
    n, nb = len(df), int(df[TARGET].sum())
    demo = " (datos de demostración: no se encontró el CSV del proyecto)" if n != DATASET_FACTS["empresas"] else ""
    return html.Div([
        html.Div([html.H4("Cada punto es una empresa"),
                  html.Div([html.Span([html.I(className="dot dot-safe"), "No bancarrota"]),
                            html.Span([html.I(className="dot dot-risk"), "Bancarrota"])], className="mini-legend")], className="strip-head"),
        waffle(),
        html.P(f"{es(n)} empresas en el conjunto cargado; {es(nb)} ({nb / n:.1%}) terminaron en bancarrota{demo}. "
               "Las quebradas son pocas y quedan dispersas entre las sanas: detectarlas es buscar agujas en un pajar.", className="strip-note")],
        className="card strip")

def findings():   # tarjetas calculadas a partir de los datos (ninguna cifra escrita a mano)
    b = df[TARGET].mean(); nb = int(df[TARGET].sum()); st = feat_stats()
    weak = int((BY_ABS < .1).sum()); many = int((st["outliers"] > .1).sum()); k = n_collinear()
    const = [c for c in CAT if df[c].nunique() < 2]
    cards = [("risk", "Desbalance de clases", f"1 de cada {round(1 / b) if b else '—'}",
              f"{es(nb)} empresas quebradas de {es(len(df))} ({b:.1%}). Conviene evaluar con recall, F1 o AUC-PR."),
             ("safe", "Señal individual más fuerte", f"|r| = {BY_ABS.iloc[0]:.2f}",
              f"«{BY_ABS.index[0]}» es la variable más asociada a la quiebra; {weak} de {len(BY_ABS)} variables tienen |r| < 0,1."),
             ("mute", "Multicolinealidad", f"{k} pares", "de variables con |r| ≥ 0,9: miden casi lo mismo y conviene no duplicarlas en modelos lineales."),
             ("mute", "Outliers", f"{many} variables", "con más del 10 % de empresas fuera de la regla IQR: hay que decidir cómo tratarlas.")]
    if const:
        cards.append(("mute", "Variable constante", f"{len(const)} flag", f"«{', '.join(const)}» toma un único valor: no distingue entre empresas."))
    return html.Div([html.H4("Hallazgos destacados"),
                     html.Div([html.Div([html.Span(t, className="ft-label"), html.Div(v, className="ft-value"), html.P(d)],
                                        className=f"finding f-{tone}") for tone, t, v, d in cards], className="findings")],
                    className="findings-wrap")

def conclusions():   # cierre editorial: solo lo que sustenta el propio análisis
    st = feat_stats(); a = BY_ABS.iloc[0]; many = int((st["outliers"] > .1).sum()); sk = int((st["asimetria"].abs() > 1).sum())
    pts = [interp_balance(),
           (f"Ninguna variable por sí sola explica la quiebra con fuerza (la mayor asociación llega a |r| = {a:.2f}); hace falta un modelo multivariado."
            if a < .3 else f"La mayor asociación individual llega a |r| = {a:.2f}; conviene confirmarla con el modelo."),
           f"Hay {n_collinear()} pares de ratios con |r| ≥ 0,9 (multicolinealidad), a cuidar en modelos lineales.",
           f"{many} variables tienen más del 10 % de outliers y {sk} una asimetría marcada: antes de modelar hay que decidir si transformarlas o winsorizarlas.",
           "Lo que sigue en el flujo de trabajo: preprocesamiento y modelos de clasificación binaria, para integrar más adelante el modelo predictivo en este tablero."]
    return html.Div([html.Span("Cierre", className="eyebrow"), html.H3("Conclusiones del análisis exploratorio"),
                     html.Ol([html.Li(p) for p in pts]),
                     html.P("Todo lo anterior son asociaciones descriptivas calculadas sobre los datos cargados; no prueban causalidad.", className="fine")],
                    className="card closing")

# ---------- Portada (vista independiente, sin barra lateral) ----------
def cover():
    art = lambda th: html.Img(src=app.get_asset_url(f"cover-art-{th}.svg"), className=f"art art-{th}", alt="", **{"aria-hidden": "true"})
    return html.Section([
        art("dark"), art("light"), html.Div(className="landing-shade"),
        html.Header([html.Span(className="logo", **{"aria-hidden": "true"}), html.Span(TITLE)], className="landing-top"),
        html.Div([
            html.Span("Riesgo de bancarrota empresarial", className="eyebrow"),
            html.H1(["Ver la quiebra ", html.Em("antes"), " de que ocurra"]),
            html.P("Un análisis exploratorio de los indicadores financieros que anticipan el riesgo de bancarrota de una empresa.", className="lead"),
            dcc.Link(["Explorar el dashboard", icon("arrow-right")], href=f"/dashboard/{DASH_HOME}", className="btn btn-lg"),
        ], className="landing-copy"),
        html.Footer([html.Span([html.B("Laura Rivera · Natalý Cárdenas"), html.Span(" — " + COURSE)], className="byline")], className="landing-foot"),
    ], className="landing")

# ---------- Secciones académicas (texto de ACADEMIC, sin alterar) ----------
def marco():
    return html.Div([
        head("Marco teórico", "¿Qué conceptos sustentan el proyecto?"),
        html.Div([html.H4("Introducción")] + [html.P(p) for p in ACADEMIC["intro"]], className="card prose"),
        html.H3("Marco Teórico", className="sub"),
        html.Div([html.Article([html.Span(f"{i:02d}", className="tn"), html.P([html.B(t + ":"), " " + d])], className="card concept")
                  for i, (t, d) in enumerate(ACADEMIC["marco"], 1)], className="concepts"),
    ])

def objetivos():
    return html.Div([
        head("Objetivos", "¿Qué buscamos lograr?"),
        html.Div([html.H4("Objetivo general"), html.P(ACADEMIC["obj_general"], className="big")], className="card goal"),
        html.H3("Objetivos específicos", className="sub"),
        html.Ol([html.Li(t) for t in ACADEMIC["obj_especificos"]], className="spec"),
    ])

def method():
    steps = [("Análisis exploratorio (EDA)", "Integrado en este tablero", "now"), ("Preprocesamiento", "", ""),
             ("Modelado", "Más adelante: modelo predictivo", "next"), ("Dashboard", "", "")]
    defs = [("Tasa de bancarrota", "Promedio de la variable objetivo (0 = no quebró, 1 = quebró)."),
            ("Correlación con la quiebra (r)", "Correlación de Pearson entre cada ratio y la variable objetivo."),
            ("r biserial por rangos (tamaño de efecto)", "2·U₀/(n₀·n₁) − 1, calculado con los rangos de la variable (equivalente a Mann–Whitney). "
             "Positivo: valores mayores en las no quebradas; negativo: mayores en las quebradas. Se lee como despreciable (< 0,1), pequeño (< 0,3), moderado (< 0,5) o grande."),
            ("KS", "Distancia máxima entre las curvas acumuladas (ECDF) de quebradas y no quebradas: 0 = idénticas, 1 = separación total."),
            ("Outliers (regla IQR)", "Valores por debajo de Q1 − 1,5·IQR o por encima de Q3 + 1,5·IQR."),
            ("Asimetría", "Asimetría muestral; |asimetría| > 1 se considera marcada."),
            ("Multicolinealidad", "Pares de variables con |r| ≥ 0,9."),
            ("Perfil (radar)", "Las 8 variables más asociadas a la quiebra, estandarizadas con la media y desviación de todas las empresas; se grafica el promedio de cada grupo."),
            ("PCA", "Variables recortadas al percentil 1–99 %, estandarizadas y descompuestas por SVD; se muestran los dos primeros componentes."),
            ("Cuartiles", "Tasa de bancarrota en cada cuartil de las 3 variables más asociadas a la quiebra.")]
    notes = ["Las gráficas univariadas y bivariadas recortan el 1 % extremo de cada lado para poder verse; los estadísticos se calculan con todos los datos.",
             "Los diagramas de dispersión usan una muestra aleatoria de hasta 2.000 empresas y la matriz de dispersión de hasta 1.500 (semilla fija).",
             "Las variables cualitativas son los flags 0/1 del conjunto de datos; las cuantitativas son los ratios financieros."]
    return html.Div([
        head("Metodología", "¿Cómo se llevó a cabo el proyecto?"),
        html.Div([html.H4("Metodología"), html.P(ACADEMIC["metodologia"], className="prose-p"),
                  html.Ol([html.Li([html.B(t), html.Small(sub)], className=f"step {c}") for t, sub, c in steps], className="flow")], className="card"),
        html.Div([html.H4("Resumen del Proyecto"), html.P(ACADEMIC["resumen"], className="prose-p")], className="card"),
        html.H3("Estructura del Análisis", className="sub"),
        html.Div([html.Article([html.H4(t), html.P(d)], className="card") for t, d in ACADEMIC["estructura"]], className="grid2"),
        html.H3("Fuentes y lectura de las gráficas", className="sub"),
        html.Div([
            html.Div([html.H4("Fuente de datos"),
                      html.P("Taiwan Economic Journal: empresas que cotizaron en la Bolsa de Taiwán entre 1999 y 2009, descritas por ratios "
                             "financieros (rentabilidad, liquidez, endeudamiento, eficiencia) y una variable binaria de bancarrota."),
                      html.P([x for nm, u in DATA_LINKS for x in (html.A(nm, href=u, target="_blank", rel="noopener noreferrer"), "  ")])], className="card"),
            html.Div([html.H4("Cómo leer los colores"),
                      html.Ul([html.Li([html.I(className="dot dot-safe"), "Azul petróleo: empresas que no quebraron y series genéricas."]),
                               html.Li([html.I(className="dot dot-risk"), "Rojo: empresas que quebraron; es el único color de alerta."]),
                               html.Li([html.I(className="dot dot-mute"), "Turquesa y gris: apoyo y elementos secundarios."])], className="plain"),
                      html.P("En dispersión, radar y curvas acumuladas, las quebradas además usan otra forma (×) o un trazo discontinuo, para no depender solo del color. "
                             "Las interpretaciones bajo cada gráfica se generan con los datos cargados y describen asociaciones, no causas.")], className="card"),
        ], className="grid2"),
        html.Div([html.H4("Métricas y cálculos del EDA"), html.Dl([x for t, d in defs for x in (html.Dt(t), html.Dd(d))], className="defs")], className="card"),
        html.Div([html.H4("Decisiones de presentación"), html.Ul([html.Li(n) for n in notes], className="plain")], className="card"),
    ])

def not_found(key):
    return html.Div([head("Sección no encontrada", "La dirección no corresponde a ninguna sección del dashboard."),
                     html.Div([html.P(f"No existe «{key}». Usa el menú lateral o vuelve al inicio del dashboard."),
                               dcc.Link("Ir al dashboard", href=f"/dashboard/{DASH_HOME}", className="btn")], className="card note")])

def photo_url(stem):
    for ext in ("jpg", "jpeg", "png", "webp"):
        if os.path.exists(os.path.join(app.config.assets_folder, f"{stem}.{ext}")):
            return app.get_asset_url(f"{stem}.{ext}")
    return None

def author_card(a):
    url = photo_url(a["photo"]); ini = "".join(w[0] for w in a["name"].split()[:2]).upper()
    avatar = (html.Img(src=url, alt=f"Fotografía de {a['name']}") if url else
              html.Div([html.Span(ini, className="ini"), html.Small(f"Añade assets/{a['photo']}.jpg")], className="ph"))
    links = []
    for key, label in (("linkedin", "LinkedIn"), ("github", "GitHub")):
        if a.get(key):
            links.append(html.A([icon(key), label, icon("external")], href=a[key], target="_blank", rel="noopener noreferrer", className="social-link"))
        else:
            links.append(html.Span([icon(key), label, html.Span("pendiente", className="chip")], className="social-link is-pending"))
    return html.Article([html.Div(avatar, className="avatar"), html.H3(a["name"]), html.Span("Autora del proyecto", className="role"),
                         html.P(a["bio"] or BIO_PLACEHOLDER, className="bio" + ("" if a["bio"] else " is-placeholder")),
                         html.Div(links, className="social")], className="card author")

def authors():
    return html.Div([head("Creadoras", "¿Quiénes hicieron este proyecto?"),
                     html.Div([author_card(a) for a in AUTHORS], className="grid2 authors"),
                     html.Div([html.H4("Proyecto académico"), html.P(COURSE + "."),
                               html.Div([jbook_link("btn")], className="cta-row")], className="card note")])


def pager(p):
    keys = [x[0] for x in NAV]; i = keys.index(p)
    prev = dcc.Link([icon("arrow-left"), f"Anterior: {NAV[i - 1][1]}"], href=f"/dashboard/{keys[i - 1]}", className="btn btn-ghost") if i > 0 else html.Span()
    nxt = dcc.Link([f"Siguiente: {NAV[i + 1][1]}", icon("arrow-right")], href=f"/dashboard/{keys[i + 1]}", className="btn") if i < len(keys) - 1 else html.Span()
    return html.Nav([prev, nxt], className="pager", **{"aria-label": "Navegación entre secciones"})

# (clave, título, pregunta guía, función, icono, grupo del menú). El orden de NAV es el orden del menú y del «Anterior / Siguiente».
NAV = [("marco", "Marco teórico", "¿Qué conceptos sustentan el proyecto?", marco, "book", "Contexto del proyecto"),
       ("objetivos", "Objetivos", "¿Qué buscamos lograr?", objetivos, "target", "Contexto del proyecto"),
       ("method", "Metodología", "¿Cómo se llevó a cabo el proyecto?", method, "method", "Contexto del proyecto"),
       ("overview", "Overview", "¿Qué empresas estoy viendo?", overview, "overview", "Análisis exploratorio"),
       ("uni", "Univariado", "¿Cómo se distribuye esta variable?", uni, "uni", "Análisis exploratorio"),
       ("bi", "Bivariado", "¿Qué cambia entre bancarrota y no bancarrota?", bi, "bi", "Análisis exploratorio"),
       ("multi", "Multivariado", "¿Cómo se relacionan las variables?", multi, "multi", "Análisis exploratorio"),
       ("insights", "Insights", "¿Qué descubrimos?", insights, "insights", "Análisis exploratorio"),
       ("explorer", "Data Explorer", "¿Quiero investigar por mi cuenta?", explorer, "explorer", "Análisis exploratorio"),
       ("authors", "Creadoras", "¿Quiénes hicieron este proyecto?", authors, "authors", "Proyecto")]
PAGES = {k: f for k, _, _, f, _, _ in NAV}
TITLES = {k: t for k, t, *_ in NAV}
assert DASH_HOME in PAGES, "DASH_HOME debe ser una clave de NAV"

# ---------- Rutas ----------
#   /                 → portada (sin barra lateral)
#   /dashboard        → DASH_HOME      /dashboard/<clave> → sección (enlace directo, recarga y botón Atrás funcionan)
def parse_route(path):
    p = (path or "/").rstrip("/") or "/"
    parts = p.strip("/").split("/")
    if parts[0] != "dashboard":
        return "cover", None
    return "dash", (parts[1] if len(parts) > 1 else DASH_HOME)

# ---------- App ----------
app = Dash(__name__, suppress_callback_exceptions=True, title=TITLE,
           meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"},
                      {"name": "description", "content": "Dashboard interactivo de análisis exploratorio: señales tempranas de bancarrota empresarial."}])
server = app.server  # para gunicorn en Render

# Plantilla HTML: idioma y tema recordado antes del primer pintado (evita el parpadeo claro/oscuro).
app.index_string = """<!DOCTYPE html>
<html lang="es" data-theme="dark">
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<script>try{var t=localStorage.getItem('bk-theme');if(t==='light'||t==='dark'){document.documentElement.dataset.theme=t;}}catch(e){}</script>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

def nav_item(k, t, q, ic):
    return dcc.Link([icon(ic), html.Div([html.B(t), html.Small(q)], className="nt")], href=f"/dashboard/{k}", id={"type": "nav", "k": k}, className="ni")

def sidebar():
    blocks = []
    for g in dict.fromkeys(x[5] for x in NAV):
        blocks.append(html.Div([html.Div(g, className="nav-group")] + [nav_item(k, t, q, ic) for k, t, q, _, ic, gg in NAV if gg == g], className="nav-block"))
    return html.Aside([
        dcc.Link([html.Span(className="logo", **{"aria-hidden": "true"}),
                  html.Div([html.B(TITLE), html.Small("Dashboard interactivo")], className="brand-t")], href="/", className="brand", title="Volver a la portada"),
        html.Nav(blocks, className="nav", **{"aria-label": "Secciones del dashboard"}),
        html.Div(id="progress", className="progress"),
        jbook_link("btn btn-jb"),
    ], className="side")

app.layout = html.Div([
    dcc.Location(id="url", refresh=False),
    html.A("Saltar al contenido", href="#content", className="skip"),
    # Un único interruptor de tema para toda la app (portada y dashboard): cambia el tema sin recargar.
    dcc.Checklist(id="theme", value=["dark"], className="theme", persistence=True,
                  options=[{"label": html.Span("Modo noche", className="theme-txt"), "value": "dark"}]),
    html.Div(cover(), id="cover-view"),
    html.Div([sidebar(), html.Main(id="content", className="main", tabIndex=-1)], id="dash-view", className="app"),
    html.Div(id="dummy", style={"display": "none"}), html.Div(id="dummy2", style={"display": "none"}),
], id="shell", className="mode-boot")

# Tema: lo aplica al <html> y lo recuerda (el script del <head> lo lee en la próxima visita).
app.clientside_callback(
    "function(v){var t=(v&&v.includes('dark'))?'dark':'light';document.documentElement.dataset.theme=t;try{localStorage.setItem('bk-theme',t);}catch(e){}return '';}",
    Output("dummy", "children"), Input("theme", "value"))

# Ruta → vista (portada o dashboard), título del documento, scroll arriba y foco en el contenido.
app.clientside_callback(
    "function(path){var T=%s,H=%s,N='%s';var p=(path||'/').replace(/\\/+$/,'')||'/';var parts=p.replace(/^\\//,'').split('/');"
    "var dash=parts[0]==='dashboard';var k=parts[1]||H;"
    "document.title=(dash?(T[k]||'Sección no encontrada')+' · ':'')+N;window.scrollTo({top:0});"
    "if(dash){var c=document.getElementById('content');if(c){c.focus({preventScroll:true});}}"
    "return dash?'mode-dash':'mode-cover';}" % (json.dumps(TITLES, ensure_ascii=False), json.dumps(DASH_HOME), TITLE.replace("'", "\\'")),
    Output("shell", "className"), Input("url", "pathname"))

# Menú horizontal en móvil: lleva la sección activa a la vista.
app.clientside_callback(
    "function(c){setTimeout(function(){var a=document.querySelector('.ni.active');if(a&&a.scrollIntoView){a.scrollIntoView({block:'nearest',inline:'center'});}},60);return '';}",
    Output("dummy2", "children"), Input("progress", "children"))

@app.callback(Output("content", "children"), Output({"type": "nav", "k": ALL}, "className"), Output("progress", "children"), Input("url", "pathname"))
def route(path):
    mode, key = parse_route(path)
    classes = ["ni active" if (mode == "dash" and k == key) else "ni" for k, *_ in NAV]
    if mode != "dash":
        return no_update, classes, no_update
    keys = [x[0] for x in NAV]
    if key not in PAGES:
        return html.Div(not_found(key), className="page"), classes, []
    i, n = keys.index(key), len(keys)
    prog = [html.Div([html.Span("Recorrido"), html.Span(f"{i + 1} / {n}", className="mono")], className="progress-top"),
            html.Div(html.Div(className="progress-fill", style={"width": f"{(i + 1) / n * 100:.0f}%"}), className="progress-track",
                     role="progressbar", **{"aria-valuenow": i + 1, "aria-valuemin": 1, "aria-valuemax": n, "aria-label": "Avance del recorrido"})]
    return html.Div([PAGES[key](), pager(key)], className="page"), classes, prog

def _sync(pref):   # al cambiar cuantitativas/cualitativas se actualiza la lista de variables
    @app.callback(Output(pref, "options"), Output(pref, "value"), Input(f"{pref}-tipo", "value"))
    def _(t):
        o = CAT if t == "cat" else FEATS
        return o, o[0]

for _p in ("uv", "bv"):
    _sync(_p)

@app.callback(Output("uv-out", "children"), Input("uv", "value"))
def on_uni(v):
    if v in CAT:   # cualitativa: dona + barras de frecuencia
        c = df[v].value_counts().sort_index().rename_axis("cat").reset_index(name="n")
        c["cat"] = c["cat"].astype(str)
        c["pct"] = c["n"] / len(df)
        donut = px.pie(c, names="cat", values="n", hole=.55, color_discrete_sequence=[PAL["safe"], PAL["mute"]])
        bar = px.bar(c, x="cat", y="n", text=c["pct"].map("{:.2%}".format), color_discrete_sequence=[PAL["safe"]])
        bar.update_xaxes(title=v, type="category"); bar.update_traces(textposition="outside", cliponaxis=False)
        big, small = c.loc[c["n"].idxmax()], c.loc[c["n"].idxmin()]
        if len(c) == 1:
            t1 = f"Todas las empresas tienen {v} = {big['cat']}: la variable es constante."
            t2 = "No aporta información para distinguir empresas; candidata a eliminarse antes de modelar."
        else:
            t1 = f"El {big['pct']:.1%} de las empresas tiene {v} = {big['cat']}."
            t2 = (f"Solo {small['n']:,} empresas ({small['pct']:.2%}) tienen {v} = {small['cat']}: categoría muy poco frecuente, "
                  "ojo con la estabilidad de cualquier conclusión sobre ese grupo." if small["pct"] < .05
                  else "Las categorías están repartidas de forma razonable.")
        return html.Div([html.Div([kpi(f"{v} = {r.cat}", f"{r.n:,} ({r.pct:.2%})") for r in c.itertuples()], className="grid2"),
                         html.Div([graph(donut, 340, t1), graph(bar, 340, t2)], className="grid2")])
    s = df[v].describe()   # cuantitativa: histograma + boxplot
    stats = {"Media": s["mean"], "Desv. estándar": s["std"], "Mínimo": s["min"], "Mediana": s["50%"], "Máximo": s["max"]}
    fig = px.histogram(clip(v), x=v, nbins=50, marginal="box", color_discrete_sequence=[PAL["safe"]])
    ec = px.ecdf(clip(v), x=v, color_discrete_sequence=[PAL["safe"]])
    q = df[v].quantile([.1, .5, .9])
    t = (f"La mitad de las empresas tiene {v} ≤ {q[.5]:.4g}; el 10 % más bajo llega a {q[.1]:.4g} y el 90 % a {q[.9]:.4g}. "
         "Sirve para leer percentiles: una curva muy empinada indica valores concentrados en un rango estrecho.")
    return html.Div([html.Div([kpi(k, f"{x:.4g}") for k, x in stats.items()], className="grid5"),
                     html.Div([graph(fig, 420, interp_dist(v)), graph(ec, 420, t)], className="grid2")])

@app.callback(Output("bv-out", "children"), Input("bv", "value"))
def on_bi(v):
    if v in CAT:   # cualitativa: tasa de bancarrota por categoría
        g = df.groupby(v)[TARGET].agg(tasa="mean", n="size").reset_index()
        g[v] = g[v].astype(str)
        fig = px.bar(g, x=v, y="tasa", text=g["tasa"].map("{:.2%}".format), color_discrete_sequence=[PAL["risk"]])
        fig.update_yaxes(title="Tasa de bancarrota", tickformat=".0%")
        fig.update_xaxes(type="category"); fig.update_traces(textposition="outside", cliponaxis=False)
        ct = df.groupby([v, "Estado"]).size().reset_index(name="n")
        ct[v] = ct[v].astype(str)
        fig2 = px.bar(ct, x=v, y="n", color="Estado", barmode="group", log_y=True, color_discrete_map=COLORS)
        pv = ct.pivot(index=v, columns="Estado", values="n").fillna(0).astype(int)
        t2 = ("Conteos por categoría (escala logarítmica, porque las quebradas son pocas): " +
              "; ".join(f"{v} = {i}: {r.get('No bancarrota', 0):,} sanas y {r.get('Bancarrota', 0):,} quebradas" for i, r in pv.iterrows()) + ".")
        return html.Div([html.Div([kpi(f"{v} = {r[v]}", f"{r['n']:,} empresas · {r['tasa']:.2%} quebró")
                                   for _, r in g.iterrows()], className="grid2"),
                         html.Div([graph(fig, 340, interp_cat(v, g)), graph(fig2, 340, t2)], className="grid2")])
    d = clip(v)   # cuantitativa: boxplot + histograma por estado
    box = px.box(d, x="Estado", y=v, color="Estado", color_discrete_map=COLORS)
    hist = px.histogram(d, x=v, color="Estado", barmode="overlay", opacity=.6, nbins=50,
                        histnorm="probability density", color_discrete_map=COLORS)
    m = df.groupby("Estado")[v].median()
    kp = [kpi(f"Mediana · {k}", f"{x:.4g}") for k, x in m.items()] + [kpi("r biserial (tamaño de efecto)", f"{rank_biserial(v):+.2f}")]
    ec = px.ecdf(d, x=v, color="Estado", color_discrete_map=COLORS, line_dash="Estado", line_dash_map=DASH)
    pq = df.groupby("Estado")[v].quantile([.1, .25, .5, .75, .9]).reset_index()
    pq.columns = ["Estado", "p", "valor"]
    pq["p"] = (pq["p"] * 100).astype(int).astype(str) + "%"
    pb = px.bar(pq, x="p", y="valor", color="Estado", barmode="group", color_discrete_map=COLORS)
    pb.update_xaxes(title="Percentil", categoryorder="array", categoryarray=["10%", "25%", "50%", "75%", "90%"])
    pv = pq.pivot(index="p", columns="Estado", values="valor")
    if (pv["Bancarrota"] < pv["No bancarrota"]).all() or (pv["Bancarrota"] > pv["No bancarrota"]).all():
        tp = f"Las quebradas están por {'debajo' if (pv['Bancarrota'] < pv['No bancarrota']).all() else 'encima'} en todos los percentiles: la diferencia es consistente a lo largo de la distribución."
    else:
        tp = "El orden entre grupos cambia según el percentil: la diferencia no es uniforme, conviene mirar también las colas."
    te = (f"La distancia máxima entre las dos curvas (KS) es {ks_stat(v):.2f}: 0 = distribuciones idénticas, 1 = separación total. "
          "Cuanto mayor, mejor distingue la variable a los grupos.")
    return html.Div([html.Div(kp, className="grid3"),
                     html.Div([graph(box, 380, interp_box(v)), graph(hist, 380, interp_hist(v))], className="grid2"),
                     html.Div([graph(ec, 380, te), graph(pb, 380, tp)], className="grid2")])

@app.callback(Output("mv-heat", "children"), Input("mv-n", "value"))
def on_heat(n):
    cols = list(BY_ABS.index[:n]) + [TARGET]
    c = df[cols].corr()
    fig = px.imshow(c, color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
    return graph(fig, 520, interp_heat(c, n))

@app.callback(Output("mv-sc", "children"), Input("mv-x", "value"), Input("mv-y", "value"))
def on_scatter(x, y):
    d = df.sample(min(len(df), 2000), random_state=0)
    fig = px.scatter(d, x=x, y=y, color="Estado", color_discrete_map=COLORS, opacity=.6, symbol="Estado", symbol_map=SYMBOL)
    return html.Div([graph(fig, 460, interp_scatter(x, y)), density(x, y)], className="grid2")

@app.callback(Output("ex-tbl", "data"), Output("ex-tbl", "columns"), Input("ex-cols", "value"))
def on_cols(cols):
    cols = cols or [TARGET]
    return df[cols].round(4).to_dict("records"), [{"name": c, "id": c} for c in cols]

@app.callback(Output("ex-dl", "data"), Input("ex-btn", "n_clicks"),
              State("ex-tbl", "derived_virtual_data"), prevent_initial_call=True)
def download(_, rows):
    return dcc.send_data_frame(pd.DataFrame(rows).to_csv, "seleccion.csv", index=False)

if __name__ == "__main__":
    app.run(debug=True)