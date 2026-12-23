# Bancarrota empresarial · Dashboard interactivo

<details>
<summary><b>🇬🇧 Read in English</b></summary>
<br>

**Corporate bankruptcy · Interactive dashboard**

<p align="center">
  <a href="https://dashboardvisualitation.vercel.app"><img src="https://raw.githubusercontent.com/Nataly-Cardenas/Nataly-Cardenas/main/assets/proyectos/bankruptcy-dashboard-dash-en.svg" width="100%" alt="Corporate bankruptcy dashboard"/></a>
</p>

<p align="center">
  <a href="https://dashboardvisualitation.vercel.app"><img src="https://img.shields.io/badge/Open%20dashboard-0601AB?style=for-the-badge" alt="Open dashboard"/></a>
  <img src="https://img.shields.io/badge/Plotly%20Dash-2044FA?style=for-the-badge" alt="Plotly Dash"/>
  <a href="https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction"><img src="https://img.shields.io/badge/UCI%20data-776EFE?style=for-the-badge" alt="UCI data"/></a>
</p>

Interactive dashboard to explore **what sets bankrupt companies apart**, based on their financial statements: 6,819 companies from the Taiwan Stock Exchange (1999–2009) and 95 ratios. Each section answers one question, and each chart comes with its own interpretation, computed from the data you select.

*The dashboard is in Spanish.*

<p align="center">
  <img src="docs/portada.png" width="100%" alt="Dashboard cover"/>
</p>
<p align="center">
  <img src="docs/bivariado.png" width="49%" alt="Bivariate section"/>
  <img src="docs/insights.png" width="49%" alt="Insights section"/>
</p>

## Tour

| Section | What it answers |
|---|---|
| **Marco teórico, Objetivos, Metodología** | What the project is about and how it was done |
| **Overview** | Which companies am I looking at? |
| **Univariado** | How is this variable distributed? |
| **Bivariado** | What changes between bankrupt and healthy companies? |
| **Multivariado** | How do variables relate? Correlations, radar profiles and PCA |
| **Insights** | What did we find? |
| **Data Explorer** | Table with filters, sorting and CSV download |
| **Creadoras** | Who made it |

It has dark and light modes and remembers your choice.

## Some findings

- **1 in 31 companies went bankrupt:** 220 out of 6,819, 3.2%.
- **The strongest single signal is *Net Income to Total Assets*:** correlation of −0.32 with bankruptcy. The higher the profitability, the fewer bankruptcies.
- **Many ratios measure almost the same thing:** 28 pairs have an absolute correlation of 0.9 or more.

> **Note:** The dashboard shows the exploratory analysis; it does not include the predictive model, which lives in [bankruptcy-prediction-ml](https://github.com/Nataly-Cardenas/bankruptcy-prediction-ml).

## Run it

Tested with Python 3.11. The data is already in `data/data.csv`.

```bash
git clone https://github.com/Nataly-Cardenas/bankruptcy-dashboard-dash.git
cd bankruptcy-dashboard-dash
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:8050> in your browser. To deploy it, the start command is `gunicorn app:server`.

## Structure

| File | Content |
|---|---|
| `app.py` | Data, charts and navigation |
| `assets/` | Styles, cover and photos |
| `data/data.csv` | Dataset |
| `docs/` | Screenshots for this README |

## The full project

| Stage | Repository |
|---|---|
| EDA in Python | [bankruptcy-eda-python](https://github.com/Nataly-Cardenas/bankruptcy-eda-python) |
| EDA in R | [bankruptcy-eda-r](https://github.com/Nataly-Cardenas/bankruptcy-eda-r) |
| Modeling | [bankruptcy-prediction-ml](https://github.com/Nataly-Cardenas/bankruptcy-prediction-ml) |
| **Dashboard** | this repository |

## Authors

- **Laura Rivera** · [GitHub](https://github.com/lauraformore)
- **Natalý Cárdenas** · [GitHub](https://github.com/Nataly-Cardenas)

Department of Mathematics, Physics and Data Science, Universidad del Norte. Course: Data Visualization. Originally published at [lauraformore/DASH_VIZ](https://github.com/lauraformore/DASH_VIZ).

</details>

<details open>
<summary><b>🇪🇸 Español</b></summary>
<br>

<p align="center">
  <a href="https://dashboardvisualitation.vercel.app"><img src="https://raw.githubusercontent.com/Nataly-Cardenas/Nataly-Cardenas/main/assets/proyectos/bankruptcy-dashboard-dash.svg" width="100%" alt="Dashboard de bancarrota empresarial"/></a>
</p>

<p align="center">
  <a href="https://dashboardvisualitation.vercel.app"><img src="https://img.shields.io/badge/Abrir%20dashboard-0601AB?style=for-the-badge" alt="Abrir dashboard"/></a>
  <img src="https://img.shields.io/badge/Plotly%20Dash-2044FA?style=for-the-badge" alt="Plotly Dash"/>
  <a href="https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction"><img src="https://img.shields.io/badge/Datos%20UCI-776EFE?style=for-the-badge" alt="Datos UCI"/></a>
</p>

Dashboard interactivo para explorar **qué distingue a las empresas que quiebran** a partir de sus estados financieros: 6.819 empresas de la Bolsa de Taiwán (1999–2009) y 95 ratios. Cada sección responde una pregunta y cada gráfica trae su interpretación, calculada con los datos que elijas.

<p align="center">
  <img src="docs/portada.png" width="100%" alt="Portada del dashboard"/>
</p>
<p align="center">
  <img src="docs/bivariado.png" width="49%" alt="Sección Bivariado"/>
  <img src="docs/insights.png" width="49%" alt="Sección Insights"/>
</p>

## Recorrido

| Sección | Qué responde |
|---|---|
| **Marco teórico, Objetivos y Metodología** | De qué trata el proyecto y cómo se hizo |
| **Overview** | ¿Qué empresas estoy viendo? |
| **Univariado** | ¿Cómo se distribuye esta variable? |
| **Bivariado** | ¿Qué cambia entre bancarrota y no bancarrota? |
| **Multivariado** | ¿Cómo se relacionan las variables? Correlaciones, perfiles en radar y PCA |
| **Insights** | ¿Qué descubrimos? |
| **Data Explorer** | Tabla con filtros, orden y descarga en CSV |
| **Creadoras** | Quiénes lo hicimos |

Tiene modo noche y modo claro, y recuerda el que elijas.

## Algunos hallazgos

- **Quebró 1 de cada 31 empresas:** 220 de 6.819, el 3,2 %.
- **La señal individual más fuerte es *Net Income to Total Assets*:** correlación de −0,32 con la quiebra. A más rentabilidad, menos quiebras.
- **Muchos ratios miden casi lo mismo:** 28 pares tienen una correlación de 0,9 o más en valor absoluto.

> **Nota:** El dashboard muestra el análisis exploratorio; no incluye el modelo predictivo, que está en [bankruptcy-prediction-ml](https://github.com/Nataly-Cardenas/bankruptcy-prediction-ml).

## Ejecutarlo

Se probó con Python 3.11. Los datos ya vienen en `data/data.csv`.

```bash
git clone https://github.com/Nataly-Cardenas/bankruptcy-dashboard-dash.git
cd bankruptcy-dashboard-dash
pip install -r requirements.txt
python app.py
```

Abre <http://127.0.0.1:8050> en el navegador. Para desplegarlo, el comando de inicio es `gunicorn app:server`.

## Estructura

| Archivo | Contenido |
|---|---|
| `app.py` | Datos, gráficas y navegación |
| `assets/` | Estilos, portada y fotos |
| `data/data.csv` | Dataset |
| `docs/` | Capturas de este README |

## El proyecto completo

| Etapa | Repositorio |
|---|---|
| EDA en Python | [bankruptcy-eda-python](https://github.com/Nataly-Cardenas/bankruptcy-eda-python) |
| EDA en R | [bankruptcy-eda-r](https://github.com/Nataly-Cardenas/bankruptcy-eda-r) |
| Modelado | [bankruptcy-prediction-ml](https://github.com/Nataly-Cardenas/bankruptcy-prediction-ml) |
| **Dashboard** | este repositorio |

## Autoras

- **Laura Rivera** · [GitHub](https://github.com/lauraformore)
- **Natalý Cárdenas** · [GitHub](https://github.com/Nataly-Cardenas)

Departamento de Matemáticas, Física y Ciencia de Datos, Universidad del Norte. Asignatura: Visualización de Datos. Publicado originalmente en [lauraformore/DASH_VIZ](https://github.com/lauraformore/DASH_VIZ).

</details>
