"""
Atlas COVID-19 · Europe
Un tableau de bord Streamlit sur les cas et décès quotidiens de 30 pays de l'UE/EEE
(janvier 2020 → octobre 2022).

Lancer :  streamlit run app.py
Le fichier `data-covid.csv` doit se trouver à côté de ce script
(sinon l'app propose de le téléverser).
"""

from __future__ import annotations

import io
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Atlas COVID-19 · Europe",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "data-covid.csv"

# Compatibilité : `width="stretch"` remplace `use_container_width` dans les versions récentes
_ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _ST_VERSION >= (1, 50) else {"use_container_width": True}
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}

# ── Palette « encre sur papier » ────────────────────────────────────
PAPER = "#F6F3EC"
PAPER_DEEP = "#EFEADF"
INK = "#1B1B1F"
INK_SOFT = "#3A3936"
MUTED = "#8A877F"
RULE = "#E2DDD2"
BLUE = "#2A5C8A"   # cas
RED = "#B23A48"    # décès

# Couleurs catégorielles pour comparer des pays (contrastées, sobres)
PALETTE = ["#2A5C8A", "#B23A48", "#D08C2E", "#3F8F6B", "#6C4F9C",
           "#1B1B1F", "#C2617E", "#5B8FB9", "#8C6D46", "#7A9A3A"]

SEQ_BLUE = [[0, "#F1EEE6"], [0.15, "#D3DEE6"], [0.4, "#8FB0CB"],
            [0.7, "#3F72A0"], [1, "#14324F"]]
SEQ_RED = [[0, "#F3EDE6"], [0.15, "#EBCFCF"], [0.4, "#D58A93"],
           [0.7, "#A8364A"], [1, "#55141F"]]

MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
          "août", "septembre", "octobre", "novembre", "décembre"]
MONTHS_SHORT = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.",
                "août", "sept.", "oct.", "nov.", "déc."]

COUNTRY_FR = {
    "Austria": "Autriche", "Belgium": "Belgique", "Bulgaria": "Bulgarie",
    "Croatia": "Croatie", "Cyprus": "Chypre", "Czechia": "Tchéquie",
    "Denmark": "Danemark", "Estonia": "Estonie", "Finland": "Finlande",
    "France": "France", "Germany": "Allemagne", "Greece": "Grèce",
    "Hungary": "Hongrie", "Iceland": "Islande", "Ireland": "Irlande",
    "Italy": "Italie", "Latvia": "Lettonie", "Liechtenstein": "Liechtenstein",
    "Lithuania": "Lituanie", "Luxembourg": "Luxembourg", "Malta": "Malte",
    "Netherlands": "Pays-Bas", "Norway": "Norvège", "Poland": "Pologne",
    "Portugal": "Portugal", "Romania": "Roumanie", "Slovakia": "Slovaquie",
    "Slovenia": "Slovénie", "Spain": "Espagne", "Sweden": "Suède",
}
DEFAULT_COUNTRIES = ["France", "Allemagne", "Italie", "Espagne", "Pologne"]

# ── Thème Plotly maison, appliqué à tous les graphiques ─────────────
pio.templates["atelier"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=INK_SOFT, size=12.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        separators=", ",  # virgule décimale, espace pour les milliers
        margin=dict(l=4, r=12, t=16, b=8),
        xaxis=dict(showgrid=False, zeroline=False, linecolor="#CFC9BC",
                   ticks="outside", tickcolor="#CFC9BC", ticklen=4,
                   tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=RULE, zeroline=False, ticks="",
                   tickfont=dict(color=MUTED), title=dict(standoff=8)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=INK_SOFT),
                    title=dict(text="")),
        hoverlabel=dict(bgcolor="white", bordercolor=RULE,
                        font=dict(color=INK, size=12, family="Inter, sans-serif")),
        hovermode="x unified",
    )
)
pio.templates.default = "atelier"


# ════════════════════════════════════════════════════════════════════
#  STYLE
# ════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

html, body, .stApp, [data-testid="stMarkdownContainer"], button, input, textarea {{
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}}
.stApp {{ background: {PAPER}; color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], #MainMenu, footer {{ display: none !important; }}
.block-container {{ max-width: 1240px; padding-top: 2.6rem; padding-bottom: 3rem; }}

h1, h2, h3, h4 {{
    font-family: 'Fraunces', Georgia, serif !important;
    color: {INK}; letter-spacing: -0.015em;
}}

/* ── En-tête éditorial ── */
.eyebrow {{
    text-transform: uppercase; letter-spacing: .16em; font-size: .72rem;
    font-weight: 600; color: {RED};
}}
.masthead h1 {{
    font-size: clamp(2.3rem, 4.4vw, 3.7rem); line-height: 1.04;
    font-weight: 600; margin: .5rem 0 .9rem 0; padding: 0; max-width: 900px;
}}
.masthead h1 em {{ font-style: italic; font-weight: 400; color: {BLUE}; }}
.lede {{ font-size: 1.08rem; line-height: 1.65; color: {INK_SOFT}; max-width: 720px; margin: 0; }}
.meta {{
    display: flex; flex-wrap: wrap; gap: .4rem 2rem; margin-top: 1.4rem;
    padding-top: .9rem; border-top: 1px solid {RULE};
    font-size: .82rem; color: {MUTED};
}}
.meta b {{ color: {INK}; font-weight: 600; }}

/* ── Bandeau de chiffres clés ── */
.kpi-grid {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    border-top: 2px solid {INK}; border-bottom: 1px solid {RULE};
    margin: 2.2rem 0 .6rem 0;
}}
.kpi {{ padding: 1.1rem 1.2rem 1.25rem 0; }}
.kpi + .kpi {{ padding-left: 1.2rem; border-left: 1px solid {RULE}; }}
.kpi-label {{
    font-size: .7rem; text-transform: uppercase; letter-spacing: .11em;
    color: {MUTED}; font-weight: 600; display: flex; align-items: center; gap: .45rem;
}}
.kpi-label i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.kpi-value {{
    font-family: 'Fraunces', Georgia, serif; font-size: 2.15rem; font-weight: 600;
    line-height: 1.1; margin: .4rem 0 .25rem 0; color: {INK};
    font-variant-numeric: tabular-nums;
}}
.kpi-sub {{ font-size: .8rem; color: {MUTED}; line-height: 1.4; }}
.scope {{ font-size: .8rem; color: {MUTED}; margin-bottom: 1.6rem; }}
.scope b {{ color: {INK_SOFT}; font-weight: 600; }}
@media (max-width: 960px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi + .kpi {{ border-left: none; padding-left: 0; }}
}}

/* ── Titres de section ── */
.sec-title {{
    font-family: 'Fraunces', Georgia, serif; font-size: 1.5rem; font-weight: 600;
    color: {INK}; margin: 1.4rem 0 .15rem 0; letter-spacing: -0.01em;
}}
.sec-note {{ color: {MUTED}; font-size: .9rem; margin: 0 0 .4rem 0; max-width: 760px; line-height: 1.5; }}
.chart-label {{
    font-size: .72rem; text-transform: uppercase; letter-spacing: .11em;
    font-weight: 600; color: {INK_SOFT}; margin: .8rem 0 -.2rem 0;
}}

/* ── Onglets ── */
.stTabs [data-baseweb="tab-list"] {{ gap: 2rem; border-bottom: 1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{
    padding: .7rem 0; background: transparent; color: {MUTED}; font-weight: 500;
}}
.stTabs [data-baseweb="tab"] p {{ font-size: .95rem; }}
.stTabs [aria-selected="true"] {{ color: {INK} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {INK} !important; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* ── Barre latérale ── */
[data-testid="stSidebar"] {{ background: {PAPER_DEEP}; border-right: 1px solid {RULE}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.brand {{ font-family: 'Fraunces', Georgia, serif; font-size: 1.4rem; font-weight: 600; color: {INK}; }}
.brand span {{ color: {RED}; }}
.brand-sub {{ font-size: .78rem; color: {MUTED}; margin: .1rem 0 1.4rem 0; }}
.side-h {{
    font-size: .68rem; text-transform: uppercase; letter-spacing: .13em;
    font-weight: 600; color: {MUTED}; margin: 1.3rem 0 .3rem 0;
}}
.side-note {{ font-size: .78rem; color: {MUTED}; line-height: 1.55; }}
[data-baseweb="tag"] {{ background-color: {INK} !important; border-radius: 4px !important; }}
[data-baseweb="tag"] span, [data-baseweb="tag"] svg {{ color: {PAPER} !important; fill: {PAPER} !important; }}

/* ── Bouton de téléchargement ── */
[data-testid="stDownloadButton"] button {{
    background: {INK}; color: {PAPER}; border: none; border-radius: 6px;
    padding: .5rem 1.2rem; font-weight: 500;
}}
[data-testid="stDownloadButton"] button:hover {{ background: {RED}; color: white; }}

/* ── Pied de page ── */
.colophon {{
    margin-top: 3rem; padding-top: 1rem; border-top: 2px solid {INK};
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem;
    font-size: .8rem; color: {MUTED};
}}
.colophon b {{ color: {INK_SOFT}; }}
</style>
""",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════
#  OUTILS DE FORMATAGE
# ════════════════════════════════════════════════════════════════════

NBSP = " "


def fr(x: float, decimals: int = 0) -> str:
    """12345.6 → '12 345,6' (format français)."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", NBSP).replace(".", ",")


def compact(x: float) -> str:
    """Nombre court et lisible : 12,3 M · 845 k · 9 120."""
    if abs(x) >= 1e6:
        return f"{fr(x / 1e6, 1)}{NBSP}M"
    if abs(x) >= 1e4:
        return f"{fr(x / 1e3, 0)}{NBSP}k"
    return fr(x)


def date_fr(d, short: bool = False) -> str:
    d = pd.Timestamp(d)
    months = MONTHS_SHORT if short else MONTHS
    return f"{d.day} {months[d.month - 1]} {d.year}"


def sort_key(s: str) -> str:
    return unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode().lower()


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def french_date_ticks(fig: go.Figure, start, end) -> None:
    """Remplace les mois anglais de Plotly par des libellés français."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    span = (end - start).days
    if span > 540:
        freq, fmt = "6MS", lambda v: f"{MONTHS_SHORT[v.month - 1]} {v.year}"
    elif span > 200:
        freq, fmt = "3MS", lambda v: f"{MONTHS_SHORT[v.month - 1]} {v.year}"
    elif span > 45:
        freq, fmt = "MS", lambda v: f"{MONTHS_SHORT[v.month - 1]} {str(v.year)[2:]}"
    else:
        freq, fmt = "7D", lambda v: f"{v.day} {MONTHS_SHORT[v.month - 1]}"
    ticks = pd.date_range(start, end, freq=freq)
    if len(ticks) == 0:
        ticks = pd.DatetimeIndex([start])
    fig.update_xaxes(tickvals=ticks, ticktext=[fmt(v) for v in ticks])


def show(fig: go.Figure) -> None:
    # theme=None : on garde NOTRE thème plutôt que celui de Streamlit
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, **STRETCH)


# ════════════════════════════════════════════════════════════════════
#  DONNÉES
# ════════════════════════════════════════════════════════════════════
# --- DATA START

@st.cache_data(show_spinner=False)
def load_data(source: str | bytes) -> pd.DataFrame:
    """Lit le CSV, nettoie les types, traduit les noms de pays."""
    raw = pd.read_csv(io.BytesIO(source) if isinstance(source, bytes) else source)
    df = raw.rename(columns={
        "countriesAndTerritories": "country_en",
        "countryterritoryCode": "iso3",
        "popData2020": "pop",
    })
    df["date"] = pd.to_datetime(df["dateRep"], format="%d/%m/%Y")
    df["country"] = df["country_en"].map(COUNTRY_FR).fillna(df["country_en"])
    df[["cases", "deaths"]] = df[["cases", "deaths"]].fillna(0)
    return (
        df[["date", "country", "iso3", "pop", "cases", "deaths"]]
        .sort_values(["country", "date"])
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Série quotidienne continue par pays + moyennes glissantes sur 7 jours.

    Les valeurs négatives (corrections rétroactives) sont conservées dans les
    colonnes brutes — donc dans les totaux — mais ramenées à zéro avant le lissage.
    """
    frames = []
    for (country, iso3, pop), g in df.groupby(["country", "iso3", "pop"]):
        s = (g.groupby("date")[["cases", "deaths"]].sum()
               .asfreq("D", fill_value=0))
        smooth = s.clip(lower=0).rolling(7, min_periods=1).mean().add_suffix("_7j")
        f = pd.concat([s, smooth], axis=1).rename_axis("date").reset_index()
        f["country"], f["iso3"], f["pop"] = country, iso3, pop
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def period_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """Bilan par pays sur la période filtrée."""
    t = (daily.groupby(["country", "iso3", "pop"], as_index=False)[["cases", "deaths"]].sum())
    t["inc"] = t["cases"] / t["pop"] * 1e5        # cas pour 100 000 hab.
    t["mort"] = t["deaths"] / t["pop"] * 1e5      # décès pour 100 000 hab.
    t["cfr"] = np.where(t["cases"] > 0, t["deaths"] / t["cases"] * 100, np.nan)
    return t


def monthly_matrix(daily: pd.DataFrame, col: str) -> pd.DataFrame:
    """Matrice pays × mois de l'incidence mensuelle pour 100 000 hab."""
    m = daily.assign(month=daily["date"].dt.to_period("M"), v=daily[col].clip(lower=0))
    agg = m.groupby(["country", "pop", "month"], as_index=False)["v"].sum()
    agg["rate"] = agg["v"] / agg["pop"] * 1e5
    mat = agg.pivot(index="country", columns="month", values="rate").fillna(0)
    return mat.loc[mat.sum(axis=1).sort_values(ascending=True).index]

# --- DATA END


if DATA_PATH.exists():
    source: str | bytes = str(DATA_PATH)
else:
    st.markdown('<div class="eyebrow">Données manquantes</div>', unsafe_allow_html=True)
    up = st.file_uploader("Dépose le fichier data-covid.csv", type="csv")
    if up is None:
        st.stop()
    source = up.getvalue()

with st.spinner("Préparation des séries…"):
    raw = load_data(source)
    daily = build_daily(raw)

ALL_COUNTRIES = sorted(daily["country"].unique(), key=sort_key)
DMIN, DMAX = daily["date"].min().date(), daily["date"].max().date()


# ════════════════════════════════════════════════════════════════════
#  BARRE LATÉRALE — FILTRES
# ════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="brand">Atlas <span>◐</span> COVID-19</div>'
                '<div class="brand-sub">30 pays de l\'UE/EEE · 2020–2022</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="side-h">Pays comparés</div>', unsafe_allow_html=True)
    selected = st.multiselect(
        "Pays", ALL_COUNTRIES,
        default=[c for c in DEFAULT_COUNTRIES if c in ALL_COUNTRIES],
        label_visibility="collapsed", placeholder="Choisir des pays…",
    )

    st.markdown('<div class="side-h">Période</div>', unsafe_allow_html=True)
    d0, d1 = st.slider("Période", min_value=DMIN, max_value=DMAX, value=(DMIN, DMAX),
                       format="DD/MM/YYYY", label_visibility="collapsed")

    st.markdown('<div class="side-h">Indicateur</div>', unsafe_allow_html=True)
    metric = st.radio("Indicateur", ["Cas", "Décès"], horizontal=True,
                      label_visibility="collapsed")
    per100k = st.toggle("Pour 100 000 habitants", value=True)

    st.markdown(
        '<div class="side-h">Lecture</div>'
        '<div class="side-note">Courbes lissées sur 7 jours. Les corrections '
        'rétroactives (valeurs négatives) sont incluses dans les totaux mais '
        'ignorées dans les moyennes glissantes. Les pays comparés pilotent les '
        'chiffres clés et l\'onglet <i>Dynamique</i> ; carte, vagues et bilan '
        'couvrent les 30 pays.</div>',
        unsafe_allow_html=True,
    )

if not selected:
    selected = ALL_COUNTRIES

M_COL = "cases" if metric == "Cas" else "deaths"
M_COLOR = BLUE if metric == "Cas" else RED
M_SEQ = SEQ_BLUE if metric == "Cas" else SEQ_RED
M_WORD = "cas" if metric == "Cas" else "décès"

ts0, ts1 = pd.Timestamp(d0), pd.Timestamp(d1)
period = daily[(daily["date"] >= ts0) & (daily["date"] <= ts1)]
sel = period[period["country"].isin(selected)]
totals = period_totals(period)


# ════════════════════════════════════════════════════════════════════
#  EN-TÊTE
# ════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
<div class="masthead">
  <div class="eyebrow">Observatoire épidémiologique · Europe</div>
  <h1>Trente pays, mille jours <em>de pandémie.</em></h1>
  <p class="lede">Cas confirmés et décès déclarés chaque jour dans les pays de l'Union
  européenne et de l'Espace économique européen, du premier signalement
  jusqu'à l'automne 2022. Choisissez vos pays et votre période à gauche :
  tout le reste s'adapte.</p>
  <div class="meta">
    <span>Couverture <b>{date_fr(DMIN)} → {date_fr(DMAX)}</b></span>
    <span><b>{len(ALL_COUNTRIES)}</b> pays</span>
    <span><b>{fr(len(raw))}</b> relevés quotidiens</span>
    <span>Population de référence <b>2020</b></span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════
#  CHIFFRES CLÉS (sélection + période)
# ════════════════════════════════════════════════════════════════════

pop_sel = raw.drop_duplicates("country").set_index("country").loc[selected, "pop"].sum()
tot_cases, tot_deaths = sel["cases"].sum(), sel["deaths"].sum()
agg_sel = sel.groupby("date")[["cases_7j", "deaths_7j"]].sum()

if len(agg_sel):
    peak_day = agg_sel["cases_7j"].idxmax()
    peak_val = agg_sel["cases_7j"].max()
    peak_txt, peak_sub = compact(peak_val), f"cas/jour · {date_fr(peak_day, short=True)}"
else:
    peak_txt, peak_sub = "—", "aucune donnée"

cfr = tot_deaths / tot_cases * 100 if tot_cases > 0 else float("nan")

kpis = [
    ("Cas confirmés", compact(tot_cases), f"{fr(tot_cases / pop_sel * 1e5)} pour 100 000 hab.", BLUE),
    ("Décès", compact(tot_deaths), f"{fr(tot_deaths / pop_sel * 1e5)} pour 100 000 hab.", RED),
    ("Population couverte", compact(pop_sel), f"{len(selected)} pays", INK),
    ("Létalité apparente", f"{fr(cfr, 2)}{NBSP}%" if np.isfinite(cfr) else "—",
     "décès ÷ cas déclarés", "#D08C2E"),
    ("Pic de contamination", peak_txt, peak_sub, BLUE),
]
cards = "".join(
    f'<div class="kpi"><div class="kpi-label"><i style="background:{c}"></i>{lbl}</div>'
    f'<div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>'
    for lbl, val, sub, c in kpis
)
scope = ("les 30 pays" if len(selected) == len(ALL_COUNTRIES)
         else ", ".join(selected[:6]) + (f" et {len(selected) - 6} autres" if len(selected) > 6 else ""))
st.markdown(
    f'<div class="kpi-grid">{cards}</div>'
    f'<div class="scope">Sélection : <b>{scope}</b> · du {date_fr(d0)} au {date_fr(d1)}</div>',
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════
#  ONGLETS
# ════════════════════════════════════════════════════════════════════

tab_dyn, tab_map, tab_waves, tab_bilan, tab_data = st.tabs(
    ["Dynamique", "Carte", "Vagues", "Bilan", "Données"]
)

unit = " pour 100 000 hab." if per100k else ""
y_fmt = ",.1f" if per100k else ",.0f"


# ── 1. DYNAMIQUE ────────────────────────────────────────────────────
with tab_dyn:
    st.markdown('<div class="sec-title">Le rythme de l\'épidémie</div>'
                '<p class="sec-note">Moyenne quotidienne sur 7 jours pour l\'ensemble de la '
                'sélection. Le point marque le pic de la période.</p>',
                unsafe_allow_html=True)

    def area_chart(col: str, color: str, word: str) -> go.Figure:
        y = agg_sel[col] / pop_sel * 1e5 if per100k else agg_sel[col]
        fig = go.Figure(go.Scatter(
            x=y.index, y=y, mode="lines", line=dict(color=color, width=1.8),
            fill="tozeroy", fillcolor=rgba(color, 0.10),
            hovertemplate=f"%{{x|%d/%m/%Y}} · <b>%{{y:{y_fmt}}}</b> {word}/jour{unit}<extra></extra>",
        ))
        if len(y) and y.max() > 0:
            px_, py_ = y.idxmax(), y.max()
            fig.add_trace(go.Scatter(x=[px_], y=[py_], mode="markers", hoverinfo="skip",
                                     marker=dict(size=9, color=PAPER, line=dict(color=color, width=2))))
            fig.add_annotation(
                x=px_, y=py_, text=f"<b>{fr(py_, 1 if per100k else 0)}</b> · {date_fr(px_, short=True)}",
                showarrow=False, yshift=16, font=dict(size=12, color=INK),
                xanchor="right" if px_ > y.index[len(y) // 2] else "left",
            )
        fig.update_layout(height=280, showlegend=False, hovermode="x",
                          yaxis=dict(rangemode="tozero"))
        french_date_ticks(fig, d0, d1)
        return fig

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f'<div class="chart-label" style="color:{BLUE}">● Nouveaux cas{unit}</div>',
                    unsafe_allow_html=True)
        show(area_chart("cases_7j", BLUE, "cas"))
    with c2:
        st.markdown(f'<div class="chart-label" style="color:{RED}">● Nouveaux décès{unit}</div>',
                    unsafe_allow_html=True)
        show(area_chart("deaths_7j", RED, "décès"))

    st.markdown(f'<div class="sec-title">Pays par pays</div>'
                f'<p class="sec-note">{metric} quotidiens (moyenne 7 jours){unit}. '
                f'Cliquez sur un pays dans la légende pour le masquer, double-cliquez '
                f'pour l\'isoler.</p>',
                unsafe_allow_html=True)

    fig = go.Figure()
    for i, country in enumerate(sorted(selected, key=sort_key)):
        g = sel[sel["country"] == country]
        y = g[f"{M_COL}_7j"] / g["pop"] * 1e5 if per100k else g[f"{M_COL}_7j"]
        fig.add_trace(go.Scatter(
            x=g["date"], y=y, name=country, mode="lines",
            line=dict(width=1.6, color=PALETTE[i % len(PALETTE)]),
            hovertemplate=f"%{{y:{y_fmt}}}",
        ))
    fig.update_layout(height=440, yaxis=dict(rangemode="tozero"),
                      hoverlabel=dict(namelength=-1))
    french_date_ticks(fig, d0, d1)
    show(fig)


# ── 2. CARTE ────────────────────────────────────────────────────────
with tab_map:
    map_col = "inc" if metric == "Cas" else "mort"
    st.markdown(f'<div class="sec-title">Géographie de l\'épidémie</div>'
                f'<p class="sec-note">Total des {M_WORD} pour 100 000 habitants entre le '
                f'{date_fr(d0)} et le {date_fr(d1)}. Survolez un pays pour le détail.</p>',
                unsafe_allow_html=True)

    fig = px.choropleth(
        totals, locations="iso3", color=map_col, hover_name="country",
        color_continuous_scale=M_SEQ, scope="europe",
        custom_data=["cases", "deaths", "inc", "mort"],
    )
    fig.update_traces(
        marker_line_color=PAPER, marker_line_width=0.8,
        hovertemplate=("<b>%{hovertext}</b><br>"
                       "Cas : %{customdata[0]:,.0f} · %{customdata[2]:,.0f} / 100k<br>"
                       "Décès : %{customdata[1]:,.0f} · %{customdata[3]:,.1f} / 100k<extra></extra>"),
    )
    fig.update_geos(
        fitbounds="locations", showframe=False, showcoastlines=False,
        showland=True, landcolor="#E9E4D8", showcountries=True, countrycolor=PAPER,
        showocean=False, showlakes=False, bgcolor="rgba(0,0,0,0)",
        projection_type="conic conformal",
    )
    fig.update_layout(
        height=640, margin=dict(l=0, r=0, t=0, b=0), hovermode="closest",
        coloraxis_colorbar=dict(orientation="h", thickness=8, len=0.35, x=0, xanchor="left",
                                y=0.02, yanchor="bottom", title=dict(text=""),
                                outlinewidth=0, tickfont=dict(color=MUTED, size=11)),
    )
    show(fig)


# ── 3. VAGUES ───────────────────────────────────────────────────────
with tab_waves:
    st.markdown(f'<div class="sec-title">Les vagues, mois après mois</div>'
                f'<p class="sec-note">Chaque case : {M_WORD} du mois pour 100 000 habitants. '
                f'Les pays sont classés du plus touché (en haut) au moins touché sur la période. '
                f'L\'échelle sature au 97ᵉ centile pour que les vagues restent lisibles.</p>',
                unsafe_allow_html=True)

    mat = monthly_matrix(period, M_COL)
    if mat.shape[1] == 0:
        st.info("Période trop courte pour une vue mensuelle.")
    else:
        months = [f"{MONTHS_SHORT[p.month - 1]} {str(p.year)[2:]}" for p in mat.columns]
        zmax = float(np.nanquantile(mat.values, 0.97)) or 1.0
        fig = go.Figure(go.Heatmap(
            z=mat.values, x=months, y=mat.index, colorscale=M_SEQ, zmin=0, zmax=zmax,
            xgap=2, ygap=2,
            hovertemplate=f"<b>%{{y}}</b> · %{{x}}<br>%{{z:,.1f}} {M_WORD} / 100k<extra></extra>",
            colorbar=dict(thickness=8, len=0.5, outlinewidth=0, tickfont=dict(color=MUTED, size=11)),
        ))
        fig.update_layout(height=max(420, 22 * len(mat) + 80), hovermode="closest",
                          xaxis=dict(side="top", ticks="", linecolor="rgba(0,0,0,0)",
                                     tickangle=0, nticks=12),
                          yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=INK_SOFT)))
        show(fig)


# ── 4. BILAN ────────────────────────────────────────────────────────
with tab_bilan:
    st.markdown('<div class="sec-title">Qui a été le plus touché ?</div>'
                '<p class="sec-note">Totaux de la période rapportés à la population. '
                'Les pays de votre sélection sont mis en couleur.</p>',
                unsafe_allow_html=True)

    def ranking(col: str, color: str, fmt: str) -> go.Figure:
        t = totals.sort_values(col)
        colors = [color if c in selected else "#CFC9BC" for c in t["country"]]
        fig = go.Figure(go.Bar(
            x=t[col], y=t["country"], orientation="h", marker_color=colors,
            text=[fr(v, 0 if fmt == ",.0f" else 1) for v in t[col]],
            textposition="outside", textfont=dict(size=11, color=INK_SOFT), cliponaxis=False,
            hovertemplate=f"<b>%{{y}}</b> · %{{x:{fmt}}} / 100k<extra></extra>",
        ))
        fig.update_layout(height=22 * len(t) + 40, hovermode="closest", bargap=0.35,
                          xaxis=dict(showticklabels=False, linecolor="rgba(0,0,0,0)", ticks=""),
                          yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=INK_SOFT)),
                          margin=dict(l=4, r=48, t=8, b=8))
        return fig

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f'<div class="chart-label" style="color:{BLUE}">● Cas pour 100 000 hab.</div>',
                    unsafe_allow_html=True)
        show(ranking("inc", BLUE, ",.0f"))
    with c2:
        st.markdown(f'<div class="chart-label" style="color:{RED}">● Décès pour 100 000 hab.</div>',
                    unsafe_allow_html=True)
        show(ranking("mort", RED, ",.1f"))

    st.markdown('<div class="sec-title">Contaminations et mortalité</div>'
                '<p class="sec-note">Chaque cercle est un pays, sa taille suit la population. '
                'Les pointillés marquent les médianes : en haut à gauche, beaucoup de décès '
                'pour relativement peu de cas déclarés.</p>',
                unsafe_allow_html=True)

    t = totals.copy()
    t["is_sel"] = t["country"].isin(selected)
    fig = go.Figure()
    for flag, color, alpha in [(False, "#A9A397", 0.45), (True, RED, 0.85)]:
        s = t[t["is_sel"] == flag]
        fig.add_trace(go.Scatter(
            x=s["inc"], y=s["mort"], mode="markers+text", text=s["country"],
            textposition="top center", textfont=dict(size=11, color=INK_SOFT if flag else MUTED),
            marker=dict(size=np.sqrt(s["pop"]) / np.sqrt(t["pop"].max()) * 46 + 6,
                        color=rgba(color, alpha), line=dict(color=PAPER, width=1)),
            customdata=s[["cfr"]],
            hovertemplate=("<b>%{text}</b><br>%{x:,.0f} cas / 100k<br>%{y:,.1f} décès / 100k"
                           "<br>Létalité apparente %{customdata[0]:.2f} %<extra></extra>"),
            showlegend=False,
        ))
    for v, axis in [(t["inc"].median(), "x"), (t["mort"].median(), "y")]:
        kw = dict(line=dict(color=MUTED, width=1, dash="dot"))
        (fig.add_vline if axis == "x" else fig.add_hline)(v, **kw)
    fig.update_layout(height=560, hovermode="closest",
                      xaxis=dict(title="Cas pour 100 000 hab.", showgrid=True, gridcolor=RULE),
                      yaxis=dict(title="Décès pour 100 000 hab."))
    show(fig)


# ── 5. DONNÉES ──────────────────────────────────────────────────────
with tab_data:
    st.markdown('<div class="sec-title">Les données brutes</div>'
                '<p class="sec-note">Relevés quotidiens filtrés selon vos pays et votre période, '
                'du plus récent au plus ancien.</p>',
                unsafe_allow_html=True)

    table = (sel[["date", "country", "cases", "deaths", "cases_7j", "deaths_7j", "pop"]]
             .sort_values(["date", "country"], ascending=[False, True])
             .rename(columns={"date": "Date", "country": "Pays", "cases": "Cas",
                              "deaths": "Décès", "cases_7j": "Cas (moy. 7 j)",
                              "deaths_7j": "Décès (moy. 7 j)", "pop": "Population"}))
    st.dataframe(
        table, hide_index=True, height=460,
        column_config={
            "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Cas": st.column_config.NumberColumn(format="%d"),
            "Décès": st.column_config.NumberColumn(format="%d"),
            "Cas (moy. 7 j)": st.column_config.NumberColumn(format="%.1f"),
            "Décès (moy. 7 j)": st.column_config.NumberColumn(format="%.1f"),
            "Population": st.column_config.NumberColumn(format="%d"),
        },
        **STRETCH,
    )
    st.download_button(
        "Télécharger la sélection (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        file_name=f"covid_selection_{d0:%Y%m%d}_{d1:%Y%m%d}.csv",
        mime="text/csv",
    )


# ════════════════════════════════════════════════════════════════════
#  COLOPHON
# ════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
<div class="colophon">
  <span><b>Atlas COVID-19 · Europe</b> — conçu avec Streamlit & Plotly</span>
  <span>Données : relevés quotidiens nationaux (format ECDC), population 2020</span>
</div>
""",
    unsafe_allow_html=True,
)
