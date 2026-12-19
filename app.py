"""Aplikacja do badania sprawności modułowego modelu i harmonogramu ED + DP."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modular_model import (
    TrainedModularGasTurbine,
    compute_thermodynamic_dataset,
    solve_unit_commitment_dp,
    train_modular_ml_models,
)
from profile_data import default_profile, load_profile

st.set_page_config(page_title="GT Twin | Sprawność i harmonogram", layout="wide")
COLORS = ("#38bdf8", "#fb923c", "#a855f7", "#14b8a6")
plt.rcParams.update({
    "figure.facecolor": "#122638", "axes.facecolor": "#122638",
    "savefig.facecolor": "#122638", "text.color": "#e8eff8",
    "axes.labelcolor": "#c6d6e5", "axes.edgecolor": "#526779",
    "xtick.color": "#bacbd9", "ytick.color": "#bacbd9",
    "grid.color": "#6e8498", "legend.facecolor": "#173247",
    "legend.edgecolor": "#40576a",
})

st.markdown("""
<style>
  :root { --ink:#e8eff8; --muted:#a9bbcc; --line:#273d50; --surface:#122638; --accent:#52c9e8; }
  [data-testid="stAppViewContainer"] { background: radial-gradient(circle at 85% 0%, #17374b 0, #0b1827 42%, #091522 100%); }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stSidebar"] { background: #102437; border-right: 1px solid var(--line); }
  [data-testid="stMainBlockContainer"] { max-width: 1540px; padding-top: 2rem; padding-bottom: 4rem; }
  h1, h2, h3 { letter-spacing: -.025em; color: var(--ink); }
  h1 { font-size: clamp(2rem, 3vw, 3.2rem) !important; line-height: 1.08 !important; }
  p, label { line-height: 1.5; }
  [data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 1.05rem 1.15rem; min-height: 112px; }
  [data-testid="stMetricLabel"] { color: var(--muted); font-weight: 600; }
  [data-testid="stMetricValue"] { color: #f5fbff; font-variant-numeric: tabular-nums; }
  [data-testid="stExpander"] { background: rgba(18,38,56,.82); border: 1px solid var(--line); border-radius: 14px; }
  [data-testid="stTabs"] button[aria-selected="true"] { color: var(--accent); border-bottom-color: var(--accent); }
  [data-testid="stButton"] button[kind="primary"] { background: #42c8e8; color: #082033; font-weight: 750; border: 0; min-height: 3rem; }
  [data-testid="stButton"] button[kind="primary"]:hover { background: #7cdef3; }
  [data-testid="stButton"] button[kind="primary"]:focus-visible { outline: 3px solid #fff; outline-offset: 3px; }
  .eyebrow { color: #73d5e9; font-size: .75rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .45rem; }
  .hero-sub { color: #adc1d2; font-size: 1rem; max-width: 860px; margin: .55rem 0 1.8rem; }
  .section-note { color: #a9bbcc; font-size: .87rem; margin: -.25rem 0 1rem; }
  .step { display: inline-block; color: #092133; background: #67d2e8; border-radius: 999px; padding: .16rem .56rem; font-weight: 800; font-size: .73rem; margin-right: .4rem; }
  @media (max-width: 800px) { [data-testid="stMainBlockContainer"] { padding: 1rem .75rem 3rem; } [data-testid="stMetric"] { min-height: 95px; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Trenuję trzy moduły na danych turbiny referencyjnej…")
def get_models():
    path = Path(__file__).with_name("df_tags_anonymized.csv")
    df = compute_thermodynamic_dataset(str(path))
    if len(df) < 100:
        raise ValueError("Za mało poprawnych próbek do treningu modelu")
    return train_modular_ml_models(df), (float(df["comp_inlet_temp"].min()), float(df["comp_inlet_temp"].max())), len(df)


def default_fleet_table() -> pd.DataFrame:
    return pd.DataFrame([
        ["T1 · referencyjna", 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 1360, 25000, 1, "ON"],
        ["T2 · po przeglądzie", 0.2, -0.5, 0.0, 0.6, 0.9, 0.6, 1370, 25000, 1, "ON"],
        ["T3 · wyeksploatowana", -0.6, -0.7, -0.4, 0.1, 0.5, -0.2, 1335, 28000, 1, "OFF"],
        ["T4 · częściowe obciążenie", -0.2, 0.6, 0.8, 0.5, 0.1, -0.7, 1350, 24000, 1, "OFF"],
    ], columns=["Nazwa", "Offset_pp", "Δ80_pp", "Δ100_pp", "Δ120_pp", "Δ140_pp", "Δ160_pp", "TIT_max_C", "Rozruch_PLN", "Czas_rozruchu_h", "Stan_start"])


def build_fleet(table: pd.DataFrame, models):
    comp, comb, turb, defaults = models
    fleet = []
    for _, row in table.iterrows():
        delta = tuple(float(row[c]) for c in ("Δ80_pp", "Δ100_pp", "Δ120_pp", "Δ140_pp", "Δ160_pp"))
        if not np.isfinite(delta).all() or max(map(abs, delta)) > 8:
            raise ValueError("Korekty krzywych muszą być skończone i mieścić się w ±8 p.p.")
        if str(row["Stan_start"]).upper() not in ("ON", "OFF"):
            raise ValueError("Stan_start musi być ON albo OFF")
        fleet.append(TrainedModularGasTurbine(
            name=str(row["Nazwa"]), p_min=80, p_max=160,
            comp_models=comp, comb_models=comb, turb_models=turb, defaults=defaults,
            eff_offset_pct=float(row["Offset_pp"]), curve_delta_pct=delta,
            tit_max_C=float(row["TIT_max_C"]), startup_cost=float(row["Rozruch_PLN"]),
            startup_time=int(row["Czas_rozruchu_h"]), init_state=str(row["Stan_start"]).upper(),
        ))
    return fleet


def plot_curves(fleet, temperature):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    grid = np.linspace(80, 160, 81)
    for i, gt in enumerate(fleet):
        lut = gt._get_curve_lut(temperature, 1.013)
        ax.plot(grid, lut["eta_net_pct"], lw=2.5, color=COLORS[i], label=gt.name)
        if i == 0:
            ax.plot(grid, lut["eta_reference_pct"], color="#e7f2fa", alpha=.7, ls="--", label="Model referencyjny ML")
        invalid = lut["TIT_C"] > gt.tit_max_C
        if invalid.any():
            ax.scatter(grid[invalid], lut["eta_net_pct"][invalid], s=10, color=COLORS[i], marker="x")
    ax.set(xlabel="Moc netto [MW]", ylabel="Sprawność netto [%]", title=f"Krzywe sprawności przy Tₐₘᵦ = {temperature:.1f} °C")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout()
    return fig


def plot_dispatch(df, fleet):
    x = np.arange(len(df))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    bottom = np.zeros(len(df))
    for i, gt in enumerate(fleet):
        values = df[f"T{i+1}_MW"].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, color=COLORS[i], label=gt.name)
        bottom += values
    ax.plot(x, df["Zapotrz_MW"], color="#e7f2fa", ls="--", lw=1.6, label="Zapotrzebowanie")
    ax.set_ylabel("Moc [MW]")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=.2)
    for i, gt in enumerate(fleet):
        eta = df[f"T{i+1}_eta_pct"].replace(0, np.nan)
        ax2.plot(x, eta, marker=".", lw=1.5, color=COLORS[i], label=gt.name)
    ax2.set(ylabel="Sprawność [%]", xlabel="Godzina")
    ax2.grid(alpha=.2)
    ax2.set_xticks(x[::max(1, len(x)//12)])
    ax2.set_xticklabels(df["Godzina"].iloc[::max(1, len(x)//12)], rotation=45)
    fig.tight_layout()
    return fig


def plot_component_efficiencies(fleet, temperature):
    lut = fleet[0]._get_curve_lut(temperature, 1.013)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(lut["p_grid"], lut["eta_is_c_pct"], lw=2, label="Sprężarka · sprawność izentropowa")
    ax.plot(lut["p_grid"], lut["eta_is_t_pct"], lw=2, label="Turbina · sprawność izentropowa")
    ax.set(xlabel="Moc netto [MW]", ylabel="Sprawność izentropowa [%]",
           title="Sprawności podzespołów modelu referencyjnego")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    return fig


def plot_efficiency_map(df, fleet):
    values = np.array([df[f"T{i+1}_eta_pct"].replace(0, np.nan).to_numpy(dtype=float) for i in range(len(fleet))])
    fig, ax = plt.subplots(figsize=(11, 2.8))
    im = ax.imshow(values, aspect="auto", cmap="viridis", vmin=20, vmax=42)
    ax.set_yticks(range(len(fleet)), [f"T{i+1}" for i in range(len(fleet))])
    ax.set_xticks(range(len(df)), df["Godzina"], rotation=60, fontsize=7)
    ax.set_title("Mapa sprawności w zaplanowanych punktach pracy; puste pola oznaczają postój")
    fig.colorbar(im, ax=ax, label="Sprawność netto [%]")
    fig.tight_layout()
    return fig


def sync_temperature_offset(source_key):
    value = st.session_state[source_key]
    st.session_state["temperature_offset"] = value
    for key in TEMPERATURE_SLIDER_KEYS:
        st.session_state[key] = value


def temperature_slider(key, bounds):
    if bounds[0] == bounds[1]:
        st.caption("Temperatury profilu osiągają dopuszczalne granice −40…60 °C; przesunięcie nie jest dostępne.")
        return
    st.slider(
        "Przesunięcie temperatury profilu [°C]",
        min_value=bounds[0], max_value=bounds[1], step=0.5,
        key=key, on_change=sync_temperature_offset, args=(key,),
        help="Dodaje tę samą wartość do temperatury w każdej godzinie i przelicza harmonogram.",
    )
    st.caption("0 °C oznacza temperatury z wczytanego CSV. Zmiana przelicza harmonogram i wszystkie wyniki.")


def solve_profile(fleet, profile, min_up, min_down, train_temp_range):
    result = solve_unit_commitment_dp(
        fleet, profile["Zapotrz_MW"].to_numpy(), profile["Cena_PLN_MWh"].to_numpy(),
        profile["T_amb_C"].to_numpy(), min_up=min_up, min_down=min_down,
    )
    result["Godzina"] = profile["Godzina"].astype(str).to_numpy()
    outside = ~result["T_amb_C"].between(*train_temp_range)
    result.insert(2, "Zakres_treningowy", np.where(outside, "Poza zakresem", "W zakresie"))
    return result


def summarize_result(result, fleet):
    fuel_energy = 0.0
    for i in range(len(fleet)):
        power = result[f"T{i+1}_MW"].to_numpy(dtype=float)
        eta = result[f"T{i+1}_eta_pct"].to_numpy(dtype=float)
        fuel_energy += np.divide(power, eta / 100, out=np.zeros_like(power), where=eta > 0).sum()
    return {
        "Sprawność floty [%]": 100 * result["Suma_MW"].sum() / fuel_energy if fuel_energy > 0 else 0,
        "Koszt [PLN]": result["Koszt_razem_PLN"].sum(),
        "Energia [MWh]": result["Suma_MW"].sum(),
        "Niedobór [MWh]": result["Deficyt_MW"].sum(),
        "Godziny poza treningiem": (result["Zakres_treningowy"] == "Poza zakresem").sum(),
    }


TEMPERATURE_SLIDER_KEYS = tuple(f"temperature_offset_tab_{i}" for i in range(4))


st.markdown('<div class="eyebrow">GT TWIN / ANALIZA DOBOWA</div>', unsafe_allow_html=True)
st.title("Sprawność i harmonogram turbin")
st.markdown('<div class="hero-sub">Porównaj krzywe czterech jednostek, ustaw profil pracy i sprawdź wynik optymalizacji w jednym widoku.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Konfiguracja analizy")
    st.caption("1. Wczytaj profil · 2. Ustaw ograniczenia · 3. Dopasuj krzywe w głównym widoku")
    uploaded = st.file_uploader("Profil godzinowy CSV", type="csv", help="Wymagane kolumny: Godzina, Zapotrz_MW, Cena_PLN_MWh, T_amb_C")
    try:
        profile = load_profile(uploaded) if uploaded else default_profile()
    except Exception as exc:
        st.error(f"Nieprawidłowy profil: {exc}")
        st.stop()
    st.download_button("Pobierz szablon CSV", Path(__file__).with_name("profil_dobowy_przyklad.csv").read_bytes(), "profil_dobowy_przyklad.csv", "text/csv", width="stretch")
    st.caption(f"Aktywny profil: **{'własny plik' if uploaded else 'scenariusz przykładowy'}** · {len(profile)} godzin")
    with st.expander("O danych przykładowych"):
        st.caption("Cena 412,11 PLN/MWh to średnia RDNg TGE z listopada 2026, bez przeliczenia HHV/LHV. Koszt jest poglądowy. Popyt i temperatura są scenariuszem; temperatura oscyluje wokół wrześniowej normy Okęcia.")
    st.divider()
    st.markdown("#### Ograniczenia pracy")
    min_up = st.number_input("Minimalny czas pracy [h]", 1, 12, 4)
    min_down = st.number_input("Minimalny czas postoju [h]", 1, 12, 4)

min_temperature = float(profile["T_amb_C"].min())
max_temperature = float(profile["T_amb_C"].max())
offset_bounds = (
    float(max(-20.0, np.ceil((-40.0 - min_temperature) * 2) / 2)),
    float(min(20.0, np.floor((60.0 - max_temperature) * 2) / 2)),
)
temperature_offset = float(np.clip(st.session_state.get("temperature_offset", 0.0), *offset_bounds))
st.session_state["temperature_offset"] = temperature_offset
for slider_key in TEMPERATURE_SLIDER_KEYS:
    st.session_state[slider_key] = temperature_offset
analysis_profile = profile.copy()
analysis_profile["T_amb_C"] += temperature_offset

with st.expander("Profil wejściowy · podgląd 24 h", expanded=False):
    st.caption("Temperatury uwzględniają przesunięcie wybrane w zakładkach.")
    st.dataframe(analysis_profile, width="stretch", hide_index=True)

st.markdown("### Krzywe floty")
st.markdown('<div class="section-note">Edytuj pięć punktów korekty sprawności każdej turbiny. Δ i offset są podane w punktach procentowych. T1 opiera się na pomiarach; T2–T4 to scenariusze.</div>', unsafe_allow_html=True)
table = st.data_editor(
    default_fleet_table(), num_rows="fixed", width="stretch", hide_index=True,
    column_config={
        "Nazwa": st.column_config.TextColumn("Jednostka", help="Nazwa pokazywana na wykresach"),
        "Offset_pp": st.column_config.NumberColumn("Offset [p.p.]", help="Jednolite przesunięcie krzywej sprawności", format="%.1f"),
        **{f"Δ{mw}_pp": st.column_config.NumberColumn(f"Δ {mw} MW", help=f"Korekta sprawności przy {mw} MW [p.p.]", format="%.1f") for mw in (80, 100, 120, 140, 160)},
        "TIT_max_C": st.column_config.NumberColumn("TIT max [°C]", help="Maksymalna temperatura przed turbiną"),
        "Rozruch_PLN": st.column_config.NumberColumn("Rozruch [PLN]"),
        "Czas_rozruchu_h": st.column_config.NumberColumn("Czas rozruchu [h]"),
        "Stan_start": st.column_config.SelectboxColumn("Stan 00:00", options=["ON", "OFF"]),
    }, key="fleet_editor")
run = st.button("Oblicz harmonogram", type="primary", width="stretch")
current_inputs = (analysis_profile.to_csv(index=False), table.to_csv(index=False), int(min_up), int(min_down))
base_inputs = (profile.to_csv(index=False), table.to_csv(index=False), int(min_up), int(min_down))

if run or "calculation" not in st.session_state or "base_calculation" not in st.session_state or temperature_offset != st.session_state.get("calculation_temperature_offset"):
    try:
        with st.spinner("Trening modelu i optymalizacja…"):
            if run or st.session_state.get("base_signature") != base_inputs:
                models, train_temp_range, sample_count = get_models()
                fleet = build_fleet(table, models)
                base_result = solve_profile(fleet, profile, int(min_up), int(min_down), train_temp_range)
                st.session_state["base_calculation"] = (base_result, fleet, train_temp_range, sample_count)
                st.session_state["base_signature"] = base_inputs
            else:
                base_result, fleet, train_temp_range, sample_count = st.session_state["base_calculation"]
            result = (
                base_result.copy()
                if temperature_offset == 0
                else solve_profile(fleet, analysis_profile, int(min_up), int(min_down), train_temp_range)
            )
            st.session_state["calculation"] = (result, fleet, analysis_profile.copy(), train_temp_range, sample_count)
            st.session_state["calculation_signature"] = current_inputs
            st.session_state["calculation_temperature_offset"] = temperature_offset
    except Exception as exc:
        st.error(f"Obliczenia nie powiodły się: {exc}")
        st.stop()

result, fleet, used_profile, train_temp_range, sample_count = st.session_state["calculation"]
base_result = st.session_state["base_calculation"][0]
if current_inputs != st.session_state.get("calculation_signature", current_inputs):
    st.info("Zmieniono parametry wejściowe. Kliknij „Oblicz harmonogram”, aby odświeżyć wyniki poniżej.", icon="ℹ️")
outside_hours = result.loc[result["Zakres_treningowy"] == "Poza zakresem", "Godzina"].tolist()
if outside_hours:
    shown_hours = ", ".join(outside_hours[:12]) + ("…" if len(outside_hours) > 12 else "")
    st.warning(
        f"{len(outside_hours)} z {len(result)} godzin poza zakresem temperatur treningowych "
        f"({train_temp_range[0]:.1f}–{train_temp_range[1]:.1f} °C): {shown_hours}. "
        "Predykcje dla tych godzin są orientacyjne; godziny oznaczono też w tabeli i eksporcie."
    )

summary = summarize_result(result, fleet)
st.markdown("### Wynik optymalizacji")
st.markdown('<div class="section-note">Podsumowanie dla aktywnego profilu godzinowego. Koszt obejmuje paliwo i rozruchy.</div>', unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Sprawność floty", f"{summary['Sprawność floty [%]']:.2f} %")
k2.metric("Koszt paliwa i rozruchów", f"{result['Koszt_razem_PLN'].sum():,.0f} PLN")
k3.metric("Energia elektryczna", f"{result['Suma_MW'].sum():,.0f} MWh")
k4.metric("Niedobór mocy", f"{result['Deficyt_MW'].sum():,.0f} MWh")

curves_tab, overview_tab, components_tab, data_tab = st.tabs([
    "Krzywe sprawności", "Przegląd doby", "Podzespoły", "Dane i eksport"
])
with overview_tab:
    temperature_slider(TEMPERATURE_SLIDER_KEYS[1], offset_bounds)
    st.markdown("#### Porównanie z profilem wejściowym")
    st.caption("Scenariusz bazowy używa temperatur z CSV. Oba harmonogramy mają tę samą flotę, popyt, ceny i ograniczenia pracy.")
    base_summary = summarize_result(base_result, fleet)
    comparison_summary = pd.DataFrame([
        {"Wskaźnik": label, "Bazowy": base_summary[label], "Aktualny": summary[label], "Różnica": summary[label] - base_summary[label]}
        for label in summary
    ])
    st.dataframe(comparison_summary, width="stretch", hide_index=True)
    if temperature_offset == 0:
        st.caption("Przesunięcie wynosi 0 °C, więc oba scenariusze są identyczne.")
    else:
        statuses = lambda df: df[[f"T{i+1}_Stan" for i in range(len(fleet))]].astype(str).agg(" / ".join, axis=1)
        hourly_comparison = pd.DataFrame({
            "Godzina": result["Godzina"],
            "Temp. bazowa [°C]": base_result["T_amb_C"],
            "Temp. aktualna [°C]": result["T_amb_C"],
            "Bazowy stan T1–T4": statuses(base_result),
            "Aktualny stan T1–T4": statuses(result),
            "Moc bazowa [MW]": base_result["Suma_MW"],
            "Moc aktualna [MW]": result["Suma_MW"],
            "Różnica kosztu [PLN]": result["Koszt_razem_PLN"] - base_result["Koszt_razem_PLN"],
        })
        with st.expander("Porównaj harmonogram godzina po godzinie"):
            st.dataframe(hourly_comparison, width="stretch", hide_index=True)
    st.markdown("#### Produkcja i sprawność w czasie")
    st.caption("Kolorowe słupki pokazują moc jednostek; linia przerywana oznacza zapotrzebowanie. Dolny wykres pokazuje sprawność pracujących jednostek.")
    fig = plot_dispatch(result, fleet)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown("#### Mapa punktów pracy")
    st.caption("Kolor odpowiada sprawności netto w danej godzinie. Puste pole oznacza jednostkę wyłączoną lub w rozruchu.")
    fig = plot_efficiency_map(result, fleet)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
with curves_tab:
    temperature_slider(TEMPERATURE_SLIDER_KEYS[0], offset_bounds)
    st.markdown("#### Porównanie sprawności netto")
    st.caption("Linia przerywana to model referencyjny. Znaczniki × pokazują punkty przekraczające limit temperatury przed turbiną (TIT); optymalizator nie powinien ich wybierać.")
    temperature = float(used_profile["T_amb_C"].mean())
    st.caption(f"Krzywe przy średniej temperaturze aktualnego profilu: {temperature:.1f} °C.")
    fig = plot_curves(fleet, temperature)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
with components_tab:
    temperature_slider(TEMPERATURE_SLIDER_KEYS[2], offset_bounds)
    st.markdown("#### Sprawności sprężarki i turbiny")
    reference_temperature = float(used_profile["T_amb_C"].mean())
    st.caption(f"Podzespoły turbiny referencyjnej przy średniej temperaturze profilu ({reference_temperature:.1f} °C). Korekty T2–T4 dotyczą sprawności netto floty.")
    fig = plot_component_efficiencies(fleet, reference_temperature)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
with data_tab:
    temperature_slider(TEMPERATURE_SLIDER_KEYS[3], offset_bounds)
    st.markdown("#### Wyniki godzinowe")
    st.dataframe(result, width="stretch", hide_index=True)
    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Pobierz wyniki CSV", csv, "wyniki_modelu_modulowego.csv", "text/csv")
    st.caption(f"Trening: {sample_count} poprawnych próbek. T2 = wyjście sprężarki; TIT = wyjście komory; T4 = wyjście turbiny. Parametry T2/TIT/T4 są wskaźnikami modelu, a nie odrębnymi pomiarami każdej jednostki.")
