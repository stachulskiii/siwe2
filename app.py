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
            ax.plot(grid, lut["eta_reference_pct"], color="black", alpha=.55, ls="--", label="Model referencyjny ML")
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
    ax.plot(x, df["Zapotrz_MW"], "k--", lw=1.6, label="Zapotrzebowanie")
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


st.title("Sprawność turbin gazowych i harmonogram pracy")
st.caption("Sprężarka → komora spalania → turbina · model ML turbiny referencyjnej + edytowalne korekty floty")

with st.sidebar:
    st.header("Profil dobowy")
    uploaded = st.file_uploader("CSV: Godzina, Zapotrz_MW, Cena_PLN_MWh, T_amb_C", type="csv")
    try:
        profile = load_profile(uploaded) if uploaded else default_profile()
    except Exception as exc:
        st.error(f"Nieprawidłowy profil: {exc}")
        st.stop()
    st.download_button("Pobierz przykładowy profil", Path(__file__).with_name("profil_dobowy_przyklad.csv").read_bytes(), "profil_dobowy_przyklad.csv", "text/csv")
    st.caption("Przykład: 412,11 PLN/MWh to średnia RDNg TGE z listopada 2026, bez przeliczenia HHV/LHV. Koszt jest poglądowy. Popyt i temperatura są scenariuszem; temperatura oscyluje wokół wrześniowej normy Okęcia.")
    min_up = st.number_input("Minimalny czas pracy [h]", 1, 12, 4)
    min_down = st.number_input("Minimalny czas postoju [h]", 1, 12, 4)
    run = st.button("Oblicz harmonogram", type="primary", width="stretch")

st.subheader("Dane wejściowe")
st.dataframe(profile, width="stretch", hide_index=True)
st.subheader("Kształt krzywych czterech turbin")
st.caption("Wartości Δ oznaczają korektę w punktach procentowych względem modelu ML. Dane pomiarowe dotyczą tylko T1; T2–T4 są scenariuszami.")
table = st.data_editor(default_fleet_table(), num_rows="fixed", width="stretch", hide_index=True,
                       column_config={"Stan_start": st.column_config.SelectboxColumn(options=["ON", "OFF"])}, key="fleet_editor")

if run or "calculation" not in st.session_state:
    try:
        with st.spinner("Trening modelu i optymalizacja…"):
            models, train_temp_range, sample_count = get_models()
            fleet = build_fleet(table, models)
            result = solve_unit_commitment_dp(
                fleet, profile["Zapotrz_MW"].to_numpy(), profile["Cena_PLN_MWh"].to_numpy(),
                profile["T_amb_C"].to_numpy(), min_up=int(min_up), min_down=int(min_down),
            )
            result["Godzina"] = profile["Godzina"].astype(str).to_numpy()
            st.session_state["calculation"] = (result, fleet, profile.copy(), train_temp_range, sample_count)
    except Exception as exc:
        st.error(f"Obliczenia nie powiodły się: {exc}")
        st.stop()

result, fleet, used_profile, train_temp_range, sample_count = st.session_state["calculation"]
if not run:
    st.caption("Po zmianie danych lub parametrów kliknij „Oblicz harmonogram”, aby odświeżyć wyniki.")
if used_profile["T_amb_C"].min() < train_temp_range[0] or used_profile["T_amb_C"].max() > train_temp_range[1]:
    st.warning(f"Temperatura scenariusza wychodzi poza zakres treningowy ({train_temp_range[0]:.1f}–{train_temp_range[1]:.1f} °C). Predykcje w tym obszarze są orientacyjne.")

fuel_energy = 0.0
for i in range(len(fleet)):
    power = result[f"T{i+1}_MW"].to_numpy(dtype=float)
    eta = result[f"T{i+1}_eta_pct"].to_numpy(dtype=float)
    fuel_energy += np.divide(power, eta / 100, out=np.zeros_like(power), where=eta > 0).sum()
fleet_eff = 100 * result["Suma_MW"].sum() / fuel_energy if fuel_energy > 0 else 0
k1, k2, k3, k4 = st.columns(4)
k1.metric("Sprawność floty", f"{fleet_eff:.2f} %")
k2.metric("Koszt paliwa i rozruchów", f"{result['Koszt_razem_PLN'].sum():,.0f} PLN")
k3.metric("Energia elektryczna", f"{result['Suma_MW'].sum():,.0f} MWh")
k4.metric("Niedobór mocy", f"{result['Deficyt_MW'].sum():,.0f} MWh")

st.subheader("Krzywe i punkty pracy")
temperature = st.slider("Temperatura do porównania krzywych [°C]", -20.0, 40.0, float(np.clip(used_profile["T_amb_C"].mean(), -20, 40)), 0.5)
fig = plot_curves(fleet, temperature)
st.pyplot(fig, width="stretch")
plt.close(fig)
fig = plot_component_efficiencies(fleet, temperature)
st.pyplot(fig, width="stretch")
plt.close(fig)
fig = plot_dispatch(result, fleet)
st.pyplot(fig, width="stretch")
plt.close(fig)
fig = plot_efficiency_map(result, fleet)
st.pyplot(fig, width="stretch")
plt.close(fig)

with st.expander("Wyniki godzinowe i parametry modułów"):
    st.dataframe(result, width="stretch", hide_index=True)
    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Pobierz wyniki CSV", csv, "wyniki_modelu_modulowego.csv", "text/csv")
    st.caption(f"Trening: {sample_count} poprawnych próbek. T2 = wyjście sprężarki; TIT = wyjście komory; T4 = wyjście turbiny. Parametry T2/TIT/T4 są wskaźnikami modelu, a nie odrębnymi pomiarami każdej jednostki.")
