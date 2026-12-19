# Model modułowy turbiny gazowej — źródło: model2_szczegolowy.ipynb
import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

plt.rcParams["figure.figsize"] = (13, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


class PolynomialRidgeRegressor:
    """Lekki regresor wielomianowy bez zależności od bibliotek OpenMP."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def _design(self, values):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.center_):
            raise ValueError("Niepoprawny wymiar cech modelu")
        x = np.clip((x - self.center_) / self.scale_, -3.0, 3.0)
        columns = [np.ones(len(x))]
        for power in (1, 2, 3):
            columns.extend(x[:, j] ** power for j in range(x.shape[1]))
        columns.extend(x[:, i] * x[:, j]
                       for i in range(x.shape[1]) for j in range(i + 1, x.shape[1]))
        return np.column_stack(columns)

    def fit(self, features, target):
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Dane treningowe zawierają NaN lub nieskończoność")
        self.center_ = np.median(x, axis=0)
        self.scale_ = np.std(x, axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        self.target_center_ = float(np.mean(y))
        self.target_scale_ = max(float(np.std(y)), 1e-9)
        self.target_min_ = float(np.min(y))
        self.target_max_ = float(np.max(y))
        design = self._design(x)
        regularizer = np.eye(design.shape[1]) * self.alpha
        regularizer[0, 0] = 0.0
        self.coef_ = np.linalg.solve(
            design.T @ design + regularizer,
            design.T @ ((y - self.target_center_) / self.target_scale_),
        )
        return self

    def predict(self, features):
        values = self._design(features) @ self.coef_
        return np.clip(values * self.target_scale_ + self.target_center_,
                       self.target_min_, self.target_max_)


def r2_score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    denominator = np.sum((actual - np.mean(actual)) ** 2)
    return float(1 - np.sum((actual - predicted) ** 2) / denominator) if denominator > 0 else float("nan")


def mean_absolute_error(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))

# Stałe termodynamiczne (powietrze i spaliny)
CP_AIR, KAPPA_AIR = 1.005, 1.40   # kJ/(kg*K), [-]
CP_EXH, KAPPA_EXH = 1.150, 1.33   # kJ/(kg*K), [-]
ETA_MECH = 0.985                  # sprawność mechaniczna wału [-]
DP_CC_REL = 0.035                 # względna strata ciśnienia w komorze spalania [-]

# Składniki paliwa gazowego: (masa molowa [kg/kmol], atomy C, atomy H, LHV [MJ/kmol])
GAS_SPECIES = {
    "CO2":     (44.010, 1, 0,    0.0),
    "N2":      (28.013, 0, 0,    0.0),
    "CH4":     (16.043, 1, 4,  802.6),
    "C2H6":    (30.070, 2, 6, 1428.6),
    "C3H8":    (44.097, 3, 8, 2043.1),
    "n-C4H10": (58.120, 4, 10, 2657.3),
    "i-C4H10": (58.120, 4, 10, 2648.2),
    "n-C5H12": (72.150, 5, 12, 3272.1),
    "i-C5H12": (72.150, 5, 12, 3265.3),
}


def compute_thermodynamic_dataset(csv_path: str = "df_tags_anonymized.csv") -> pd.DataFrame:
    """
    Wczytuje surowe dane pomiarowe z CSV, filtruje stany ustalone i wyznacza
    parametry fizyczne dla:
      1) Sprężarki (pi_c, eta_is_c, m_air_kg_s, P_comp_MW)
      2) Komory spalania (p3_bar, LHV_MJ_kg, Q_fuel_MW, TIT_C)
      3) Turbiny / Ekspandera (pi_t, P_turb_MW, eta_is_t, eta_net_gt_pct)
    """
    df = pd.read_csv(csv_path)
    df["Date Time"] = pd.to_datetime(df["Date Time"])
    df = df.sort_values("Date Time").reset_index(drop=True)

    # 1. Filtracja stanów ustalonych (odrzucenie rozruchów, postojów i gwałtownych ramp)
    df["dP_dt"] = df["gt_net_shaft_power_MW"].diff().abs().fillna(0.0)
    df = df[
        (df["gt_net_shaft_power_MW"] > 40.0)
        & (df["Fuel_flow_t_per_h"] > 5.0)
        & (df["dP_dt"] < 3.0)
    ].copy()

    # 2. Ujednolicenie jednostek ciśnień na [bar(abs)] oraz temperatur na [K]
    df["p1_bar"] = df["comp_inlet_pressure"] * 101325.0 / 760.0 / 1e5
    df["p2_bar"] = df["comp_outlet_pressure"]
    df["p4_bar"] = df["p1_bar"] + df["gt_exhaust_gas_pressure_mmh2o"] * 9.80665e-5

    df["T1_K"] = df["comp_inlet_temp"] + 273.15
    df["T2_K"] = df["comp_outlet_temp"] + 273.15
    df["T4_K"] = df["gt_exhaust_gas_temp_degC"] + 273.15

    # --- MODUŁ 1: SPRĘŻARKA ---
    df["pi_c"] = df["p2_bar"] / df["p1_bar"]
    T2s_K = df["T1_K"] * (df["pi_c"] ** ((KAPPA_AIR - 1.0) / KAPPA_AIR))
    df["eta_is_c"] = (T2s_K - df["T1_K"]) / (df["T2_K"] - df["T1_K"])

    # --- STECHIOMETRIA SPALANIA (wyznaczenie LHV, lambda oraz strumienia powietrza) ---
    species_cols = list(GAS_SPECIES.keys())
    # Skład w CSV jest podany w [% mol], więc normalizujemy do ułamków molowych [0..1]
    y = df[species_cols].div(df[species_cols].sum(axis=1), axis=0)

    M_fuel = sum(y[c] * GAS_SPECIES[c][0] for c in species_cols)
    n_C = sum(y[c] * GAS_SPECIES[c][1] for c in species_cols)
    n_H = sum(y[c] * GAS_SPECIES[c][2] for c in species_cols)
    LHV_mol = sum(y[c] * GAS_SPECIES[c][3] for c in species_cols)

    df["M_fuel"] = M_fuel
    df["LHV_MJ_kg"] = LHV_mol / M_fuel

    # Stechiometryczne O2 [kmol/kmol paliwa] oraz suche spaliny przy lambda = 1
    O2_min = n_C + n_H / 4.0
    V_dry_min = y["CO2"] + n_C + 3.7619 * O2_min
    o2_dry = (df["o2_stack"] / 100.0).clip(0.01, 0.205)

    # Współczynnik nadmiaru powietrza lambda z pomiaru o2_stack (na sucho)
    df["lambda_air"] = 1.0 + (o2_dry * V_dry_min) / (O2_min * (1.0 - 4.7619 * o2_dry))

    # Strumienie masy [kg/s] oraz moc sprężarki [MW]
    df["m_fuel_kg_s"] = df["Fuel_flow_t_per_h"] * 1000.0 / 3600.0
    L_min_kg = (4.7619 * O2_min * 28.964) / M_fuel
    df["m_air_kg_s"] = df["m_fuel_kg_s"] * L_min_kg * df["lambda_air"]
    df["m_exh_kg_s"] = df["m_air_kg_s"] + df["m_fuel_kg_s"]
    df["P_comp_MW"] = (df["m_air_kg_s"] * CP_AIR * (df["T2_K"] - df["T1_K"])) / 1000.0

    # --- MODUŁ 2: KOMORA SPALANIA (wirtualny czujnik TIT) ---
    df["p3_bar"] = df["p2_bar"] * (1.0 - DP_CC_REL)
    df["Q_fuel_MW"] = df["m_fuel_kg_s"] * df["LHV_MJ_kg"]
    T3_K = (
        df["m_air_kg_s"] * CP_AIR * df["T2_K"] + 0.995 * df["Q_fuel_MW"] * 1000.0
    ) / (df["m_exh_kg_s"] * CP_EXH)
    df["TIT_C"] = T3_K - 273.15

    # --- MODUŁ 3: TURBINA / EKSPANDER ---
    df["pi_t"] = df["p3_bar"] / df["p4_bar"]
    df["P_turb_MW"] = (df["gt_net_shaft_power_MW"] / ETA_MECH) + df["P_comp_MW"]
    T4s_K = T3_K * (df["pi_t"] ** (-(KAPPA_EXH - 1.0) / KAPPA_EXH))
    df["eta_is_t"] = (T3_K - df["T4_K"]) / (T3_K - T4s_K)
    df["eta_net_gt_pct"] = (df["gt_net_shaft_power_MW"] / df["Q_fuel_MW"]) * 100.0

    # Odrzucenie ewentualnych anomalii pomiarowych
    valid_mask = (
        df["eta_is_c"].between(0.70, 0.95)
        & df["eta_is_t"].between(0.65, 0.95)
        & df["TIT_C"].between(800.0, 1500.0)
        & df["eta_net_gt_pct"].between(15.0, 45.0)
    )
    return df[valid_mask].reset_index(drop=True)




class TrainedModularGasTurbine:
    """
    Zoptymalizowany cyfrowy bliźniak (3 kaskadowe podmodele ML: Sprężarka -> Komora -> Turbina)
    z wektoryzowaną predykcją batchową i szybką interpolacją 1D dla solvera ED.
    """

    def __init__(
        self,
        name: str,
        p_min: float,
        p_max: float,
        comp_models: dict,
        comb_models: dict,
        turb_models: dict,
        defaults: dict,
        eff_offset_pct: float = 0.0,
        curve_delta_pct: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0),
        tit_max_C: float = 1360.0,
        startup_cost: float = 25000.0,
        startup_time: int = 1,
        init_state: str = "OFF",
    ):
        self.name = name
        self.p_min = p_min
        self.p_max = p_max
        self.comp_models = comp_models
        self.comb_models = comb_models
        self.turb_models = turb_models
        self.defaults = defaults
        self.eff_offset_pct = eff_offset_pct
        if len(curve_delta_pct) != 5 or not np.isfinite(curve_delta_pct).all():
            raise ValueError("curve_delta_pct musi mieć 5 skończonych wartości")
        self.curve_delta_pct = tuple(float(x) for x in curve_delta_pct)
        self.tit_max_C = tit_max_C
        self.startup_cost = startup_cost
        self.startup_time = startup_time
        self.init_state = init_state
        self._lut_cache = {}  # pamięć podręczna krzywych dla (T_amb_C, p_amb_bar)

    def _get_curve_lut(self, T_amb_C: float, p_amb_bar: float) -> dict:
        """Oblicza wektorowo pełną krzywą pracy (81 punktów mocy) dla danych warunków otoczenia."""
        key = (round(T_amb_C, 3), round(p_amb_bar, 4))
        if key in self._lut_cache:
            return self._lut_cache[key]

        p_grid = np.linspace(self.p_min, self.p_max, 81)
        n = len(p_grid)

        # 1. Sprężarka (batch np.ndarray - zero narzutu pandas)
        X_c = np.column_stack([
            p_grid,
            np.full(n, T_amb_C),
            np.full(n, self.defaults["comp_inlet_humid"]),
            np.full(n, p_amb_bar),
        ])
        T2_C = self.comp_models["comp_outlet_temp"].predict(X_c)
        p2_bar = self.comp_models["p2_bar"].predict(X_c)
        eta_is_c = self.comp_models["eta_is_c"].predict(X_c)
        m_air = self.comp_models["m_air_kg_s"].predict(X_c)
        P_comp_MW = (m_air * CP_AIR * (T2_C - T_amb_C)) / 1000.0

        # 2. Komora spalania (batch)
        X_cc = np.column_stack([
            p_grid,
            T2_C,
            p2_bar,
            m_air,
            np.full(n, self.defaults["LHV_MJ_kg"]),
        ])
        fuel_flow_t_h = self.comb_models["Fuel_flow_t_per_h"].predict(X_cc)
        TIT_C = self.comb_models["TIT_C"].predict(X_cc)

        m_fuel = fuel_flow_t_h * 1000.0 / 3600.0
        m_exh = m_air + m_fuel
        p3_bar = p2_bar * (1.0 - DP_CC_REL)
        p4_bar = np.full(n, p_amb_bar + self.defaults["gt_exhaust_gas_pressure_mmh2o"] * 9.80665e-5)

        # 3. Turbina / Ekspander (batch)
        X_t = np.column_stack([
            TIT_C,
            p3_bar,
            p4_bar,
            m_exh,
            np.full(n, self.defaults["cooling_water_flow_t_h"]),
        ])
        T4_C = self.turb_models["gt_exhaust_gas_temp_degC"].predict(X_t)
        eta_is_t = self.turb_models["eta_is_t"].predict(X_t)
        # Model ML przewiduje sprawność referencyjną. Pięć węzłów korekty pozwala
        # nadać każdej jednostce własny kształt krzywej, bez trenowania na
        # nieistniejących pomiarach pozostałych turbin.
        eta_reference_pct = self.turb_models["eta_net_gt_pct"].predict(X_t)
        relative_load = (p_grid - self.p_min) / (self.p_max - self.p_min)
        delta = np.interp(relative_load, np.linspace(0, 1, 5), self.curve_delta_pct)
        eta_net_pct = np.clip(eta_reference_pct + self.eff_offset_pct + delta, 10.0, 45.0)
        Q_fuel_MW = p_grid / (eta_net_pct / 100.0)
        P_turb_MW = (p_grid / ETA_MECH) + P_comp_MW

        lut = {
            "p_grid": p_grid,
            "eta_reference_pct": eta_reference_pct,
            "eta_net_pct": eta_net_pct,
            "Q_fuel_MW": Q_fuel_MW,
            "m_fuel": m_fuel,
            "m_air": m_air,
            "T2_C": T2_C,
            "TIT_C": TIT_C,
            "T4_C": T4_C,
            "P_comp_MW": P_comp_MW,
            "P_turb_MW": P_turb_MW,
            "eta_is_c_pct": eta_is_c * 100.0,
            "eta_is_t_pct": eta_is_t * 100.0,
        }
        self._lut_cache[key] = lut
        return lut

    def simulate_operating_point(
        self, P_net_MW: float, T_amb_C: float = 15.0, p_amb_bar: float = 1.013
    ) -> dict:
        if P_net_MW <= 1e-6:
            return {
                "P_net_MW": 0.0, "eta_net_pct": 0.0, "eta_reference_pct": 0.0, "Q_fuel_MW": 0.0,
                "m_fuel": 0.0, "m_air": 0.0, "T2_C": T_amb_C, "TIT_C": T_amb_C,
                "T4_C": T_amb_C, "P_comp_MW": 0.0, "P_turb_MW": 0.0,
                "eta_is_c_pct": 0.0, "eta_is_t_pct": 0.0, "feasible": True,
            }

        lut = self._get_curve_lut(T_amb_C, p_amb_bar)
        pg = lut["p_grid"]
        tit = float(np.interp(P_net_MW, pg, lut["TIT_C"]))

        return {
            "P_net_MW": float(P_net_MW),
            "eta_net_pct": float(np.interp(P_net_MW, pg, lut["eta_net_pct"])),
            "eta_reference_pct": float(np.interp(P_net_MW, pg, lut["eta_reference_pct"])),
            "Q_fuel_MW": float(np.interp(P_net_MW, pg, lut["Q_fuel_MW"])),
            "m_fuel": float(np.interp(P_net_MW, pg, lut["m_fuel"])),
            "m_air": float(np.interp(P_net_MW, pg, lut["m_air"])),
            "T2_C": float(np.interp(P_net_MW, pg, lut["T2_C"])),
            "TIT_C": tit,
            "T4_C": float(np.interp(P_net_MW, pg, lut["T4_C"])),
            "P_comp_MW": float(np.interp(P_net_MW, pg, lut["P_comp_MW"])),
            "P_turb_MW": float(np.interp(P_net_MW, pg, lut["P_turb_MW"])),
            "eta_is_c_pct": float(np.interp(P_net_MW, pg, lut["eta_is_c_pct"])),
            "eta_is_t_pct": float(np.interp(P_net_MW, pg, lut["eta_is_t_pct"])),
            "feasible": (self.p_min - 1e-4 <= P_net_MW <= self.p_max + 1e-4) and (tit <= self.tit_max_C),
        }

    def hourly_fuel_cost(
        self, P_net_MW: float, gas_price_PLN_MWh: float, T_amb_C: float = 15.0, p_amb_bar: float = 1.013
    ) -> float:
        if P_net_MW <= 1e-6:
            return 0.0
        lut = self._get_curve_lut(T_amb_C, p_amb_bar)
        pg = lut["p_grid"]
        q_fuel = float(np.interp(P_net_MW, pg, lut["Q_fuel_MW"]))
        tit = float(np.interp(P_net_MW, pg, lut["TIT_C"]))

        cost = q_fuel * gas_price_PLN_MWh
        if tit > self.tit_max_C:
            excess_K = tit - self.tit_max_C
            cost += 1e5 * (excess_K ** 2)
        return cost

    def feasible_power_bounds(self, T_amb_C: float, p_amb_bar: float = 1.013) -> tuple[float, float] | None:
        lut = self._get_curve_lut(T_amb_C, p_amb_bar)
        feasible = lut["p_grid"][lut["TIT_C"] <= self.tit_max_C]
        if not len(feasible):
            return None
        return float(feasible[0]), float(feasible[-1])


def train_modular_ml_models(df_thermo: pd.DataFrame):
    """Trenuje osobne modele ML dla sprężarki, komory spalania i turbiny oraz wypisuje metryki R2/MAE."""
    # Pomiary minutowe są silnie skorelowane. Ostatnie 20% czasu pozostaje
    # całkowicie poza treningiem, dzięki czemu metryki nie korzystają z sąsiadów
    # czasowych tych samych punktów pracy.
    split = int(len(df_thermo) * 0.8)
    train_df, test_df = df_thermo.iloc[:split], df_thermo.iloc[split:]

    features_comp = ["gt_net_shaft_power_MW", "comp_inlet_temp", "comp_inlet_humid", "p1_bar"]
    targets_comp = ["comp_outlet_temp", "p2_bar", "eta_is_c", "m_air_kg_s"]

    features_comb = ["gt_net_shaft_power_MW", "comp_outlet_temp", "p2_bar", "m_air_kg_s", "LHV_MJ_kg"]
    targets_comb = ["Fuel_flow_t_per_h", "TIT_C"]

    features_turb = ["TIT_C", "p3_bar", "p4_bar", "m_exh_kg_s", "cooling_water_flow_t_h"]
    targets_turb = ["gt_exhaust_gas_temp_degC", "eta_is_t", "eta_net_gt_pct"]

    comp_models, comb_models, turb_models = {}, {}, {}

    print("=== WYNIKI WALIDACJI 3 PODMODELI ML (zbiór testowy 20%) ===")
    for group_name, feats, targets, store in [
        ("1. Sprężarka", features_comp, targets_comp, comp_models),
        ("2. Komora spalania", features_comb, targets_comb, comb_models),
        ("3. Turbina/Ekspander", features_turb, targets_turb, turb_models),
    ]:
        print(f"\n{group_name}:")
        for tgt in targets:
            model = PolynomialRidgeRegressor(alpha=0.1)
            model.fit(train_df[feats], train_df[tgt])
            preds = model.predict(test_df[feats])
            r2 = r2_score(test_df[tgt], preds)
            mae = mean_absolute_error(test_df[tgt], preds)
            store[tgt] = model
            print(f"  -> {tgt:26s} | R2 = {r2:.4f} | MAE = {mae:.4f}")

    # Walidacja kaskadowa End-to-End (wyjścia jednego modułu wchodzą do kolejnego)
    X_c_test = test_df[features_comp]
    t2_pred = comp_models["comp_outlet_temp"].predict(X_c_test)
    p2_pred = comp_models["p2_bar"].predict(X_c_test)
    m_air_pred = comp_models["m_air_kg_s"].predict(X_c_test)

    X_cc_test = pd.DataFrame({
        "gt_net_shaft_power_MW": test_df["gt_net_shaft_power_MW"].values,
        "comp_outlet_temp": t2_pred,
        "p2_bar": p2_pred,
        "m_air_kg_s": m_air_pred,
        "LHV_MJ_kg": test_df["LHV_MJ_kg"].values,
    })
    fuel_pred = comb_models["Fuel_flow_t_per_h"].predict(X_cc_test)
    tit_pred = comb_models["TIT_C"].predict(X_cc_test)

    X_t_test = pd.DataFrame({
        "TIT_C": tit_pred,
        "p3_bar": p2_pred * (1.0 - DP_CC_REL),
        "p4_bar": test_df["p4_bar"].values,
        "m_exh_kg_s": m_air_pred + (fuel_pred * 1000.0 / 3600.0),
        "cooling_water_flow_t_h": test_df["cooling_water_flow_t_h"].values,
    })
    eta_end2end = turb_models["eta_net_gt_pct"].predict(X_t_test)
    print(
        f"\n[Kaskada End-to-End -> eta_net_gt_pct] "
        f"R2 = {r2_score(test_df['eta_net_gt_pct'], eta_end2end):.4f} | "
        f"MAE = {mean_absolute_error(test_df['eta_net_gt_pct'], eta_end2end):.4f} p.p."
    )

    defaults = {
        "comp_inlet_humid": float(train_df["comp_inlet_humid"].median()),
        "LHV_MJ_kg": float(train_df["LHV_MJ_kg"].median()),
        "gt_exhaust_gas_pressure_mmh2o": float(train_df["gt_exhaust_gas_pressure_mmh2o"].median()),
        "cooling_water_flow_t_h": float(train_df["cooling_water_flow_t_h"].median()),
    }
    return comp_models, comb_models, turb_models, defaults




def optimize_active_turbines_ed(
    demand_MW: float,
    gas_price: float,
    active_turbines: list,
    T_amb_C: float = 15.0,
    p_amb_bar: float = 1.013,
) -> tuple[np.ndarray, float]:
    """
    Etap 1: Ciągły rozdział obciążeń (Economic Dispatch) dla ustalonego podzbioru aktywnych turbin.
    """
    k = len(active_turbines)
    if k == 0:
        return np.array([]), np.inf
    limits = [gt.feasible_power_bounds(T_amb_C, p_amb_bar) for gt in active_turbines]
    if any(limit is None for limit in limits):
        return np.zeros(k), np.inf
    if k == 1:
        p = float(np.clip(demand_MW, *limits[0]))
        cost = active_turbines[0].hourly_fuel_cost(p, gas_price, T_amb_C, p_amb_bar)
        return np.array([p]), cost

    p_mins = np.array([limit[0] for limit in limits])
    p_maxs = np.array([limit[1] for limit in limits])

    alpha = np.clip((demand_MW - p_mins.sum()) / max(1e-6, (p_maxs - p_mins).sum()), 0.0, 1.0)
    x0 = p_mins + alpha * (p_maxs - p_mins)

    def objective(powers):
        return sum(
            gt.hourly_fuel_cost(p, gas_price, T_amb_C, p_amb_bar)
            for gt, p in zip(active_turbines, powers)
        )

    bounds = limits
    constraints = [{"type": "eq", "fun": lambda p: np.sum(p) - demand_MW}]

    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-6, "maxiter": 100},
    )
    powers = res.x if res.success and abs(np.sum(res.x) - demand_MW) < 1e-3 else x0
    return powers, objective(powers)


def allowed_transitions(state: int, gt: TrainedModularGasTurbine, min_up: int, min_down: int) -> list[tuple[int, float]]:
    """
    Kodowanie stanów pojedynczej turbiny:
      s < 0        -> OFF (postój od |s| godzin, do -min_down)
      s >= 1000    -> START (krok rozruchu s - 1000 z startup_time; generacja 0 MW)
      1 <= s <1000 -> ON (praca od s godzin, do +min_up)
    """
    s_time = max(0, int(gt.startup_time))
    s_cost = max(0.0, float(gt.startup_cost))

    if state < 0:
        if state > -min_down:
            return [(state - 1, 0.0)]
        start_next = 1 if s_time == 0 else 1001
        return [(-min_down, 0.0), (start_next, s_cost)]
    elif state >= 1000:
        step = state - 1000
        if step < s_time:
            return [(state + 1, 0.0)]
        return [(1, 0.0)]
    else:
        if state < min_up:
            return [(state + 1, 0.0)]
        return [(min_up, 0.0), (-1, 0.0)]


def solve_unit_commitment_dp(
    fleet: list[TrainedModularGasTurbine],
    demand_profile: np.ndarray,
    price_profile: np.ndarray,
    temp_profile_C: np.ndarray,
    p_amb_bar: float = 1.013,
    min_up: int = 4,
    min_down: int = 4,
) -> pd.DataFrame:
    """
    Pełna optymalizacja 2-etapowa (ED + DP) z wykorzystaniem modułowego modelu turbiny.
    """
    T = len(demand_profile)
    N = len(fleet)
    total_masks = 1 << N
    DEFICIT_PENALTY = 1e7
    SURPLUS_PENALTY = 1e6

    # --- ETAP 1: Prekalkulacja ED dla wszystkich godzin i kombinacji turbin ---
    t0 = time.perf_counter()
    cache_ed = {}
    for t in range(T):
        d = float(demand_profile[t])
        pr = float(price_profile[t])
        Tamb = float(temp_profile_C[t])

        for mask in range(total_masks):
            active_idx = [i for i in range(N) if (mask >> i) & 1]
            powers = np.zeros(N)
            if not active_idx:
                cache_ed[(t, mask)] = {
                    "powers": powers,
                    "fuel_cost": 0.0,
                    "deficit": max(0.0, d),
                    "surplus": 0.0,
                }
                continue

            active_gts = [fleet[i] for i in active_idx]
            limits = [gt.feasible_power_bounds(Tamb, p_amb_bar) for gt in active_gts]
            if any(limit is None for limit in limits):
                cache_ed[(t, mask)] = {"powers": powers, "fuel_cost": 0.0, "deficit": d, "surplus": 0.0}
                continue
            min_cap = sum(limit[0] for limit in limits)
            max_cap = sum(limit[1] for limit in limits)

            if min_cap <= d <= max_cap:
                p_opt, f_cost = optimize_active_turbines_ed(d, pr, active_gts, Tamb, p_amb_bar)
                for idx, val in zip(active_idx, p_opt):
                    powers[idx] = val
                cache_ed[(t, mask)] = {"powers": powers, "fuel_cost": f_cost, "deficit": 0.0, "surplus": 0.0}
            elif d > max_cap:
                f_cost = 0.0
                for idx, limit in zip(active_idx, limits):
                    powers[idx] = limit[1]
                    f_cost += fleet[idx].hourly_fuel_cost(limit[1], pr, Tamb, p_amb_bar)
                cache_ed[(t, mask)] = {"powers": powers, "fuel_cost": f_cost, "deficit": d - max_cap, "surplus": 0.0}
            else:
                f_cost = 0.0
                for idx, limit in zip(active_idx, limits):
                    powers[idx] = limit[0]
                    f_cost += fleet[idx].hourly_fuel_cost(limit[0], pr, Tamb, p_amb_bar)
                cache_ed[(t, mask)] = {"powers": powers, "fuel_cost": f_cost, "deficit": 0.0, "surplus": min_cap - d}

    ed_time = time.perf_counter() - t0

    # --- ETAP 2: Programowanie Dynamiczne po stanach floty ---
    t1 = time.perf_counter()
    init_vec = tuple(min_up if gt.init_state == "ON" else -min_down for gt in fleet)
    dp = {init_vec: (0.0, None, 0.0)}
    history = []

    for h in range(T):
        next_dp = {}
        for prev_vec, (cum_cost, _, _) in dp.items():
            per_gt_opts = [
                allowed_transitions(prev_vec[i], fleet[i], min_up, min_down) for i in range(N)
            ]
            for combo in itertools.product(*per_gt_opts):
                next_vec = tuple(c[0] for c in combo)
                startup_cost_h = sum(c[1] for c in combo)
                mask = sum((1 << i) for i, ns in enumerate(next_vec) if 0 < ns < 1000)

                ev = cache_ed[(h, mask)]
                step_cost = (
                    startup_cost_h
                    + ev["fuel_cost"]
                    + ev["deficit"] * DEFICIT_PENALTY
                    + ev["surplus"] * SURPLUS_PENALTY
                )
                new_total = cum_cost + step_cost

                if next_vec not in next_dp or new_total < next_dp[next_vec][0]:
                    next_dp[next_vec] = (new_total, prev_vec, startup_cost_h)

        dp = next_dp
        history.append(dp)

    # Backtracking najlepszej ścieżki
    best_vec = min(dp.keys(), key=lambda k: dp[k][0])
    state_path = [None] * T
    startup_costs = [0.0] * T
    cur = best_vec
    for h in range(T - 1, -1, -1):
        state_path[h] = cur
        _, prev_v, sc = history[h][cur]
        startup_costs[h] = sc
        cur = prev_v

    dp_time = time.perf_counter() - t1
    print(f"Obliczenia zakończone: ED = {ed_time*1000:.1f} ms | DP = {dp_time*1000:.1f} ms")

    # --- Budowa tabeli wynikowej z parametrami wszystkich 3 komponentów ---
    records = []
    for t in range(T):
        st_vec = state_path[t]
        mask = sum((1 << i) for i, s in enumerate(st_vec) if 0 < s < 1000)
        ev = cache_ed[(t, mask)]
        Tamb = float(temp_profile_C[t])

        row = {
            "Godzina": f"{t:02d}:00",
            "T_amb_C": Tamb,
            "Cena_PLN_MWh": price_profile[t],
            "Zapotrz_MW": demand_profile[t],
            "Suma_MW": ev["powers"].sum(),
            "Deficyt_MW": ev["deficit"],
            "Koszt_paliwa_PLN": ev["fuel_cost"],
            "Koszt_rozruchu_PLN": startup_costs[t],
            "Koszt_razem_PLN": ev["fuel_cost"] + startup_costs[t],
        }

        tot_q_fuel = 0.0
        for i, gt in enumerate(fleet):
            p = ev["powers"][i]
            s = st_vec[i]
            status = "ON" if 0 < s < 1000 else ("START" if s >= 1000 else "OFF")
            sim = gt.simulate_operating_point(p, T_amb_C=Tamb, p_amb_bar=p_amb_bar)
            tot_q_fuel += sim["Q_fuel_MW"]

            row[f"T{i+1}_Stan"] = status
            row[f"T{i+1}_MW"] = round(p, 2)
            row[f"T{i+1}_T2_C"] = round(sim["T2_C"], 1) if p > 0 else np.nan
            row[f"T{i+1}_TIT_C"] = round(sim["TIT_C"], 1) if p > 0 else np.nan
            row[f"T{i+1}_T4_C"] = round(sim["T4_C"], 1) if p > 0 else np.nan
            row[f"T{i+1}_eta_pct"] = round(sim["eta_net_pct"], 2) if p > 0 else 0.0
            row[f"T{i+1}_eta_spr_pct"] = round(sim["eta_is_c_pct"], 2) if p > 0 else np.nan
            row[f"T{i+1}_eta_turb_pct"] = round(sim["eta_is_t_pct"], 2) if p > 0 else np.nan

        row["Sprawnosc_floty_pct"] = round((row["Suma_MW"] / tot_q_fuel) * 100.0, 2) if tot_q_fuel > 0 else 0.0
        records.append(row)

    return pd.DataFrame(records)
