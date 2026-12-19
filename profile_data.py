"""Walidacja godzinowego profilu wejściowego ED + DP."""

from pathlib import Path
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = ("Godzina", "Zapotrz_MW", "Cena_PLN_MWh", "T_amb_C")


def load_profile(source) -> pd.DataFrame:
    """Wczytaj jeden CSV z czterema kolumnami; jedna próbka oznacza jedną godzinę."""
    df = pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Brak kolumn: {', '.join(missing)}")
    df = df.loc[:, REQUIRED_COLUMNS].copy()
    if df.empty:
        raise ValueError("Profil CSV jest pusty")
    if df["Godzina"].isna().any() or df["Godzina"].astype(str).str.strip().eq("").any():
        raise ValueError("Kolumna Godzina zawiera puste wartości")
    if df["Godzina"].duplicated().any():
        raise ValueError("Kolumna Godzina zawiera duplikaty")
    for column in REQUIRED_COLUMNS[1:]:
        if df[column].dtype == object:
            df[column] = df[column].astype(str).str.replace(",", ".", regex=False)
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Kolumna {column} zawiera wartości nieliczbowe lub nieskończone")
    if (df["Zapotrz_MW"] < 0).any():
        raise ValueError("Zapotrz_MW nie może być ujemne")
    if (df["Cena_PLN_MWh"] <= 0).any():
        raise ValueError("Cena_PLN_MWh musi być dodatnia")
    if ((df["T_amb_C"] < -40) | (df["T_amb_C"] > 60)).any():
        raise ValueError("T_amb_C jest poza zakresem -40..60 °C")
    return df.reset_index(drop=True)


def default_profile() -> pd.DataFrame:
    return load_profile(Path(__file__).with_name("profil_dobowy_przyklad.csv"))
