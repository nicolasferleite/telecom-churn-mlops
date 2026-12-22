from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera PNG sem abrir janela grafica

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RAW_DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
FIGURES_DIR = Path("reports/figures")


def main() -> None:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo nao encontrado em {RAW_DATA_PATH}. "
            "Baixe a base 'Telco Customer Churn' no Kaggle e salve nessa pasta."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DATA_PATH)

    print("=== 1. DIMENSOES E TIPOS ===")
    print(f"Formato: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print(df.dtypes)

    print("\n=== 2. NULOS EXPLICITOS E ESPACOS EM BRANCO ===")
    print("Nulos explicitos (total):", int(df.isna().sum().sum()))
    for col in df.select_dtypes(exclude="number").columns:
        blanks = (df[col].dropna().astype(str).str.strip() == "").sum()
        if blanks > 0:
            print(f"Valores em branco disfarcados em '{col}': {blanks}")

    print("\n=== 3. INSPECIONANDO TotalCharges ===")
    total_charges_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    invalid_rows = df[total_charges_num.isna()][
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
    print(f"Linhas que viram NaN ao converter TotalCharges: {len(invalid_rows)}")
    if not invalid_rows.empty:
        print(invalid_rows.to_string(index=False))

    print("\n=== 4. DUPLICATAS E CHECK DE CHAVE / VAZAMENTO ===")
    print("Duplicatas completas:", int(df.duplicated().sum()))
    print(
        "Duplicatas ignorando customerID:",
        int(df.drop(columns=["customerID"]).duplicated().sum()),
    )
    print(
        "customerID e unico?:",
        df["customerID"].nunique() == len(df),
        f"({df['customerID'].nunique()} unicos)",
    )

    valid_mask = total_charges_num.notna()
    corr_tc = total_charges_num[valid_mask].corr(
        df.loc[valid_mask, "tenure"] * df.loc[valid_mask, "MonthlyCharges"]
    )
    print(f"Correlacao TotalCharges vs (tenure * MonthlyCharges): {corr_tc:.5f}")

    print("\n=== 5. VARIAVEL ALVO (Churn) ===")
    target_counts = df["Churn"].value_counts()
    target_pct = df["Churn"].value_counts(normalize=True) * 100
    print(pd.DataFrame({"quantidade": target_counts, "pct_%": target_pct.round(2)}))

    print("\n=== 6. CATEGORIAS IMPORTANTES ===")
    print(
        "SeniorCitizen tipo e valores:",
        df["SeniorCitizen"].dtype,
        sorted(df["SeniorCitizen"].unique()),
    )
    for col in df.select_dtypes(exclude="number").columns:
        if col == "customerID":
            continue
        uniques = sorted(df[col].dropna().unique().tolist())
        if len(uniques) <= 6:
            print(f"  {col}: {uniques}")

    print("\n=== 7. TAXA DE CANCELAMENTO POR CONTRATO ===")
    contract_summary = (
        pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    ).round(2)
    print(contract_summary)

    print("\n=== 8. TAXA DE CANCELAMENTO POR TEMPO DE CASA (MESES) ===")
    df_plot = df.copy()
    df_plot["tenure_group"] = pd.cut(
        df_plot["tenure"],
        bins=[-1, 12, 24, 36, 48, 60, 72],
        labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"],
    )
    tenure_rate = (
        df_plot.groupby("tenure_group", observed=False)["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .round(2)
    )
    print(tenure_rate)

    # Grafico 1: Distribuicao de cancelamentos por tipo de contrato
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=df, x="Churn", hue="Contract", ax=ax)
    ax.set_title("Cancelamentos por Tipo de Contrato")
    ax.set_xlabel("Cancelou? (Churn)")
    ax.set_ylabel("Quantidade de clientes")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_churn_by_contract.png", dpi=150)
    plt.close(fig)

    # Grafico 2: Taxa de cancelamento por faixa de tempo de casa
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tenure_rate.index.astype(str), tenure_rate.values, marker="o", linewidth=2)
    ax.set_title("Taxa de Cancelamento (%) por Tempo de Casa (Meses)")
    ax.set_xlabel("Tempo de casa (meses)")
    ax.set_ylabel("Cancelamentos - Sim (%)")
    ax.set_ylim(0, max(tenure_rate.values) + 10)
    for idx, val in enumerate(tenure_rate.values):
        ax.text(idx, val + 1.5, f"{val:.1f}%", ha="center", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_churn_by_tenure.png", dpi=150)
    plt.close(fig)

    print(f"\nGraficos salvos em: {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    main()