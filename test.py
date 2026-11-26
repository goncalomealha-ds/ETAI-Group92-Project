import pandas as pd
import numpy as np
import yaml
from src.data import load_datasets
from src.preparation import DataPreparation

def diagnose_discrepancies():
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 1. Obter DataFrame da pipeline
    df_train_raw, _ = load_datasets(config)
    prep = DataPreparation(config)
    df_pipeline = prep.fit_transform(df_train_raw)

    # 2. Obter DataFrame do notebook
    try:
        df_notebook = pd.read_csv("./data/clean_train_data.csv")
    except FileNotFoundError:
        print("Ficheiro do notebook não encontrado.")
        return

    # 3. Ordenar ambos exatamente da mesma forma para garantir comparação justa
    sort_cols = [c for c in ['customer_id', 'purchase_date', 'ID'] if c in df_pipeline.columns]
    
    p_sorted = df_pipeline.sort_values(by=sort_cols).reset_index(drop=True)
    n_sorted = df_notebook.sort_values(by=sort_cols).reset_index(drop=True)

    print(f"Linhas na pipeline: {len(p_sorted)} | Linhas no notebook: {len(n_sorted)}")

    if len(p_sorted) != len(n_sorted):
        print("AVISO: O número de linhas é diferente entre a pipeline e o notebook!")
        return

    # 4. Comparar coluna a coluna
    common_cols = sorted(list(set(p_sorted.columns).intersection(set(n_sorted.columns))))
    
    print("\n--- RELATÓRIO DE DIVERGÊNCIAS POR COLUNA ---")
    for col in common_cols:
        s_p = p_sorted[col]
        s_n = n_sorted[col]

        # Verificar se são numéricas ou texto
        if pd.api.types.is_numeric_dtype(s_p) and pd.api.types.is_numeric_dtype(s_n):
            # Usar tolerância para floats
            diff = ~np.isclose(s_p.fillna(-99999), s_n.fillna(-99999), rtol=1e-2, atol=1e-2, equal_nan=True)
        else:
            diff = s_p.astype(str) != s_n.astype(str)

        if diff.any():
            count = diff.sum()
            print(f"\n[DIVERGÊNCIA] Coluna '{col}': {count} linhas diferentes.")
            # Obter índices onde diff é True usando numpy.where
            sample_indices = np.where(diff)[0][:3]
            for idx in sample_indices:
                cid = p_sorted.loc[idx, 'customer_id'] if 'customer_id' in p_sorted.columns else 'N/A'
                date = p_sorted.loc[idx, 'purchase_date'] if 'purchase_date' in p_sorted.columns else 'N/A'
                print(f"   -> Índice global {idx} | Customer ID: {cid} | Data: {date}")
                print(f"      Pipeline (left):  {s_p.loc[idx]}")
                print(f"      Notebook (right): {s_n.loc[idx]}")
        else:
            print(f"[OK] Coluna '{col}': 100% idêntica.")

if __name__ == "__main__":
    diagnose_discrepancies()