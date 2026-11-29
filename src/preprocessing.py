"""Pré-processamento estrito sem vazamento de dados (Data Leakage) e reconstrução de vetores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import (
    CONSTANT_COL,
    FEATURE_COLUMNS_21,
    TARGET_COL,
    TARGET_MAP,
    obter_categorias_reais_por_coluna,
)

EXPECTED_ENCODED_FEATURES_COUNT = 95
RANDOM_STATE = 42
TEST_SIZE = 0.30


@dataclass(frozen=True)
class DadosPreprocessados:
    """Estrutura imutável com partições e metadados do pipeline sem vazamento."""

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_encoded: pd.DataFrame
    X_test_encoded: pd.DataFrame
    X_train_scaled: pd.DataFrame
    X_test_scaled: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: StandardScaler
    feature_columns: list[str]
    feature_defaults: dict[str, str]
    categorias_dominio: dict[str, list[str]]


def _converter_para_categorico_ordenado(
    df_features: pd.DataFrame,
    categorias_por_coluna: dict[str, list[str]],
) -> pd.DataFrame:
    """Fixa o domínio categórico ordenado para que pd.get_dummies(drop_first=True) seja determinístico."""
    df_cat = pd.DataFrame(index=df_features.index)
    for col in FEATURE_COLUMNS_21:
        cats = categorias_por_coluna[col]
        valores = df_features[col].astype(str)
        desconhecidos = set(valores.unique()) - set(cats)
        if desconhecidos:
            raise ValueError(
                f"Categoria(s) desconhecida(s) na coluna '{col}': {sorted(desconhecidos)}. "
                f"Valores permitidos: {cats}."
            )
        df_cat[col] = pd.Categorical(valores, categories=cats, ordered=False)
    return df_cat


def executar_pipeline_preprocessamento(df: pd.DataFrame) -> DadosPreprocessados:
    """
    Executa o pipeline oficial sem vazamento de dados:
    1. Valida `class` e remove `veil-type` (constante).
    2. Separa `X` (21 atributos) e `y` (`e`->0, `p`->1).
    3. Divide treino/teste (70/30 estratificado, random_state=42) ANTES dos ajustes.
    4. Extrai moda (`feature_defaults`) exclusivamente do treino.
    5. Aplica `pd.get_dummies(..., drop_first=True)` no treino e alinha o teste.
    6. Ajusta `StandardScaler` somente no treino (`fit_transform`) e aplica `transform` no teste.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"Coluna alvo '{TARGET_COL}' ausente no DataFrame.")

    df_limpo = df.copy()
    if CONSTANT_COL in df_limpo.columns:
        if df_limpo[CONSTANT_COL].nunique() != 1:
            raise ValueError(
                f"Esperava-se que '{CONSTANT_COL}' fosse constante, mas possui "
                f"{df_limpo[CONSTANT_COL].nunique()} valores distintos."
            )
        df_limpo = df_limpo.drop(columns=[CONSTANT_COL])

    y = df_limpo[TARGET_COL].map(TARGET_MAP)
    if y.isna().any():
        raise ValueError("Falha ao mapear 'class' para {0, 1}: valores inválidos encontrados.")
    y = y.astype(int)

    X = df_limpo.drop(columns=[TARGET_COL])
    if list(X.columns) != FEATURE_COLUMNS_21:
        X = X[FEATURE_COLUMNS_21]

    # Obtém o esquema nominal conhecido antes da divisão para garantir consistência no simulador
    categorias_dominio = obter_categorias_reais_por_coluna(df)

    # Divisão estratificada 70/30 ANTES de qualquer ajuste estatístico
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Moda calculada exclusivamente no conjunto de treino (zero data leakage)
    feature_defaults: dict[str, str] = {
        col: str(X_train_raw[col].mode(dropna=True).iloc[0])
        for col in FEATURE_COLUMNS_21
    }

    # One-Hot Encoding ajustado a partir do conjunto de treino
    categorias_treino: dict[str, list[str]] = {
        col: sorted(X_train_raw[col].unique().tolist())
        for col in FEATURE_COLUMNS_21
    }
    # Caso alguma categoria ultrarrara não caia no treino, preserva o domínio nominal documentado
    for col, lista_treino in categorias_treino.items():
        if len(lista_treino) < len(categorias_dominio[col]):
            categorias_treino[col] = categorias_dominio[col]

    X_train_cat = _converter_para_categorico_ordenado(X_train_raw, categorias_treino)
    X_train_encoded = pd.get_dummies(X_train_cat, drop_first=True, dtype=int)
    feature_columns = X_train_encoded.columns.tolist()

    if len(feature_columns) != EXPECTED_ENCODED_FEATURES_COUNT:
        raise RuntimeError(
            f"Quantidade inesperada de colunas após One-Hot Encoding: "
            f"{len(feature_columns)} (esperado {EXPECTED_ENCODED_FEATURES_COUNT})."
        )

    X_test_cat = _converter_para_categorico_ordenado(X_test_raw, categorias_treino)
    X_test_encoded = pd.get_dummies(X_test_cat, drop_first=True, dtype=int).reindex(
        columns=feature_columns,
        fill_value=0,
    )

    # StandardScaler ajustado estritamente nos dados de treino codificados
    scaler = StandardScaler()
    X_train_scaled_arr = scaler.fit_transform(X_train_encoded)
    X_test_scaled_arr = scaler.transform(X_test_encoded)

    X_train_scaled = pd.DataFrame(
        X_train_scaled_arr,
        columns=feature_columns,
        index=X_train_encoded.index,
    )
    X_test_scaled = pd.DataFrame(
        X_test_scaled_arr,
        columns=feature_columns,
        index=X_test_encoded.index,
    )

    return DadosPreprocessados(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_encoded=X_train_encoded,
        X_test_encoded=X_test_encoded,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        feature_columns=feature_columns,
        feature_defaults=feature_defaults,
        categorias_dominio=categorias_dominio,
    )


def reconstruir_categorias_de_feature_columns(
    feature_columns: list[str],
    feature_defaults: dict[str, str],
    categorias_referencia: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    """
    Obtém o domínio ordenado de cada uma das 21 variáveis para que `pd.get_dummies(drop_first=True)`
    funcione sem colapsar colunas em um DataFrame de 1 única linha durante a inferência.
    """
    if categorias_referencia is not None:
        return categorias_referencia

    reconstruidas: dict[str, list[str]] = {col: [] for col in FEATURE_COLUMNS_21}
    for dummy_col in feature_columns:
        for base_col in FEATURE_COLUMNS_21:
            prefixo = f"{base_col}_"
            if dummy_col.startswith(prefixo):
                sufixo = dummy_col[len(prefixo) :]
                reconstruidas[base_col].append(sufixo)
                break

    for base_col in FEATURE_COLUMNS_21:
        val_default = str(feature_defaults.get(base_col, ""))
        if val_default and val_default not in reconstruidas[base_col]:
            # Insere sentinela ordenada menor para preservar as dummies explícitas após drop_first=True
            reconstruidas[base_col] = ["__ref__"] + sorted(reconstruidas[base_col])
        else:
            reconstruidas[base_col] = ["__ref__"] + sorted(reconstruidas[base_col])
    return reconstruidas


def preparar_entrada_inferencia(
    selecoes_usuario: dict[str, str],
    feature_defaults: dict[str, str],
    feature_columns: list[str],
    scaler: StandardScaler,
    categorias_validas: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Fluxo obrigatório de inferência:
    entrada do usuário -> montar 21 atributos originais -> completar pela moda ->
    remover veil-type -> pd.get_dummies(..., drop_first=True) ->
    reindex(..., fill_value=0) -> padronizar com scaler.pkl.
    """
    if not isinstance(selecoes_usuario, dict):
        raise ValueError("As seleções do usuário devem ser fornecidas como dicionário.")

    if len(feature_columns) != EXPECTED_ENCODED_FEATURES_COUNT:
        raise ValueError(
            f"Lista 'feature_columns' inválida: contém {len(feature_columns)} colunas "
            f"(esperado {EXPECTED_ENCODED_FEATURES_COUNT})."
        )

    colunas_faltantes_default = [c for c in FEATURE_COLUMNS_21 if c not in feature_defaults]
    if colunas_faltantes_default:
        raise ValueError(
            f"Artefato 'feature_defaults' incompleto. Faltam: {colunas_faltantes_default}."
        )

    # Monta registro base com a moda das 21 variáveis e aplica as escolhas do usuário
    registro_bruto: dict[str, Any] = dict(feature_defaults)
    for chave, valor in selecoes_usuario.items():
        if chave == CONSTANT_COL:
            registro_bruto[CONSTANT_COL] = valor
            continue
        if chave not in FEATURE_COLUMNS_21:
            raise ValueError(f"Atributo desconhecido recebido no simulador: '{chave}'.")
        if valor is None or not str(valor).strip():
            raise ValueError(f"Valor vazio ou nulo não permitido para o atributo '{chave}'.")
        registro_bruto[chave] = str(valor).strip()

    # Remove explicitamente veil-type caso esteja presente na entrada
    registro_bruto.pop(CONSTANT_COL, None)

    registro_21: dict[str, str] = {}
    for col in FEATURE_COLUMNS_21:
        val = str(registro_bruto.get(col, "")).strip()
        if not val:
            raise ValueError(f"Atributo obrigatório '{col}' ficou sem categoria válida.")
        opcoes_col = categorias_validas.get(col, [])
        if opcoes_col and val not in opcoes_col:
            raise ValueError(
                f"Código categórico inválido '{val}' para '{col}'. "
                f"Valores aceitos: {opcoes_col}."
            )
        registro_21[col] = val

    df_1_linha = pd.DataFrame([registro_21], columns=FEATURE_COLUMNS_21)
    df_cat = _converter_para_categorico_ordenado(df_1_linha, categorias_validas)

    # Codificação One-Hot com drop_first=True seguida de alinhamento rigoroso às 95 colunas
    df_dummies = pd.get_dummies(df_cat, drop_first=True, dtype=int)
    df_alinhado = df_dummies.reindex(columns=feature_columns, fill_value=0)

    if df_alinhado.shape != (1, EXPECTED_ENCODED_FEATURES_COUNT):
        raise ValueError(
            f"Vetor codificado resultante possui formato {df_alinhado.shape}, "
            f"diferente do esperado (1, {EXPECTED_ENCODED_FEATURES_COUNT})."
        )

    vetor_padronizado = scaler.transform(df_alinhado)
    if np.isnan(vetor_padronizado).any() or np.isinf(vetor_padronizado).any():
        raise ValueError("Valores numéricos inválidos (NaN/Inf) após a padronização.")

    df_padronizado = pd.DataFrame(
        vetor_padronizado,
        columns=feature_columns,
        index=df_alinhado.index,
    )
    return df_padronizado, df_alinhado, registro_21
