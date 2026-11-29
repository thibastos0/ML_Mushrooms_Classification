"""Treinamento, persistência de artefatos .pkl, inferência probabilística e benchmark dos 6 modelos."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data import (
    ASSETS_DIR,
    FEATURE_COLUMNS_21,
    MODELS_DIR,
    formatar_rotulo_opcao,
    traduzir_atributo,
)
from src.preprocessing import (
    EXPECTED_ENCODED_FEATURES_COUNT,
    RANDOM_STATE,
    executar_pipeline_preprocessamento,
    preparar_entrada_inferencia,
)

ARTIFACT_PATHS: dict[str, Path] = {
    "modelo": MODELS_DIR / "modelo_reg_logistica.pkl",
    "scaler": MODELS_DIR / "scaler.pkl",
    "feature_columns": MODELS_DIR / "feature_columns.pkl",
    "feature_defaults": MODELS_DIR / "feature_defaults.pkl",
}


def validar_consistencia_artefatos(
    modelo: Any,
    scaler: Any,
    feature_columns: Any,
    feature_defaults: Any,
) -> None:
    """Valida tipo, dimensões e integridade estrutural dos quatro objetos .pkl."""
    if not isinstance(modelo, LogisticRegression) or not hasattr(modelo, "coef_"):
        raise ValueError("Artefato 'modelo_reg_logistica.pkl' inválido ou não ajustado.")

    if not isinstance(scaler, StandardScaler) or not hasattr(scaler, "mean_"):
        raise ValueError("Artefato 'scaler.pkl' inválido ou não ajustado.")

    if (
        not isinstance(feature_columns, list)
        or len(feature_columns) != EXPECTED_ENCODED_FEATURES_COUNT
        or not all(isinstance(c, str) and c for c in feature_columns)
    ):
        raise ValueError(
            "Artefato 'feature_columns.pkl' inválido: deve conter a lista ordenada das 95 colunas."
        )

    if getattr(scaler, "n_features_in_", None) != len(feature_columns):
        raise ValueError(
            "Inconsistência dimensional entre 'scaler.pkl' e 'feature_columns.pkl'."
        )

    if modelo.coef_.shape != (1, len(feature_columns)):
        raise ValueError(
            "Inconsistência dimensional entre 'modelo_reg_logistica.pkl' e 'feature_columns.pkl'."
        )

    if not isinstance(feature_defaults, dict) or set(feature_defaults.keys()) != set(
        FEATURE_COLUMNS_21
    ):
        raise ValueError(
            "Artefato 'feature_defaults.pkl' inválido: deve conter a moda das 21 variáveis úteis."
        )


def garantir_e_carregar_artefatos(
    df: pd.DataFrame,
    forcar_retreino: bool = False,
) -> dict[str, Any]:
    """
    Verifica a existência e integridade dos 4 artefatos `.pkl` em `models/`.
    Se algum não existir (ou estiver inconsistente), executa o pipeline sem vazamento,
    treina a Regressão Logística de referência e persiste os arquivos automaticamente.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    todos_existem = all(caminho.exists() and caminho.is_file() for caminho in ARTIFACT_PATHS.values())
    gerados_na_inicializacao = False

    if todos_existem and not forcar_retreino:
        try:
            modelo = joblib.load(ARTIFACT_PATHS["modelo"])
            scaler = joblib.load(ARTIFACT_PATHS["scaler"])
            feature_columns = joblib.load(ARTIFACT_PATHS["feature_columns"])
            feature_defaults = joblib.load(ARTIFACT_PATHS["feature_defaults"])
            validar_consistencia_artefatos(modelo, scaler, feature_columns, feature_defaults)
            return {
                "modelo": modelo,
                "scaler": scaler,
                "feature_columns": feature_columns,
                "feature_defaults": feature_defaults,
                "gerados_agora": False,
                "caminhos": {k: str(v) for k, v in ARTIFACT_PATHS.items()},
            }
        except Exception:
            # Caso algum artefato esteja corrompido ou incompatível, reconstrói de forma segura
            gerados_na_inicializacao = True

    prep = executar_pipeline_preprocessamento(df)
    modelo = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    modelo.fit(prep.X_train_scaled, prep.y_train)

    validar_consistencia_artefatos(
        modelo,
        prep.scaler,
        prep.feature_columns,
        prep.feature_defaults,
    )

    joblib.dump(modelo, ARTIFACT_PATHS["modelo"])
    joblib.dump(prep.scaler, ARTIFACT_PATHS["scaler"])
    joblib.dump(prep.feature_columns, ARTIFACT_PATHS["feature_columns"])
    joblib.dump(prep.feature_defaults, ARTIFACT_PATHS["feature_defaults"])
    gerados_na_inicializacao = True

    return {
        "modelo": modelo,
        "scaler": prep.scaler,
        "feature_columns": prep.feature_columns,
        "feature_defaults": prep.feature_defaults,
        "gerados_agora": gerados_na_inicializacao,
        "caminhos": {k: str(v) for k, v in ARTIFACT_PATHS.items()},
    }


def executar_predicao_oraculo(
    selecoes_usuario: dict[str, str],
    artefatos: dict[str, Any],
    categorias_validas: dict[str, list[str]],
    limiar: float = 0.50,
) -> dict[str, Any]:
    """Executa a inferência completa com Regressão Logística e decompõe o impacto dos atributos."""
    modelo: LogisticRegression = artefatos["modelo"]
    scaler: StandardScaler = artefatos["scaler"]
    feature_columns: list[str] = artefatos["feature_columns"]
    feature_defaults: dict[str, str] = artefatos["feature_defaults"]

    validar_consistencia_artefatos(modelo, scaler, feature_columns, feature_defaults)

    df_scaled, df_dummies, registro_21 = preparar_entrada_inferencia(
        selecoes_usuario=selecoes_usuario,
        feature_defaults=feature_defaults,
        feature_columns=feature_columns,
        scaler=scaler,
        categorias_validas=categorias_validas,
    )

    probas = modelo.predict_proba(df_scaled)[0]
    prob_comestivel = float(probas[0])
    prob_venenoso = float(probas[1])
    logit_z = float(modelo.decision_function(df_scaled)[0])

    classe_padrao = int(modelo.predict(df_scaled)[0])
    classe_limiar = 1 if prob_venenoso >= limiar else 0

    # Contribuição linear (peso * valor padronizado) agregada por atributo original
    pesos = modelo.coef_[0]
    valores_z = df_scaled.iloc[0].to_numpy()
    contribuicoes_dummy = pesos * valores_z

    impacto_por_atributo: list[dict[str, Any]] = []
    for base_col in FEATURE_COLUMNS_21:
        prefixo = f"{base_col}_"
        idxs = [i for i, c in enumerate(feature_columns) if c.startswith(prefixo)]
        soma_contrib = float(np.sum(contribuicoes_dummy[idxs])) if idxs else 0.0
        codigo_escolhido = registro_21[base_col]
        impacto_por_atributo.append(
            {
                "coluna": base_col,
                "atributo_pt": traduzir_atributo(base_col),
                "codigo": codigo_escolhido,
                "rotulo_opcao": formatar_rotulo_opcao(base_col, codigo_escolhido),
                "contribuicao_logit": soma_contrib,
                "magnitude": abs(soma_contrib),
                "direcao": "Risco Venenoso (+)" if soma_contrib > 0 else "Perfil Seguro (-)",
                "selecionado_manualmente": base_col in selecoes_usuario,
            }
        )

    impacto_ordenado = sorted(
        impacto_por_atributo,
        key=lambda item: item["magnitude"],
        reverse=True,
    )

    return {
        "classe_predita": classe_limiar,
        "classe_padrao_05": classe_padrao,
        "limiar_aplicado": float(limiar),
        "prob_comestivel": prob_comestivel,
        "prob_venenoso": prob_venenoso,
        "prob_classe_predita": prob_venenoso if classe_limiar == 1 else prob_comestivel,
        "logit_z": logit_z,
        "registro_completo_21": registro_21,
        "dummies_ativas": int(df_dummies.iloc[0].sum()),
        "impactos_ordenados": impacto_ordenado,
    }


def executar_benchmark_seis_modelos(df: pd.DataFrame) -> dict[str, Any]:
    """
    Treina e avalia os 6 algoritmos obrigatórios exatamente sobre o mesmo split
    estratificado 70/30 (random_state=42), somente após concluído o pré-processamento.
    """
    prep = executar_pipeline_preprocessamento(df)

    especificacoes: list[tuple[str, str, Any]] = [
        (
            "KNN",
            "KNeighborsClassifier(n_neighbors=5)",
            KNeighborsClassifier(n_neighbors=5),
        ),
        (
            "Regressão Logística",
            "LogisticRegression(max_iter=1000, random_state=42)",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        (
            "Árvore de Decisão",
            "DecisionTreeClassifier(criterion='gini', random_state=42)",
            DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        ),
        (
            "Random Forest",
            "RandomForestClassifier(random_state=42)",
            RandomForestClassifier(random_state=RANDOM_STATE),
        ),
        (
            "SVM",
            "SVC(kernel='rbf', C=1.0, random_state=42, probability=True)",
            SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE, probability=True),
        ),
        (
            "Naive Bayes",
            "GaussianNB()",
            GaussianNB(),
        ),
    ]

    resultados: list[dict[str, Any]] = []
    matrizes: list[dict[str, Any]] = []

    for nome, configuracao, estimador in especificacoes:
        t0_fit = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            estimador.fit(prep.X_train_scaled, prep.y_train)
        tempo_treino = time.perf_counter() - t0_fit

        t0_pred = time.perf_counter()
        y_pred_test = estimador.predict(prep.X_test_scaled)
        tempo_predicao = time.perf_counter() - t0_pred

        y_pred_train = estimador.predict(prep.X_train_scaled)

        acc_treino = float(accuracy_score(prep.y_train, y_pred_train))
        acc_teste = float(accuracy_score(prep.y_test, y_pred_test))
        prec_p = float(precision_score(prep.y_test, y_pred_test, pos_label=1))
        rec_p = float(recall_score(prep.y_test, y_pred_test, pos_label=1))
        f1_p = float(f1_score(prep.y_test, y_pred_test, pos_label=1))

        cm = confusion_matrix(prep.y_test, y_pred_test, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())

        item = {
            "modelo": nome,
            "configuracao": configuracao,
            "acuracia_treino": acc_treino,
            "acuracia_teste": acc_teste,
            "gap_generalizacao": acc_treino - acc_teste,
            "precisao_p": prec_p,
            "recall_p": rec_p,
            "f1_p": f1_p,
            "falsos_negativos": fn,
            "falsos_positivos": fp,
            "verdadeiros_negativos": tn,
            "verdadeiros_positivos": tp,
            "tempo_treino_s": float(tempo_treino),
            "tempo_predicao_s": float(tempo_predicao),
        }
        resultados.append(item)
        matrizes.append(
            {
                "modelo": nome,
                "configuracao": configuracao,
                "cm": cm.tolist(),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "recall_p": rec_p,
                "acuracia_teste": acc_teste,
            }
        )

    df_resultados = pd.DataFrame(resultados)

    # Identificação programática dos modelos sem falsos negativos e maior recall/acurácia
    modelos_zero_fn = df_resultados[df_resultados["falsos_negativos"] == 0].sort_values(
        by=["recall_p", "acuracia_teste", "tempo_predicao_s"],
        ascending=[False, False, True],
    )
    lista_campeoes_empate = modelos_zero_fn["modelo"].tolist()

    # Seleção para produção: entre os modelos de Recall máximo e 0 FN, prioriza probabilidade
    # contínua nativa bem calibrada, interpretabilidade linear dos pesos e baixa latência
    if "Regressão Logística" in lista_campeoes_empate:
        modelo_producao = "Regressão Logística"
    elif lista_campeoes_empate:
        modelo_producao = lista_campeoes_empate[0]
    else:
        modelo_producao = (
            df_resultados.sort_values(
                by=["falsos_negativos", "recall_p", "f1_p"],
                ascending=[True, False, False],
            )
            .iloc[0]["modelo"]
        )

    return {
        "tabela_metricas": df_resultados,
        "matrizes": matrizes,
        "modelos_zero_fn": lista_campeoes_empate,
        "modelo_escolhido_producao": modelo_producao,
        "resumo_split": {
            "n_treino": int(len(prep.y_train)),
            "n_teste": int(len(prep.y_test)),
            "n_features_encoded": int(len(prep.feature_columns)),
            "venenosos_treino": int((prep.y_train == 1).sum()),
            "comestiveis_treino": int((prep.y_train == 0).sum()),
            "venenosos_teste": int((prep.y_test == 1).sum()),
            "comestiveis_teste": int((prep.y_test == 0).sum()),
            "pct_venenosos_treino": float((prep.y_train == 1).mean() * 100.0),
            "pct_venenosos_teste": float((prep.y_test == 1).mean() * 100.0),
        },
    }
