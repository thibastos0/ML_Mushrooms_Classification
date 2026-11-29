"""Aplicação principal Streamlit — Oráculo Preditivo (Classificação de Cogumelos - DSM Grupo 04)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_sections import (
    SECOES_MENU,
    renderizar_sidebar,
    secao_benchmark_modelos,
    secao_explorador_dados,
    secao_questoes_teoricas,
    secao_simulador_preditivo,
    secao_visao_geral,
)
from src.data import (
    auditar_base_dados,
    calcular_detalhes_atributo,
    calcular_matriz_cramers_v,
    calcular_ranking_qui_quadrado,
    carregar_dados,
    obter_categorias_reais_por_coluna,
)
from src.model import executar_benchmark_seis_modelos, garantir_e_carregar_artefatos
from src.visualization import gerar_svg_cogumelo, injetar_css_corporativo

__all__ = ["gerar_svg_cogumelo", "main"]


@st.cache_data(show_spinner=False)
def obter_dados_validados() -> tuple[pd.DataFrame, dict, dict[str, list[str]]]:
    """Carrega e audita a base real `data/mushrooms.csv` com cache imutável."""
    df = carregar_dados()
    auditoria = auditar_base_dados(df)
    categorias_reais = obter_categorias_reais_por_coluna(df)
    return df, auditoria, categorias_reais


@st.cache_data(show_spinner=False)
def obter_estatisticas_eda(df: pd.DataFrame) -> dict:
    """Calcula e armazena em cache os testes Qui-Quadrado e as matrizes V de Cramér."""
    return {
        "ranking_chi2": calcular_ranking_qui_quadrado(df),
        "det_odor": calcular_detalhes_atributo(df, "odor"),
        "det_esporos": calcular_detalhes_atributo(df, "spore-print-color"),
        "det_copa": calcular_detalhes_atributo(df, "cap-color"),
        "matriz_cramer": calcular_matriz_cramers_v(df, incluir_constante=True),
        "matriz_cramer_sem_const": calcular_matriz_cramers_v(df, incluir_constante=False),
    }


@st.cache_resource(show_spinner=False)
def obter_artefatos_producao(df: pd.DataFrame) -> dict:
    """Garante a criação/validação dos 4 arquivos `.pkl` e mantém o modelo em memória."""
    return garantir_e_carregar_artefatos(df, forcar_retreino=False)


@st.cache_data(show_spinner=False)
def obter_benchmark_cacheado(df: pd.DataFrame) -> dict:
    """Executa e armazena em cache o benchmark comparativo dos seis algoritmos."""
    return executar_benchmark_seis_modelos(df)


def main() -> None:
    """Ponto de entrada da interface web Oráculo Preditivo."""
    st.set_page_config(
        page_title="Oráculo Preditivo — Classificação de Cogumelos (DSM Grupo 04)",
        page_icon="🍄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    injetar_css_corporativo()

    try:
        df, auditoria, categorias_reais = obter_dados_validados()
        artefatos = obter_artefatos_producao(df)
    except FileNotFoundError as exc:
        st.error(f"Erro de Arquivo: {exc}")
        st.stop()
    except ValueError as exc:
        st.error(f"Erro de Validação de Dados ou Artefatos: {exc}")
        st.stop()
    except RuntimeError as exc:
        st.error(f"Erro Crítico no Pipeline de Machine Learning: {exc}")
        st.stop()

    secao = renderizar_sidebar(artefatos)

    if secao == SECOES_MENU[0]:
        secao_visao_geral(auditoria)
    elif secao == SECOES_MENU[1]:
        with st.spinner("Calculando estatísticas Qui-Quadrado e matriz V de Cramér..."):
            eda = obter_estatisticas_eda(df)
        secao_explorador_dados(
            ranking_chi2=eda["ranking_chi2"],
            det_odor=eda["det_odor"],
            det_esporos=eda["det_esporos"],
            det_copa=eda["det_copa"],
            matriz_cramer=eda["matriz_cramer"],
            matriz_cramer_sem_const=eda["matriz_cramer_sem_const"],
        )
    elif secao == SECOES_MENU[2]:
        secao_simulador_preditivo(artefatos=artefatos, categorias_reais=categorias_reais)
    elif secao == SECOES_MENU[3]:
        with st.spinner("Executando benchmark estratificado dos 6 algoritmos..."):
            benchmark_data = obter_benchmark_cacheado(df)
        secao_benchmark_modelos(benchmark_data)
    elif secao == SECOES_MENU[4]:
        with st.spinner("Carregando resultados empíricos para fundamentação teórica..."):
            benchmark_data = obter_benchmark_cacheado(df)
        secao_questoes_teoricas(auditoria=auditoria, benchmark_data=benchmark_data)


if __name__ == "__main__":
    main()
