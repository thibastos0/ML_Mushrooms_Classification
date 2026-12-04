"""Seções didáticas e corporativas da aplicação Streamlit Oráculo Preditivo."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.data import (
    FEATURE_DESCRIPTIONS_PT,
    SIMULATOR_PRIMARY_FEATURES,
    SIMULATOR_SECONDARY_FEATURES,
    extrair_codigo_opcao,
    formatar_rotulo_opcao,
    traduzir_atributo,
    traduzir_categoria,
)
from src.model import executar_predicao_oraculo
from src.visualization import (
    gerar_svg_cogumelo,
    plot_comparativo_benchmark,
    plot_curva_sigmoide,
    plot_distribuicao_alvo,
    plot_distribuicao_atributo_eda,
    plot_matriz_confusao_plotly,
    plot_matriz_cramers_v,
    plot_proporcao_atributo_eda,
    renderizar_html_seguro,
)

SECOES_MENU: list[str] = [
    "🏠 Visão Geral",
    "📊 Explorador de Dados",
    "🧪 Simulador Preditivo",
    "🏆 Benchmark dos 6 Algoritmos",
    "📚 Questões Teóricas",
]


def _renderizar_banner_topo(kicker: str, titulo: str, subtitulo: str) -> None:
    renderizar_html_seguro(
        f"""
        <div class="hero-banner">
        <div class="hero-kicker">{html.escape(kicker)}</div>
        <h1 class="hero-title">{html.escape(titulo)}</h1>
        <p class="hero-subtitle">{html.escape(subtitulo)}</p>
        </div>
        """
    )


def _renderizar_aviso_seguranca() -> None:
    renderizar_html_seguro(
        """
        <div class="educational-warning">
        <strong>⚠️ Aviso Obrigatório de Segurança Sanitária:</strong> Esta aplicação possui finalidade
        estritamente <strong>acadêmica e educacional</strong> (Curso DSM — Aprendizagem de Máquina).
        Os resultados estatísticos <strong>não substituem avaliação micológica, laboratorial ou médica profissional</strong>
        e <strong>jamais autorizam a coleta ou o consumo de cogumelos silvestres reais</strong>.
        </div>
        """
    )


def renderizar_sidebar(artefatos: dict[str, Any]) -> str:
    """Configura a barra lateral de navegação, explicação da sigmoide e avisos permanentes."""
    with st.sidebar:
        renderizar_html_seguro(
            """
            <div class="sidebar-brand-box">
            <div class="sidebar-brand-title">🍄 Oráculo Preditivo</div>
            <div class="sidebar-brand-sub">
            Classificação de Cogumelos Venenosos vs. Comestíveis<br>
            <strong>Curso DSM • Grupo 04</strong><br>
            Gustavo Bravo • Gustavo Martins • Lucas • Thiago
            </div>
            </div>
            """
        )

        secao_escolhida = st.radio(
            "Navegação do Projeto",
            options=SECOES_MENU,
            index=0,
        )

        renderizar_html_seguro(
            """
            <div class="sidebar-safety-box">
            <strong>🛡️ Calibração Sigmoide &amp; Limiar (0,5)</strong><br>
            A Regressão Logística converte o score linear em probabilidade contínua via
            <span class="sidebar-code">σ(z) = 1 / (1 + e⁻ᶻ)</span>. O limiar padrão é <strong>0,50</strong>
            (acima de 50% → classe <span class="sidebar-code">1</span> Venenoso). Em vigilância sanitária, esse limiar
            pode ser reduzido (ex.: <span class="sidebar-code">0,20</span>) para ampliar a proteção contra
            <strong>Falsos Negativos</strong>.
            </div>
            """
        )

        status_pkl = (
            "Gerados automaticamente nesta inicialização"
            if artefatos.get("gerados_agora")
            else "Carregados e validados em models/"
        )
        renderizar_html_seguro(
            f"""
            <div class="sidebar-alert-box">
            <strong>🚫 Uso Educacional:</strong> Nenhum veredito desta interface atesta segurança
            para ingestão humana.
            <span class="sidebar-meta-line">📦 Artefatos <span class="sidebar-code">.pkl</span>: {html.escape(status_pkl)} (95 features).</span>
            </div>
            """
        )

    return secao_escolhida


def secao_visao_geral(auditoria: dict[str, Any]) -> None:
    """6.1. Seção Visão Geral: saúde pública, matriz conceitual, erros Tipo I/II e métricas da base."""
    _renderizar_banner_topo(
        kicker="Curso DSM • Grupo 04 • Aprendizagem Supervisionada",
        titulo="Oráculo Preditivo: Classificação de Cogumelos Venenosos vs. Comestíveis",
        subtitulo=(
            "Sistema analítico e preditivo voltado à demonstração rigorosa de Análise Exploratória (EDA), "
            "engenharia de atributos sem vazamento de dados, benchmark multimodelo e decisão orientada a risco sanitário."
        ),
    )

    _renderizar_aviso_seguranca()

    # Métricas principais da base real
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Amostras na Base",
        f"{auditoria['total_amostras']:,}".replace(",", "."),
        "0 duplicatas | 0 NaN",
    )
    c2.metric(
        "Atributos Originais",
        f"{auditoria['atributos_preditivos_originais']}",
        "Variáveis nominais",
    )
    c3.metric(
        "Atributos Úteis",
        f"{auditoria['atributos_uteis']}",
        "Removido: veil-type (constante)",
    )
    c4.metric(
        "Equilíbrio de Classes",
        f"{auditoria['pct_comestiveis']:.1f}% / {auditoria['pct_venenosos']:.1f}%".replace(".", ","),
        f"Comestível (e): {auditoria['qtd_comestiveis']:,} | Venenoso (p): {auditoria['qtd_venenosos']:,}".replace(",", "."),
    )

    col_texto, col_grafico = st.columns([1.15, 1.0], gap="large")
    with col_texto:
        st.subheader("Relevância para Saúde Pública e Segurança Alimentar")
        st.markdown(
            """
            A identificação incorreta de fungos silvestres (famílias *Agaricus* e *Lepiota*) representa um problema
            clássico de **assimetria severa de custos de erro** em saúde pública. Toxinas fúngicas — como amatoxinas —
            podem provocar falência hepática aguda mesmo em pequenas porções.

            Neste projeto, mapeamos explicitamente a variável alvo `class` como:
            - **`0` → Comestível (`e`)**: classe negativa / basal (`4.208` registros — `51,80%`);
            - **`1` → Venenoso (`p`)**: **classe positiva de alerta sanitário** (`3.916` registros — `48,20%`).

            Por essa razão, a modelagem não busca apenas acurácia global: o objetivo central de engenharia é
            **maximizar o Recall (Sensibilidade) da classe venenosa (`1`)**, reduzindo os **Falsos Negativos** ao menor
            patamar possível.
            """
        )

    with col_grafico:
        fig_alvo = plot_distribuicao_alvo(auditoria)
        st.plotly_chart(fig_alvo, width="stretch")

    st.markdown("---")
    st.subheader("Anatomia dos Acertos e Erros: Matriz de Confusão e Erros Tipo I vs. Tipo II")

    q1, q2 = st.columns(2, gap="medium")
    with q1:
        renderizar_html_seguro(
            """
            <div class="corp-card matrix-quad-vp">
            <h4>✅ Verdadeiro Positivo (VP) — Proteção Efetiva</h4>
            <p>O cogumelo é realmente <strong>venenoso (1)</strong> e o modelo alerta corretamente como
            <strong>venenoso (1)</strong>. O risco tóxico é interceptado com sucesso.</p>
            </div>
            """
        )
        renderizar_html_seguro(
            """
            <div class="corp-card matrix-quad-fp">
            <h4>⚠️ Falso Positivo (FP) — Erro Tipo I (Alarme Falso)</h4>
            <p>O cogumelo é <strong>comestível (0)</strong>, mas o modelo classifica como
            <strong>venenoso (1)</strong>. Consequência operacional: descarte cautelar de um alimento
            seguro — <strong>custo baixo e não letal</strong>.</p>
            </div>
            """
        )

    with q2:
        renderizar_html_seguro(
            """
            <div class="corp-card matrix-quad-vn">
            <h4>✅ Verdadeiro Negativo (VN) — Identificação Segura</h4>
            <p>O cogumelo é realmente <strong>comestível (0)</strong> e o modelo classifica corretamente como
            <strong>comestível (0)</strong>, sem acionar alarme desnecessário.</p>
            </div>
            """
        )
        renderizar_html_seguro(
            """
            <div class="corp-card matrix-quad-fn">
            <h4>☠️ Falso Negativo (FN) — Erro Tipo II (Risco Crítico / Letal)</h4>
            <p>O cogumelo é <strong>venenoso (1)</strong>, porém o modelo prevê erroneamente como
            <strong>comestível (0)</strong>. Consequência sanitária: <strong>intoxicação grave ou óbito</strong>.
            Minimizar este erro é a prioridade máxima do projeto.</p>
            </div>
            """
        )

    total_aud_fmt = f"{auditoria['total_amostras']:,}".replace(",", ".")
    interrog_fmt = f"{auditoria['interrogacoes_stalk_root']:,}".replace(",", ".")
    pct_interrog_fmt = f"{auditoria['pct_interrogacoes_stalk_root']:.2f}".replace(".", ",")
    st.info(
        f"**Auditoria de Integridade dos Dados (`data/mushrooms.csv`):** "
        f"A base contém **{total_aud_fmt}** registros completos (zero `NaN` nativos e zero linhas duplicadas). "
        f"Na coluna `stalk-root` (Raiz da Haste), existem **{interrog_fmt} registros (`{pct_interrog_fmt}%`)** "
        f"marcados com `'?'` (ausência de catalogação em campo), preservados intencionalmente como categoria nominal própria para não descartar quase um terço da base. "
        f"Já `veil-type` apresenta apenas o código `'p'` em 100% das amostras e é removida antes do treinamento."
    )


def secao_explorador_dados(
    ranking_chi2: pd.DataFrame,
    det_odor: dict[str, Any],
    det_esporos: dict[str, Any],
    det_copa: dict[str, Any],
    matriz_cramer: pd.DataFrame,
    matriz_cramer_sem_const: pd.DataFrame,
) -> None:
    """6.2. Explorador de Dados organizado nas quatro abas interativas obrigatórias."""
    _renderizar_banner_topo(
        kicker="Análise Exploratória & Diagnóstico Estatístico",
        titulo="Explorador de Dados: Testes Qui-Quadrado e Associação V de Cramér",
        subtitulo=(
            "Como os 22 atributos preditivos são qualitativos nominais, avaliamos a relevância estatística via "
            "Tabelas de Contingência, Teste Qui-Quadrado de Independência (χ²) e V de Cramér com correção de viés."
        ),
    )

    aba1, aba2, aba3, aba4 = st.tabs(
        [
            "👃 1. Poder Separador do Odor",
            "🧫 2. Marcador de Esporos",
            "🎨 3. Ambiguidade da Cor da Copa",
            "🌶️ 4. Matriz de Associação de Cramér",
        ]
    )

    with aba1:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Qui-Quadrado (χ²)", f"{det_odor['chi2']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."), "1º no ranking geral")
        m2.metric("Valor-p (Significância)", "p < 0,001", f"gl = {det_odor['dof']}")
        m3.metric("V de Cramér com Classe", f"{det_odor['v_cramer']:.3f}".replace(".", ","), "Associação quase determinística")
        m4.metric("Categorias 100% Puras", f"{det_odor['qtd_categorias_puras']} de {det_odor['qtd_categorias']}", "Apenas 'n - Nenhum' é mista")

        st.plotly_chart(
            plot_distribuicao_atributo_eda(
                det_odor,
                "Distribuição de Comestíveis vs. Venenosos por Odor (χ² = 7.659,73)",
            ),
            width="stretch",
        )
        st.plotly_chart(plot_proporcao_atributo_eda(det_odor), width="stretch")

        st.markdown(
            """
            **Interpretação Estatística e Biológica (`odor`):**
            - Confirmado exatamente tanto no notebook quanto no recálculo direto sobre `mushrooms.csv` (**Qui-quadrado = `7.659,73`**, `p < 0,001`), o odor é o divisor mais potente do problema.
            - **6 odores são 100% exclusivos da classe venenosa (`p`)** na amostra: `f - Fétido / Ruim` (2.160), `y - Peixe` (576), `s - Picante / Especiarias` (576), `p - Pungente / Forte` (256), `c - Creosoto / Alcatrão` (192) e `m - Mofado` (36).
            - **2 odores são 100% exclusivos da classe comestível (`e`)** na amostra: `a - Amêndoa` (400) e `l - Anis` (400).
            - **Zona de incerteza olfativa (`n - Nenhum`):** Entre os 3.528 espécimes sem cheiro perceptível, `3.408 (96,6%)` são comestíveis, mas **`120 (3,4%)` são venenosos** — exigindo variáveis secundárias (como a cor dos esporos) para eliminar Falsos Negativos.
            """
        )

    with aba2:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Qui-Quadrado (χ²)", f"{det_esporos['chi2']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."), "2º no ranking geral")
        m2.metric("Valor-p (Significância)", "p < 0,001", f"gl = {det_esporos['dof']}")
        m3.metric("V de Cramér com Classe", f"{det_esporos['v_cramer']:.3f}".replace(".", ","), "Forte marcador secundário")
        m4.metric("Categorias 100% Puras", f"{det_esporos['qtd_categorias_puras']} de {det_esporos['qtd_categorias']}", "Diferenciador microscópico")

        st.plotly_chart(
            plot_distribuicao_atributo_eda(
                det_esporos,
                "Distribuição por Cor da Impressão de Esporos — spore-print-color (χ² = 4.602,03)",
            ),
            width="stretch",
        )
        st.plotly_chart(plot_proporcao_atributo_eda(det_esporos), width="stretch")

        st.markdown(
            """
            **Interpretação Estatística e Biológica (`spore-print-color`):**
            - Confirmado com **Qui-quadrado = `4.602,03`** (`p < 0,001`), a cor da impressão de esporos atua como marcador reprodutivo decisivo — especialmente quando o cogumelo não apresenta odor (`odor = n`).
            - **Alerta crítico em `r - Verde` (72 amostras):** 100% venenosas na base, desempate clássico para espécimes inodoros letais.
            - **Alta concentração tóxica em `h - Chocolate` (97,1% venenosos — 1.584 de 1.632) e `w - Branco` (75,9% venenosos — 1.812 de 2.388).**
            - **Predominância segura na base em `n - Marrom` (88,6% comestíveis), `k - Preto` (88,0% comestíveis)** e nas categorias menores `b - Bege claro`, `o - Laranja`, `u - Roxo` e `y - Amarelo` (48 amostras cada).
            """
        )

    with aba3:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Qui-Quadrado (χ²)", f"{det_copa['chi2']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."), "16º entre 22 atributos")
        m2.metric("Valor-p (Significância)", "p < 0,001", f"gl = {det_copa['dof']}")
        m3.metric("V de Cramér com Classe", f"{det_copa['v_cramer']:.3f}".replace(".", ","), "Associação fraca / ambígua")
        m4.metric("Categorias Reais no CSV", f"{det_copa['qtd_categorias']}", "8 de 10 categorias são mistas")

        st.plotly_chart(
            plot_distribuicao_atributo_eda(
                det_copa,
                "Ambiguidade Visual da Cor da Copa — cap-color (χ² = 387,60)",
            ),
            width="stretch",
        )
        st.plotly_chart(plot_proporcao_atributo_eda(det_copa), width="stretch")

        st.markdown(
            """
            **Por que confiar apenas na cor do chapéu (`cap-color`) é perigoso?**
            - Apesar de estatisticamente significativo devido ao tamanho amostral (**Qui-quadrado = `387,60`**, `p < 0,001`), o coeficiente **V de Cramér é de apenas `0,216`**, evidenciando intensa sobreposição entre espécies seguras e letais.
            - Nas cores mais frequentes — `n - Marrom` (55,3% comestíveis vs. 44,7% venenosos), `g - Cinza` (56,1% vs. 43,9%), `e - Vermelho` (41,6% vs. 58,4%), `y - Amarelo` (37,3% vs. 62,7%) e `w - Branco` (69,2% vs. 30,8%) — ambas as classes coexistem em grande volume.
            - **Conclusão metodológica:** Heurísticas populares baseadas na aparência superficial da copa falham sistematicamente; é indispensável combinar múltiplos atributos em modelos multivariados.
            - *Nota de auditoria documental:* No CSV real (e na tabela de ranking do notebook), `cap-color` possui exatamente **10 categorias** (`gill-color` é a variável com 12 categorias, corrigindo o subtítulo textual da Célula 25 do notebook).
            """
        )

    with aba4:
        ocultar_constante = st.checkbox(
            "Ocultar a coluna constante veil-type (exibir 22 × 22 em vez de 23 × 23)",
            value=False,
        )
        matriz_ativa = matriz_cramer_sem_const if ocultar_constante else matriz_cramer
        st.plotly_chart(plot_matriz_cramers_v(matriz_ativa), width="stretch")

        st.markdown(
            """
            **Leitura da Matriz V de Cramér (com correção de viés de Bergsma):**
            - Valores próximos de **`1,00`** indicam forte dependência categórica; **`0,00`** indica independência estatística (como observado em toda a linha/coluna de `veil-type`, cuja variância é zero).
            - Contra o alvo `class`, destacam-se `odor` (**`0,971`**), `spore-print-color` (**`0,752`**), `gill-color` (**`0,680`**) e `ring-type` (**`0,603`**).
            - Também se observam colinearidades estruturais entre preditores (como `veil-color` × `gill-attachment` = **`0,955`** e `ring-type` × `odor`), reforçando a necessidade de `drop_first=True` no *One-Hot Encoding* e regularização L2 na Regressão Logística.
            """
        )

        with st.expander("📋 Ver Tabela Completa do Ranking Qui-Quadrado e V de Cramér (22 Atributos)"):
            df_exibicao = pd.DataFrame(
                {
                    "Atributo (Código)": ranking_chi2["codigo_coluna"],
                    "Nome em Português": ranking_chi2["atributo_pt"],
                    "Categorias Únicas": ranking_chi2["categorias_unicas"],
                    "Categorias 100% Puras": ranking_chi2["categorias_100_puras"],
                    "Qui-Quadrado (χ²)": ranking_chi2["chi2"].map(lambda v: f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")),
                    "V de Cramér": ranking_chi2["v_cramer"].map(lambda v: f"{v:.3f}".replace(".", ",")),
                    "Significância (p)": ranking_chi2["p_valor"].map(lambda p: "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")),
                    "Poder Separador": ranking_chi2["poder_separador"],
                }
            )
            st.dataframe(df_exibicao, width="stretch", hide_index=True)


def secao_simulador_preditivo(
    artefatos: dict[str, Any],
    categorias_reais: dict[str, list[str]],
) -> None:
    """6.3. Simulador Preditivo em duas colunas com SVG vetorial em tempo real e inferência .pkl."""
    _renderizar_banner_topo(
        kicker="Inferência em Produção • Regressão Logística + StandardScaler",
        titulo="Simulador Preditivo em Tempo Real (O Oráculo)",
        subtitulo=(
            "Configure os atributos sensoriais e morfológicos na coluna esquerda, acompanhe a anatomia botânica "
            "em SVG na coluna direita e execute o pipeline completo de 95 variáveis padronizadas."
        ),
    )

    feature_defaults: dict[str, str] = artefatos["feature_defaults"]
    col_esq, col_dir = st.columns([1.06, 1.0], gap="large")

    selecoes_usuario: dict[str, str] = {}

    with col_esq:
        st.subheader("1. Atributos Físicos e Sensoriais")
        st.caption(
            "Os códigos originais do CSV são preservados junto ao rótulo em português. "
            "Atributos não exibidos são completados automaticamente pela moda do treino (`feature_defaults.pkl`)."
        )

        # Atalhos opcionais de perfis reais do dataset para facilitar validação didática
        p_col1, p_col2, p_col3 = st.columns(3)
        if p_col1.button("🌿 Exemplo Comestível", width="stretch"):
            st.session_state["sim_odor"] = formatar_rotulo_opcao("odor", "a")
            st.session_state["sim_spore-print-color"] = formatar_rotulo_opcao("spore-print-color", "n")
            st.session_state["sim_gill-color"] = formatar_rotulo_opcao("gill-color", "n")
            st.session_state["sim_cap-shape"] = formatar_rotulo_opcao("cap-shape", "x")
            st.session_state["sim_cap-color"] = formatar_rotulo_opcao("cap-color", "y")
        if p_col2.button("☠️ Exemplo Venenoso", width="stretch"):
            st.session_state["sim_odor"] = formatar_rotulo_opcao("odor", "f")
            st.session_state["sim_spore-print-color"] = formatar_rotulo_opcao("spore-print-color", "h")
            st.session_state["sim_gill-color"] = formatar_rotulo_opcao("gill-color", "b")
            st.session_state["sim_cap-shape"] = formatar_rotulo_opcao("cap-shape", "x")
            st.session_state["sim_cap-color"] = formatar_rotulo_opcao("cap-color", "e")
        if p_col3.button("🔄 Padrão (Moda)", width="stretch"):
            for col_p in SIMULATOR_PRIMARY_FEATURES:
                st.session_state[f"sim_{col_p}"] = formatar_rotulo_opcao(
                    col_p, feature_defaults[col_p]
                )

        # Seletores principais obrigatórios (odor, spore-print-color, gill-color, cap-shape, cap-color)
        for col in SIMULATOR_PRIMARY_FEATURES:
            opcoes_codigos = categorias_reais[col]
            opcoes_formatadas = [formatar_rotulo_opcao(col, c) for c in opcoes_codigos]
            cod_padrao = feature_defaults[col]
            rotulo_padrao = formatar_rotulo_opcao(col, cod_padrao)
            idx_padrao = (
                opcoes_formatadas.index(rotulo_padrao)
                if rotulo_padrao in opcoes_formatadas
                else 0
            )
            chave_widget = f"sim_{col}"
            escolha = st.selectbox(
                f"{traduzir_atributo(col)} (`{col}`)",
                options=opcoes_formatadas,
                index=idx_padrao,
                key=chave_widget,
                help=FEATURE_DESCRIPTIONS_PT.get(col, ""),
            )
            selecoes_usuario[col] = extrair_codigo_opcao(escolha)

        with st.expander("⚙️ Atributos Morfológicos Complementares (16 variáveis — padrão: moda do treino)"):
            personalizar_extras = st.checkbox(
                "Personalizar manualmente os 16 atributos secundários (se desmarcado, usa `feature_defaults.pkl`)",
                value=False,
            )
            if personalizar_extras:
                sub_esq, sub_dir = st.columns(2)
                for idx_s, col_s in enumerate(SIMULATOR_SECONDARY_FEATURES):
                    alvo_col = sub_esq if idx_s % 2 == 0 else sub_dir
                    opcoes_s = [formatar_rotulo_opcao(col_s, c) for c in categorias_reais[col_s]]
                    rot_padrao_s = formatar_rotulo_opcao(col_s, feature_defaults[col_s])
                    idx_s_padrao = opcoes_s.index(rot_padrao_s) if rot_padrao_s in opcoes_s else 0
                    escolha_s = alvo_col.selectbox(
                        f"{traduzir_atributo(col_s)} (`{col_s}`)",
                        options=opcoes_s,
                        index=idx_s_padrao,
                        key=f"sim_sec_{col_s}",
                    )
                    selecoes_usuario[col_s] = extrair_codigo_opcao(escolha_s)
            else:
                resumo_moda = ", ".join(
                    f"`{c}`={feature_defaults[c]} ({traduzir_categoria(c, feature_defaults[c])})"
                    for c in SIMULATOR_SECONDARY_FEATURES
                )
                st.caption(f"**Valores preenchidos pela moda do treino:** {resumo_moda}.")

        with st.container(border=True):
            st.markdown("**🛡️ Calibração do Limiar de Segurança Sanitária**")
            limiar_corte = (
                st.slider(
                    "🎯 Limiar de Alerta Sanitário (%)",
                    min_value=5,
                    max_value=95,
                    value=50,
                    step=5,
                    key="sim_limiar_corte",
                    help=(
                        "Define a sensibilidade do modelo de Regressão Logística. "
                        "Valores mais baixos tornam o modelo ultra-conservador."
                    ),
                )
                / 100.0
            )

        avaliar_clicado = st.button(
            "🔮 Avaliar Cogumelo com o Oráculo",
            type="primary",
            width="stretch",
        )

    with col_dir:
        st.subheader("2. Anatomia Vetorial em Tempo Real & Veredito")
        svg_dinamico = gerar_svg_cogumelo(
            cor_chapeu=selecoes_usuario.get("cap-color", feature_defaults["cap-color"]),
            cor_lamelas=selecoes_usuario.get("gill-color", feature_defaults["gill-color"]),
            cor_esporos=selecoes_usuario.get(
                "spore-print-color", feature_defaults["spore-print-color"]
            ),
            formato_chapeu=selecoes_usuario.get("cap-shape", feature_defaults["cap-shape"]),
        )
        renderizar_html_seguro(svg_dinamico)

        if avaliar_clicado:
            try:
                resultado = executar_predicao_oraculo(
                    selecoes_usuario=selecoes_usuario,
                    artefatos=artefatos,
                    categorias_validas=categorias_reais,
                    limiar=limiar_corte,
                )
                st.session_state["ultimo_resultado_oraculo"] = resultado
                st.session_state["ultimas_selecoes_oraculo"] = dict(selecoes_usuario)
            except Exception as exc:
                st.error(f"Não foi possível concluir a inferência: {exc}")

        resultado_salvo = st.session_state.get("ultimo_resultado_oraculo")
        selecoes_salvas = st.session_state.get("ultimas_selecoes_oraculo")

        if resultado_salvo is None:
            st.info(
                "Ajuste os seletores ao lado e clique em **“🔮 Avaliar Cogumelo com o Oráculo”** "
                "para executar a inferência probabilística."
            )
        else:
            if selecoes_salvas != selecoes_usuario:
                st.warning(
                    "Os seletores foram alterados desde a última avaliação. "
                    "Clique novamente em **“🔮 Avaliar Cogumelo com o Oráculo”** para atualizar o veredito."
                )

            # Reaplica o limiar calibrado em tempo real sobre a probabilidade contínua P(y=1)
            prob_ven = float(resultado_salvo["prob_venenoso"])
            prob_com = float(resultado_salvo["prob_comestivel"])
            classe_predita = 1 if prob_ven >= limiar_corte else 0
            eh_venenoso = classe_predita == 1
            prob_classe = prob_ven if eh_venenoso else prob_com
            nota_limiar = (
                f"Com o limiar calibrado em <strong>{limiar_corte * 100:.0f}%</strong>, "
                "qualquer amostra com probabilidade de toxicidade igual ou superior a este valor "
                "dispara o Alerta Sanitário de Cogumelo Venenoso."
            )

            if eh_venenoso:
                renderizar_html_seguro(
                    f"""
                    <div class="verdict-card-poison">
                    <div class="verdict-title-poison">🔴 VENENOSO (ALERTA LETAL!) ☠️</div>
                    <p class="verdict-body-poison">
                    Probabilidade estimada de toxicidade (Classe 1): <strong>{prob_ven * 100:.2f}%</strong>
                    (Limiar calibrado: <strong>{limiar_corte * 100:.0f}%</strong>).<br>
                    <strong>Risco Sanitário Alto:</strong> Perfil compatível com espécies tóxicas ou acima do limiar de segurança definido.<br><br>
                    <em>{nota_limiar}</em>
                    </p>
                    </div>
                    """
                )
            else:
                renderizar_html_seguro(
                    f"""
                    <div class="verdict-card-safe">
                    <div class="verdict-title-safe">🟢 COMESTÍVEL (SEGURO)</div>
                    <p class="verdict-body-safe">
                    Probabilidade estimada da classe Comestível (Classe 0): <strong>{prob_com * 100:.2f}%</strong>
                    (Probabilidade residual de toxicidade: <strong>{prob_ven * 100:.2f}%</strong> | Limiar calibrado: <strong>{limiar_corte * 100:.0f}%</strong>).<br><br>
                    <em>{nota_limiar}</em>
                    </p>
                    </div>
                    """
                )

            st.progress(
                min(1.0, max(0.0, float(prob_classe))),
                text=(
                    f"Confiança estimada pelo modelo na classe prevista: {prob_classe * 100:.2f}% "
                    f"(Limiar: {limiar_corte * 100:.0f}% | Vetor alinhado: 95 colunas | {resultado_salvo['dummies_ativas']} dummies ativas)"
                ),
            )

            # Badges de alto impacto (destacando obrigatoriamente odor, cor dos esporos e maior peso adicional)
            mapa_imp = {item["coluna"]: item for item in resultado_salvo["impactos_ordenados"]}
            destaques_cols = ["odor", "spore-print-color", "gill-color"]
            for extra_item in resultado_salvo["impactos_ordenados"]:
                if extra_item["coluna"] not in destaques_cols and len(destaques_cols) < 4:
                    destaques_cols.append(extra_item["coluna"])

            spans_badges: list[str] = []
            for col_b in destaques_cols:
                info_b = mapa_imp[col_b]
                classe_css = (
                    "badge-danger"
                    if info_b["contribuicao_logit"] > 0.15
                    else ("badge-safe" if info_b["contribuicao_logit"] < -0.15 else "badge-neutral")
                )
                sinal = "+" if info_b["contribuicao_logit"] >= 0 else ""
                texto_b = (
                    f"{info_b['atributo_pt']}: {info_b['rotulo_opcao']} "
                    f"({sinal}{info_b['contribuicao_logit']:.2f} logit)"
                )
                spans_badges.append(
                    f'<span class="badge {classe_css}">{html.escape(texto_b)}</span>'
                )

            renderizar_html_seguro(
                f"""
                <div class="impact-heading">
                Marcadores de Alto Impacto na Decisão:
                </div>
                <div class="badge-row">{''.join(spans_badges)}</div>
                """
            )

            _renderizar_aviso_seguranca()

            with st.expander("📈 Ver Posição na Curva Sigmoide da Regressão Logística"):
                st.plotly_chart(
                    plot_curva_sigmoide(
                        logit_z=resultado_salvo["logit_z"],
                        prob_venenoso=prob_ven,
                        limiar=limiar_corte,
                    ),
                    width="stretch",
                )


def secao_benchmark_modelos(benchmark_data: dict[str, Any]) -> None:
    """6.4. Benchmark comparativo dos 6 algoritmos, matrizes 2x3 e síntese crítica."""
    _renderizar_banner_topo(
        kicker="Avaliação Experimental • Split 70/30 Estratificado (random_state=42)",
        titulo="Benchmark Executivo dos Seis Algoritmos de Classificação",
        subtitulo=(
            "Todos os seis classificadores foram treinados e avaliados exatamente sobre as mesmas partições "
            "padronizadas sem vazamento de dados (5.686 amostras de treino e 2.438 amostras inéditas de teste)."
        ),
    )

    df_m: pd.DataFrame = benchmark_data["tabela_metricas"]
    resumo_split = benchmark_data["resumo_split"]
    campeoes_zero_fn = benchmark_data["modelos_zero_fn"]
    modelo_producao = benchmark_data["modelo_escolhido_producao"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Treino / Teste",
        f"{resumo_split['n_treino']:,} / {resumo_split['n_teste']:,}".replace(",", "."),
        "Split 70% / 30% estratificado",
    )
    k2.metric(
        "Espaço Codificado",
        f"{resumo_split['n_features_encoded']} colunas",
        "One-Hot (drop_first=True)",
    )
    k3.metric(
        "Modelos com 0 FN",
        f"{len(campeoes_zero_fn)} de 6",
        " • ".join(campeoes_zero_fn),
    )
    k4.metric(
        "Escolha p/ Produção",
        modelo_producao,
        "Recall 100% • Limiar calibrável",
    )

    st.subheader("Tabela Executiva de Desempenho e Eficiência Computacional")

    df_formatado = pd.DataFrame(
        {
            "Modelo": df_m["modelo"],
            "Acurácia de Treino": df_m["acuracia_treino"].map(lambda v: f"{v * 100:.2f}%".replace(".", ",")),
            "Acurácia de Teste": df_m["acuracia_teste"].map(lambda v: f"{v * 100:.2f}%".replace(".", ",")),
            "Precisão (Classe +)": df_m["precisao_p"].map(lambda v: f"{v * 100:.2f}%".replace(".", ",")),
            "Recall (Classe +)": df_m["recall_p"].map(lambda v: f"{v * 100:.2f}%".replace(".", ",")),
            "F1-Score (Classe +)": df_m["f1_p"].map(lambda v: f"{v * 100:.2f}%".replace(".", ",")),
            "Falsos Negativos (FN)": df_m["falsos_negativos"],
            "Falsos Positivos (FP)": df_m["falsos_positivos"],
            "Tempo de Treinamento (s)": df_m["tempo_treino_s"].map(lambda v: f"{v:.4f}s".replace(".", ",")),
            "Tempo de Predição (s)": df_m["tempo_predicao_s"].map(lambda v: f"{v:.4f}s".replace(".", ",")),
        }
    )
    st.dataframe(df_formatado, width="stretch", hide_index=True)

    st.plotly_chart(plot_comparativo_benchmark(df_m), width="stretch")

    st.markdown("---")
    st.subheader("Painel 2 × 3 de Matrizes de Confusão Interativas (Conjunto de Teste — 2.438 Amostras)")
    st.caption(
        "Eixo inferior: **Classe Prevista** (`Comestível` vs. `Venenoso`) | Eixo vertical: **Classe Real**. "
        "O quadrante inferior esquerdo destaca os **Falsos Negativos (FN)** — em vermelho quando FN > 0 e em verde quando FN = 0."
    )

    matrizes = benchmark_data["matrizes"]
    for linha_idx in range(2):
        cols_painel = st.columns(3, gap="medium")
        for col_idx in range(3):
            idx_m = linha_idx * 3 + col_idx
            with cols_painel[col_idx]:
                fig_cm = plot_matriz_confusao_plotly(matrizes[idx_m])
                st.plotly_chart(fig_cm, width="stretch", key=f"cm_plot_{idx_m}")

    st.markdown("---")
    st.subheader("Síntese Metodológica e Escolha do Modelo para Produção")

    s_esq, s_dir = st.columns(2, gap="large")
    with s_esq:
        st.markdown(
            f"""
            #### 1. Treino vs. Teste, Generalização e Overfitting
            - Os três modelos com **zero Falsos Negativos** medidos no teste inédito são **{', '.join(campeoes_zero_fn)}**, alcançando `100,00%` tanto no treino quanto nos `2.438` registros de teste (`gap = 0,00%`). Isso indica separabilidade estrutural real no espaço de 95 variáveis binárias, e não memorização espúria.
            - **KNN (`k=5`)** e **SVM (`kernel='rbf'`, `C=1.0`)** atingiram `99,98%` no treino e `99,88%` no teste, mas deixaram escapar **`3 Falsos Negativos`** cada (`Recall = 99,74%`) — falha crítica em triagem toxicológica.
            - **Naive Bayes (`GaussianNB`)** apresentou subajuste relativo (`93,86%` treino / `94,13%` teste), gerando **`2 Falsos Negativos`** e **`141 Falsos Positivos`**, pois sua premissa de independência condicional gaussiana é violada pelas *dummies* fortemente correlacionadas.

            #### 2. Transparência sobre Divergências Documentais
            - Na tabela numérica da Célula 41 do notebook original do repositório, `SVM (kernel RBF)` também registrou exatamente `99,88%` e `3 FN` (embora o texto descritivo da Célula 44 o mencionasse junto aos modelos 100%). A interface reporta fielmente os valores medidos no código.
            - Além disso, o parâmetro `probability=True` em `SVC` executa validação cruzada interna (*Platt scaling*), elevando o tempo de treinamento do SVM sem alterar suas predições discretas.
            """
        )

    with s_dir:
        st.markdown(
            f"""
            #### 3. Navalha de Ockham, Probabilidade Contínua e Ajuste de Limiar
            - Diante do empate técnico em segurança máxima (`Recall = 100,00%` e `0 FN`) entre **Regressão Logística**, **Árvore de Decisão** e **Random Forest**, aplicamos a **Navalha de Ockham**: descartamos a complexidade de um ensemble de 100 árvores (`Random Forest`) quando um classificador linear resolve o problema com perfeição e transparência auditável dos pesos.
            - Entre **Regressão Logística** e **Árvore de Decisão**, o modelo selecionado para produção é a **{modelo_producao}**: enquanto uma árvore pura não-podada gera folhas rígidas (`0` ou `1`) sensíveis a pequenas variações amostrais, a Regressão Logística aplica regularização L2 e entrega **probabilidades contínuas bem comportadas via função sigmoide**. Isso permite reduzir o limiar operacional abaixo de `0,50` (ex.: `0,20` ou `0,15`) caso se deseje margem adicional contra Falsos Negativos.

            #### 4. Por que interpretar 100% em Teste com Cautela Científica?
            - Um escore perfeito no conjunto de teste **não significa infalibilidade biológica no mundo real**. O dataset UCI representa chaves morfológicas tabuladas de apenas **23 espécies** de *Agaricus* e *Lepiota* da América do Norte (*Audubon Society Field Guide*).
            - Na natureza existem milhares de espécies fúngicas fora dessa distribuição (*out-of-distribution*), mutações fenotípicas, exemplares jovens ou degradados pela chuva e subjetividade humana ao julgar odor ou cor de esporos.
            """
        )


def secao_questoes_teoricas(
    auditoria: dict[str, Any],
    benchmark_data: dict[str, Any],
) -> None:
    """6.5. Respostas completas às 7 questões da Parte II do edital organizadas em 4 eixos com st.expander."""
    _renderizar_banner_topo(
        kicker="Parte II do Edital • Causalidade, Teoria e Defesa Metodológica",
        titulo="Questões Teóricas e Fundamentação de Engenharia de Machine Learning",
        subtitulo=(
            "Respostas estruturadas nos quatro eixos avaliativos oficiais do projeto, conectadas diretamente "
            "ao pipeline sem vazamento e às evidências empíricas obtidas na base mushrooms.csv."
        ),
    )

    df_m: pd.DataFrame = benchmark_data["tabela_metricas"].set_index("modelo")
    fn_knn = int(df_m.loc["KNN", "falsos_negativos"])
    fn_svm = int(df_m.loc["SVM", "falsos_negativos"])
    fn_nb = int(df_m.loc["Naive Bayes", "falsos_negativos"])
    fp_nb = int(df_m.loc["Naive Bayes", "falsos_positivos"])
    t_pred_lr = float(df_m.loc["Regressão Logística", "tempo_predicao_s"])
    t_pred_svm = float(df_m.loc["SVM", "tempo_predicao_s"])

    total_fmt = f"{auditoria['total_amostras']:,}".replace(",", ".")
    pct_com_fmt = f"{auditoria['pct_comestiveis']:.2f}".replace(".", ",")
    pct_ven_fmt = f"{auditoria['pct_venenosos']:.2f}".replace(".", ",")

    st.subheader("1. Tratamento e Premissas")
    with st.expander(
        "Questão 1 — Se o dataset fosse altamente desbalanceado, por que a Acurácia seria uma métrica mentirosa para avaliar o sucesso do projeto?",
        expanded=True,
    ):
        st.markdown(
            f"""
            Em cenários com forte desbalanceamento (por exemplo, se **99%** dos cogumelos fossem comestíveis e apenas **1%** fossem venenosos), um classificador trivial que previsse **sempre `0` (Comestível)** alcançaria **99% de Acurácia**, mas teria **Recall de 0% na classe venenosa**, gerando **100% de Falsos Negativos** nas amostras letais.

            **Conexão com o nosso pipeline real:**
            - Na auditoria de `data/mushrooms.csv` (`{total_fmt}` registros), verificamos uma distribuição bem equilibrada (**`{pct_com_fmt}%` comestíveis** vs. **`{pct_ven_fmt}%` venenosos**).
            - Ainda assim, aplicamos **divisão estratificada 70/30** (`stratify=y, random_state=42`) para preservar rigorosamente essa proporção tanto no treino (`5.686` amostras) quanto no teste (`2.438` amostras), e adotamos o **Recall da classe positiva (`1`)** e a contagem explícita de **Falsos Negativos** na matriz de confusão como critérios primários de aprovação.
            """
        )

    with st.expander(
        "Questão 2 — Para o KNN, como a falta de normalização/padronização dos dados afetaria o cálculo da distância entre os vizinhos?"
    ):
        st.markdown(
            """
            O algoritmo **KNN (*K-Nearest Neighbors*)** classifica cada nova observação calculando distâncias geométricas (como a distância Euclidiana $d(x, x') = \\sqrt{\\sum_j (x_j - x'_j)^2}$) no espaço de atributos. Quando variáveis possuem amplitudes numéricas distintas, atributos de maior escala dominam a soma quadrática e anulam a contribuição de variáveis de menor amplitude.

            **Rigor metodológico aplicado no projeto:**
            1. **Remoção de coluna constante:** Descartamos `veil-type` (variância zero, 100% `'p'`), que não agrega poder discriminativo.
            2. **Codificação One-Hot (`drop_first=True`):** Transformamos os 21 atributos nominais em **95 colunas binárias**, evitando a criação de ordens numéricas artificiais (erro comum do *Label Encoding* em variáveis nominais como `gill-color`).
            3. **Padronização após a divisão (prevenção de vazamento de dados / *Data Leakage*):** Ajustamos o `StandardScaler` **exclusivamente sobre o conjunto de treino** (`fit_transform` no treino e apenas `transform` no teste). Isso coloca cada uma das 95 *dummies* em média zero e variância unitária sem contaminar o treino com estatísticas da partição de teste, beneficiando simultaneamente **KNN**, **SVM (RBF)** e a regularização L2 da **Regressão Logística**.
            """
        )

    st.subheader("2. Arquitetura e Trade-offs")
    with st.expander(
        "Questão 3 — Nas Árvores de Decisão, como o parâmetro de profundidade máxima (max_depth) ajuda a controlar o Overfitting?"
    ):
        st.markdown(
            """
            Sem limite de profundidade (`max_depth=None`), uma **Árvore de Decisão** particiona recursivamente o espaço de atributos até atingir folhas 100% puras para casos individuais do treino. Em bases ruidosas, isso gera **sobreajuste (*overfitting*)**: acurácia de treino próxima de 100%, mas queda acentuada no conjunto de teste por memorização de ruído amostral.

            Restringir `max_depth` atua como **pré-poda estrutural**, limitando a complexidade da hipótese e obrigando cada nó a capturar padrões mais gerais e estatisticamente sustentados.

            **Evidência observada no benchmark do projeto:**
            - Na nossa base, a `DecisionTreeClassifier(criterion='gini', random_state=42)` obteve **100,00% no treino e 100,00% no teste (0 FN)** porque atributos como `odor` (`χ² = 7.659,73`) e `spore-print-color` (`χ² = 4.602,03`) criam partições biológicas quase determinísticas em poucos níveis. Mesmo assim, em ambiente produtivo sujeito a erros de digitação ou observação em campo, uma árvore única sem controle de complexidade permanece mais vulnerável a cortes abruptos do que um modelo linear regularizado.
            """
        )

    with st.expander(
        "Questão 4 — Por que o Random Forest costuma ser mais robusto a ruídos do que uma única Árvore de Decisão?"
    ):
        st.markdown(
            """
            Uma única Árvore de Decisão possui **alta variância**: pequenas alterações nos dados de treino podem mudar a escolha do atributo raiz e alterar toda a topologia da árvore.

            O **Random Forest** mitiga essa instabilidade combinando dois mecanismos de diversificação:
            1. **Bagging (*Bootstrap Aggregating*):** treina múltiplas árvores independentes sobre subamostras aleatórias com reposição do conjunto de treino;
            2. **Amostragem aleatória de atributos (*Feature Subsampling*):** em cada divisão de nó, avalia apenas um subconjunto aleatório das 95 colunas codificadas, impedindo que todas as árvores dependam identicamente do mesmo atributo dominante.

            Ao agregar as predições por votação majoritária, erros idiossincráticos e ruídos locais se cancelam estatisticamente. No nosso benchmark, o `RandomForestClassifier(random_state=42)` também atingiu **100,00% de Recall e 0 FN**, porém com custo de treinamento e latência de predição superiores aos da Regressão Logística e da Árvore simples.
            """
        )

    st.subheader("3. Interpretação de Performance")
    with st.expander(
        "Questão 5 — Analisando a Matriz de Confusão, o que é pior para o seu problema específico: um Falso Positivo ou um Falso Negativo? Justifique com base no negócio."
    ):
        st.markdown(
            f"""
            O **Falso Negativo (FN — Erro Tipo II)** é drasticamente mais grave e inaceitável neste domínio:
            - **Falso Positivo (FP — Erro Tipo I):** um cogumelo comestível (`0`) é rotulado como venenoso (`1`). O impacto restringe-se ao descarte preventivo de um espécime seguro (ex.: o **Naive Bayes** gerou `{fp_nb}` FPs no teste).
            - **Falso Negativo (FN — Erro Tipo II):** um cogumelo **venenoso (`1`)** é classificado como **comestível (`0`)**, expondo uma pessoa ao risco real de intoxicação severa ou óbito.

            **Comparação direta entre os 6 modelos avaliados na Matriz de Confusão (2.438 amostras de teste):**
            - **Regressão Logística, Árvore de Decisão e Random Forest:** `0 FN` e `0 FP` (`Recall = 100,00%`);
            - **KNN (`n_neighbors=5`) e SVM (`kernel='rbf'`):** `{fn_knn} FN` e `{fn_svm} FN`, respectivamente (`Recall = 99,74%`) — apesar da acurácia aparente de `99,88%`, três cogumelos tóxicos passariam despercebidos;
            - **Naive Bayes (`GaussianNB`):** `{fn_nb} FN` e `{fp_nb} FP` (`Recall = 99,83%`, `Acurácia = 94,13%`).

            Por isso, o **Recall da classe positiva** ($\\text{{Recall}} = \\frac{{VP}}{{VP + FN}}$) governa nossa seleção de modelos.
            """
        )

    with st.expander(
        "Questão 6 — Expliquem o que o F1-Score nos diz que a Acurácia não consegue mostrar."
    ):
        st.markdown(
            """
            Enquanto a **Acurácia** soma indistintamente Verdadeiros Positivos e Verdadeiros Negativos ($\\frac{VP + VN}{Total}$), podendo mascarar falhas severas na classe de alerta, o **F1-Score** calcula a **média harmônica** entre a **Precisão** ($\\frac{VP}{VP + FP}$) e o **Recall** ($\\frac{VP}{VP + FN}$) da classe positiva (`1` — Venenoso):

            $$F_1 = 2 \\cdot \\frac{\\text{Precisão} \\cdot \\text{Recall}}{\\text{Precisão} + \\text{Recall}}$$

            Por ser uma média harmônica, o F1-Score penaliza fortemente modelos desequilibrados: se um algoritmo obtiver Recall alto às custas de um excesso de alarmes falsos (baixa Precisão) — como ocorreu no **Naive Bayes** (`Recall = 99,83%`, mas `Precisão = 89,27%`, reduzindo o `F1-Score` para `94,25%`) — ou se obtiver alta Precisão deixando escapar casos tóxicos (baixo Recall), o F1-Score evidencia imediatamente esse compromisso que a acurácia simples oculta.
            """
        )

    st.subheader("4. Decisão Estratégica")
    t_lr_fmt = f"{t_pred_lr:.4f}".replace(".", ",")
    t_svm_fmt = f"{t_pred_svm:.4f}".replace(".", ",")
    with st.expander(
        "Questão 7 — Considerando a Navalha de Ockham, se a Regressão Logística teve 92% de acurácia e o SVM teve 93%, qual você recomendaria para produção em tempo real? Justifique."
    ):
        st.markdown(
            f"""
            Sob o princípio metodológico da **Navalha de Ockham** (*entre hipóteses de eficácia comparável, deve-se preferir a mais parcimoniosa e auditável*), a recomendação estratégica para produção em tempo real — desde que calibrada para não elevar Falsos Negativos — é a **Regressão Logística**, pelos seguintes fundamentos técnicos:

            1. **Latência em tempo real e escalabilidade:** A inferência da Regressão Logística resume-se a um produto escalar $z = w^\\top x + b$ seguido da função sigmoide, enquanto o SVM com kernel RBF precisa avaliar distâncias exponenciais contra centenas de vetores de suporte. No nosso experimento real, a Regressão Logística executou a predição das 2.438 amostras em **`{t_lr_fmt}s`**, contra **`{t_svm_fmt}s`** do SVM RBF (dezenas de vezes mais rápida).
            2. **Probabilidades nativas e calibração de limiar sanitário:** Ao contrário do hiperplano geométrico do SVM (que depende de calibração pós-hoc custosa), a Regressão Logística entrega probabilidades contínuas nativas. Mesmo num cenário hipotético de 92% vs. 93% no corte padrão de `0,50`, a equipe técnica pode **reduzir o limiar de alerta** (ex.: para `0,20`) na Regressão Logística para priorizar o **Recall da classe venenosa**.
            3. **Interpretabilidade e auditoria:** Cada uma das 95 variáveis codificadas possui um peso linear explícito ($w_j$), permitindo rastrear exatamente por que um espécime recebeu alerta tóxico (como demonstrado nos *badges* de logit do nosso Simulador).
            4. **Resultado empírico no projeto real:** Em `mushrooms.csv`, a **Regressão Logística** não apenas é mais leve e interpretável, como **superou o SVM RBF** no teste (`100,00%` e `0 FN` contra `99,88%` e `{fn_svm} FN` do SVM).
            5. **Limite em uso real:** Ressalta-se que nenhum modelo treinado sobre este catálogo acadêmico substitui identificação taxonômica especializada em campo nem autoriza o consumo humano de fungos silvestres.
            """
        )
