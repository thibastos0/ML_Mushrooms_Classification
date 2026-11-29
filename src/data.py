"""Carregamento, dicionários em português, auditoria e estatísticas da base de cogumelos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "mushrooms.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

TARGET_COL = "class"
CONSTANT_COL = "veil-type"

EXPECTED_COLUMNS: list[str] = [
    "class",
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]

FEATURE_COLUMNS_21: list[str] = [
    col for col in EXPECTED_COLUMNS if col not in (TARGET_COL, CONSTANT_COL)
]

TARGET_MAP: dict[str, int] = {"e": 0, "p": 1}
TARGET_LABELS_PT: dict[str, str] = {
    "e": "Comestível (Seguro na base)",
    "p": "Venenoso (Alerta Sanitário)",
}

FEATURE_LABELS_PT: dict[str, str] = {
    "class": "Classe (Edibilidade)",
    "cap-shape": "Formato do Chapéu",
    "cap-surface": "Superfície do Chapéu",
    "cap-color": "Cor do Chapéu (Copa)",
    "bruises": "Manchas / Machucados ao Toque",
    "odor": "Odor (Cheiro)",
    "gill-attachment": "Fixação das Lamelas",
    "gill-spacing": "Espaçamento das Lamelas",
    "gill-size": "Tamanho das Lamelas",
    "gill-color": "Cor das Lamelas",
    "stalk-shape": "Formato da Haste (Estipe)",
    "stalk-root": "Raiz da Haste (Estipe)",
    "stalk-surface-above-ring": "Superfície da Haste Acima do Anel",
    "stalk-surface-below-ring": "Superfície da Haste Abaixo do Anel",
    "stalk-color-above-ring": "Cor da Haste Acima do Anel",
    "stalk-color-below-ring": "Cor da Haste Abaixo do Anel",
    "veil-type": "Tipo de Véu (Constante)",
    "veil-color": "Cor do Véu",
    "ring-number": "Quantidade de Anéis",
    "ring-type": "Tipo de Anel",
    "spore-print-color": "Cor da Impressão de Esporos",
    "population": "População / Agrupamento",
    "habitat": "Habitat Natural",
}

FEATURE_DESCRIPTIONS_PT: dict[str, str] = {
    "class": "Variável alvo binária: e = comestível (0), p = venenoso (1).",
    "cap-shape": "Geometria anatômica superior do píleo (chapéu do cogumelo).",
    "cap-surface": "Textura superficial observada no topo do chapéu.",
    "cap-color": "Coloração predominante da copa/chapéu (atributo visual com forte sobreposição entre classes).",
    "bruises": "Indica oxidação/mancha visível quando o tecido fúngico é pressionado.",
    "odor": "Principal marcador químico/sensorial de separação entre espécies seguras e tóxicas.",
    "gill-attachment": "Modo como as lamelas inferiores se conectam à haste.",
    "gill-spacing": "Densidade linear entre as lamelas sob o chapéu.",
    "gill-size": "Largura estrutural das lamelas.",
    "gill-color": "Coloração das lamelas sob o chapéu (atributo de maior cardinalidade: 12 categorias).",
    "stalk-shape": "Comportamento da espessura da haste em direção à base.",
    "stalk-root": "Morfologia basal do estipe (possui 2.480 registros '?' tratados como categoria nominal).",
    "stalk-surface-above-ring": "Textura da haste na região superior ao anel.",
    "stalk-surface-below-ring": "Textura da haste na região inferior ao anel.",
    "stalk-color-above-ring": "Coloração da haste acima da zona anelar.",
    "stalk-color-below-ring": "Coloração da haste abaixo da zona anelar.",
    "veil-type": "Tipo de membrana de proteção; assume apenas 'p' (parcial) nos 8.124 registros.",
    "veil-color": "Coloração do véu remanescente.",
    "ring-number": "Número de anéis presentes ao redor do estipe.",
    "ring-type": "Formato morfológico do anel no caule.",
    "spore-print-color": "Cor do depósito microscópico de esporos (2º maior poder separador do estudo).",
    "population": "Padrão espacial de dispersão dos espécimes no solo.",
    "habitat": "Ecossistema ou substrato onde o cogumelo se desenvolve.",
}

CATEGORY_LABELS_PT: dict[str, dict[str, str]] = {
    "class": {
        "e": "Comestível",
        "p": "Venenoso",
    },
    "cap-shape": {
        "b": "Sino",
        "c": "Cônico",
        "x": "Convexo",
        "f": "Plano",
        "k": "Com protuberância",
        "s": "Afundado",
    },
    "cap-surface": {
        "f": "Fibroso",
        "g": "Com sulcos",
        "y": "Escamoso",
        "s": "Liso",
    },
    "cap-color": {
        "n": "Marrom",
        "b": "Bege claro",
        "c": "Canela",
        "g": "Cinza",
        "r": "Verde",
        "p": "Rosa",
        "u": "Roxo",
        "e": "Vermelho",
        "w": "Branco",
        "y": "Amarelo",
    },
    "bruises": {
        "t": "Sim (Com manchas)",
        "f": "Não (Sem manchas)",
    },
    "odor": {
        "a": "Amêndoa",
        "l": "Anis",
        "c": "Creosoto / Alcatrão",
        "y": "Peixe",
        "f": "Fétido / Ruim",
        "m": "Mofado",
        "n": "Nenhum",
        "p": "Pungente / Forte",
        "s": "Picante / Especiarias",
    },
    "gill-attachment": {
        "a": "Ligada (Aderida)",
        "d": "Descendente",
        "f": "Livre",
        "n": "Chanfrada",
    },
    "gill-spacing": {
        "c": "Próximas",
        "w": "Amontoadas",
        "d": "Distantes",
    },
    "gill-size": {
        "b": "Largas",
        "n": "Estreitas",
    },
    "gill-color": {
        "k": "Preto",
        "n": "Marrom",
        "b": "Bege claro",
        "h": "Chocolate",
        "g": "Cinza",
        "r": "Verde",
        "o": "Laranja",
        "p": "Rosa",
        "u": "Roxo",
        "e": "Vermelho",
        "w": "Branco",
        "y": "Amarelo",
    },
    "stalk-shape": {
        "e": "Alargando na base",
        "t": "Estreitando na base",
    },
    "stalk-root": {
        "b": "Bulbosa",
        "c": "Clava",
        "u": "Taça",
        "e": "Igual / Uniforme",
        "z": "Rizomorfos",
        "r": "Enraizada",
        "?": "Não identificada (Ausente na coleta)",
    },
    "stalk-surface-above-ring": {
        "f": "Fibroso",
        "y": "Escamoso",
        "k": "Sedoso",
        "s": "Liso",
    },
    "stalk-surface-below-ring": {
        "f": "Fibroso",
        "y": "Escamoso",
        "k": "Sedoso",
        "s": "Liso",
    },
    "stalk-color-above-ring": {
        "n": "Marrom",
        "b": "Bege claro",
        "c": "Canela",
        "g": "Cinza",
        "o": "Laranja",
        "p": "Rosa",
        "e": "Vermelho",
        "w": "Branco",
        "y": "Amarelo",
    },
    "stalk-color-below-ring": {
        "n": "Marrom",
        "b": "Bege claro",
        "c": "Canela",
        "g": "Cinza",
        "o": "Laranja",
        "p": "Rosa",
        "e": "Vermelho",
        "w": "Branco",
        "y": "Amarelo",
    },
    "veil-type": {
        "p": "Parcial",
        "u": "Universal",
    },
    "veil-color": {
        "n": "Marrom",
        "o": "Laranja",
        "w": "Branco",
        "y": "Amarelo",
    },
    "ring-number": {
        "n": "Nenhum",
        "o": "Um anel",
        "t": "Dois anéis",
    },
    "ring-type": {
        "c": "Teia de aranha",
        "e": "Evanescente",
        "f": "Alargado",
        "l": "Grande",
        "n": "Nenhum",
        "p": "Pendente",
        "s": "Embainhado",
        "z": "Em zona",
    },
    "spore-print-color": {
        "k": "Preto",
        "n": "Marrom",
        "b": "Bege claro",
        "h": "Chocolate",
        "r": "Verde",
        "o": "Laranja",
        "u": "Roxo",
        "w": "Branco",
        "y": "Amarelo",
    },
    "population": {
        "a": "Abundante",
        "c": "Aglomerada",
        "n": "Numerosa",
        "s": "Dispersa",
        "v": "Vários indivíduos",
        "y": "Solitária",
    },
    "habitat": {
        "g": "Gramados / Relvas",
        "l": "Folhas secas",
        "m": "Prados / Pastos",
        "p": "Caminhos / Trilhas",
        "u": "Urbano",
        "w": "Terreno baldio / Resíduos",
        "d": "Bosques / Florestas",
    },
}

# Paleta botânica realista (cor base, iluminação e sombra) para os códigos cromáticos do dataset
BOTANICAL_COLOR_MAP: dict[str, dict[str, str]] = {
    "n": {"nome": "Marrom", "hex": "#8B5A2B", "light": "#B8824C", "dark": "#5A3818"},
    "b": {"nome": "Bege claro", "hex": "#DEC499", "light": "#F2DFBF", "dark": "#A88D63"},
    "c": {"nome": "Canela", "hex": "#B86B35", "light": "#D98E57", "dark": "#7F441C"},
    "g": {"nome": "Cinza", "hex": "#8C9398", "light": "#B6BDC2", "dark": "#596066"},
    "r": {"nome": "Verde", "hex": "#4E8B57", "light": "#76B57F", "dark": "#2F5B36"},
    "p": {"nome": "Rosa", "hex": "#D98CA3", "light": "#F0B6C8", "dark": "#9E586E"},
    "u": {"nome": "Roxo", "hex": "#7D5295", "light": "#A77BC0", "dark": "#4E2E61"},
    "e": {"nome": "Vermelho", "hex": "#C83E37", "light": "#E86A63", "dark": "#87201B"},
    "w": {"nome": "Branco", "hex": "#F2F0E8", "light": "#FFFFFF", "dark": "#B8B4A6"},
    "y": {"nome": "Amarelo", "hex": "#E2B93B", "light": "#F7D768", "dark": "#A38018"},
    "k": {"nome": "Preto", "hex": "#2B2D2F", "light": "#505458", "dark": "#141517"},
    "h": {"nome": "Chocolate", "hex": "#5C3317", "light": "#85512D", "dark": "#381D0B"},
    "o": {"nome": "Laranja", "hex": "#D97A2B", "light": "#F2A159", "dark": "#964E13"},
}

SIMULATOR_PRIMARY_FEATURES: list[str] = [
    "odor",
    "spore-print-color",
    "gill-color",
    "cap-shape",
    "cap-color",
]

SIMULATOR_SECONDARY_FEATURES: list[str] = [
    col for col in FEATURE_COLUMNS_21 if col not in SIMULATOR_PRIMARY_FEATURES
]


def traduzir_atributo(coluna: str) -> str:
    """Retorna o nome amigável em português para uma coluna do dataset."""
    return FEATURE_LABELS_PT.get(coluna, coluna)


def traduzir_categoria(coluna: str, codigo: str) -> str:
    """Retorna o nome em português para o código de uma variável categórica."""
    return CATEGORY_LABELS_PT.get(coluna, {}).get(str(codigo), f"Código '{codigo}'")


def formatar_rotulo_opcao(coluna: str, codigo: str) -> str:
    """Formata a opção no padrão 'codigo - Rótulo em Português'."""
    return f"{codigo} - {traduzir_categoria(coluna, codigo)}"


def extrair_codigo_opcao(rotulo_formatado: str) -> str:
    """Extrai o código original a partir do rótulo 'codigo - Descrição'."""
    if not isinstance(rotulo_formatado, str) or not rotulo_formatado.strip():
        raise ValueError("Opção de atributo vazia ou inválida.")
    return rotulo_formatado.split(" - ", maxsplit=1)[0].strip()


def carregar_dados(caminho: Path | str = DATA_PATH) -> pd.DataFrame:
    """Carrega e valida rigorosamente o arquivo data/mushrooms.csv."""
    csv_path = Path(caminho)
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(
            f"Arquivo de dados não encontrado em '{csv_path}'. "
            "Verifique se 'data/mushrooms.csv' está presente na raiz do repositório."
        )

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    if df.empty:
        raise ValueError("O arquivo 'data/mushrooms.csv' está vazio.")

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Coluna alvo obrigatória '{TARGET_COL}' não encontrada no CSV."
        )

    colunas_faltantes = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    colunas_extras = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if colunas_faltantes or colunas_extras:
        raise ValueError(
            "Estrutura de colunas inválida em 'data/mushrooms.csv'. "
            f"Faltantes: {colunas_faltantes}; Extras: {colunas_extras}."
        )

    # Ordena na sequência canônica e remove espaços acidentais nas bordas
    df = df[EXPECTED_COLUMNS].apply(lambda col: col.str.strip())

    # Validação explícita contra campos vazios sem tratamento
    mascara_vazios = df == ""
    if mascara_vazios.any().any():
        colunas_com_vazio = mascara_vazios.sum()
        detalhes = colunas_com_vazio[colunas_com_vazio > 0].to_dict()
        raise ValueError(
            f"Foram detectados campos vazios não tratados nas colunas: {detalhes}."
        )

    valores_alvo_invalidos = set(df[TARGET_COL].unique()) - set(TARGET_MAP.keys())
    if valores_alvo_invalidos:
        raise ValueError(
            f"Valores inesperados na coluna '{TARGET_COL}': {valores_alvo_invalidos}. "
            "Esperado apenas 'e' e 'p'."
        )

    return df


def obter_categorias_reais_por_coluna(df: pd.DataFrame) -> dict[str, list[str]]:
    """Lista ordenada dos códigos reais presentes no CSV para cada uma das 21 features úteis."""
    categorias: dict[str, list[str]] = {}
    for col in FEATURE_COLUMNS_21:
        unicos = sorted(df[col].dropna().unique().tolist())
        if not unicos:
            raise ValueError(f"A coluna '{col}' não possui categorias válidas.")
        categorias[col] = unicos
    return categorias


def auditar_base_dados(df: pd.DataFrame) -> dict[str, Any]:
    """Gera o resumo executivo e de qualidade de dados da base carregada."""
    total = int(len(df))
    qtd_comestiveis = int((df[TARGET_COL] == "e").sum())
    qtd_venenosos = int((df[TARGET_COL] == "p").sum())
    colunas_constantes = [c for c in df.columns if df[c].nunique() == 1]
    interrogacoes_stalk_root = int((df["stalk-root"] == "?").sum())

    return {
        "total_amostras": total,
        "total_colunas": int(df.shape[1]),
        "atributos_preditivos_originais": int(df.shape[1] - 1),
        "atributos_uteis": int(len(FEATURE_COLUMNS_21)),
        "colunas_constantes": colunas_constantes,
        "qtd_comestiveis": qtd_comestiveis,
        "qtd_venenosos": qtd_venenosos,
        "pct_comestiveis": (qtd_comestiveis / total) * 100.0,
        "pct_venenosos": (qtd_venenosos / total) * 100.0,
        "duplicados": int(df.duplicated().sum()),
        "nulos_nativos": int(df.isna().sum().sum()),
        "interrogacoes_stalk_root": interrogacoes_stalk_root,
        "pct_interrogacoes_stalk_root": (interrogacoes_stalk_root / total) * 100.0,
    }


def cramers_v_corrigido(var1: pd.Series, var2: pd.Series) -> float:
    """Calcula o V de Cramér com correção de viés de Bergsma (conforme notebook do projeto)."""
    tabela = pd.crosstab(var1, var2)
    chi2, _, _, _ = chi2_contingency(tabela)
    n = float(tabela.to_numpy().sum())
    if n <= 1:
        return 0.0
    r, k = tabela.shape
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    min_dim = min(k_corr - 1, r_corr - 1)
    if min_dim <= 0:
        return 0.0
    return float(np.sqrt(phi2_corr / min_dim))


def calcular_ranking_qui_quadrado(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula o teste Qui-Quadrado e o V de Cramér de todas as 22 features contra 'class'."""
    registros: list[dict[str, Any]] = []
    for col in EXPECTED_COLUMNS:
        if col == TARGET_COL:
            continue
        num_unique = int(df[col].nunique())
        tabela = pd.crosstab(df[col], df[TARGET_COL])
        chi2, p_val, dof, _ = chi2_contingency(tabela)

        cat_puras = int(((tabela.get("e", 0) == 0) | (tabela.get("p", 0) == 0)).sum())
        v_cramer = cramers_v_corrigido(df[col], df[TARGET_COL])

        if num_unique == 1:
            poder = "Nulo (Constante)"
        elif chi2 > 3000:
            poder = "Extremamente Alto"
        elif chi2 > 1000:
            poder = "Alto"
        else:
            poder = "Médio / Baixo"

        registros.append(
            {
                "codigo_coluna": col,
                "atributo_pt": traduzir_atributo(col),
                "categorias_unicas": num_unique,
                "categorias_100_puras": cat_puras,
                "chi2": float(chi2),
                "p_valor": float(p_val),
                "graus_liberdade": int(dof),
                "v_cramer": float(v_cramer),
                "poder_separador": poder,
            }
        )

    return (
        pd.DataFrame(registros)
        .sort_values(by="chi2", ascending=False)
        .reset_index(drop=True)
    )


def calcular_detalhes_atributo(df: pd.DataFrame, coluna: str) -> dict[str, Any]:
    """Extrai contingência detalhada, pureza por categoria e teste Qui-Quadrado de um atributo."""
    if coluna not in df.columns or coluna == TARGET_COL:
        raise ValueError(f"Coluna '{coluna}' inválida para análise bivariada.")

    tabela = pd.crosstab(df[coluna], df[TARGET_COL]).reindex(columns=["e", "p"], fill_value=0)
    chi2, p_val, dof, _ = chi2_contingency(tabela)
    v_cramer = cramers_v_corrigido(df[coluna], df[TARGET_COL])

    linhas: list[dict[str, Any]] = []
    for codigo, row in tabela.iterrows():
        qtd_e = int(row["e"])
        qtd_p = int(row["p"])
        total_cat = qtd_e + qtd_p
        pct_e = (qtd_e / total_cat * 100.0) if total_cat else 0.0
        pct_p = (qtd_p / total_cat * 100.0) if total_cat else 0.0
        pura = qtd_e == 0 or qtd_p == 0
        classe_pura = (
            "100% Venenoso"
            if (pura and qtd_p > 0)
            else ("100% Comestível" if (pura and qtd_e > 0) else "Ambígua / Mista")
        )
        linhas.append(
            {
                "codigo": str(codigo),
                "nome_pt": traduzir_categoria(coluna, str(codigo)),
                "rotulo": formatar_rotulo_opcao(coluna, str(codigo)),
                "comestivel_e": qtd_e,
                "venenoso_p": qtd_p,
                "total": total_cat,
                "pct_comestivel": pct_e,
                "pct_venenoso": pct_p,
                "categoria_pura": pura,
                "perfil_pureza": classe_pura,
            }
        )

    df_dist = pd.DataFrame(linhas).sort_values(by="total", ascending=False).reset_index(drop=True)
    return {
        "coluna": coluna,
        "nome_pt": traduzir_atributo(coluna),
        "descricao_pt": FEATURE_DESCRIPTIONS_PT.get(coluna, ""),
        "chi2": float(chi2),
        "p_valor": float(p_val),
        "dof": int(dof),
        "v_cramer": float(v_cramer),
        "qtd_categorias": int(len(df_dist)),
        "qtd_categorias_puras": int(df_dist["categoria_pura"].sum()),
        "distribuicao": df_dist,
    }


def calcular_matriz_cramers_v(df: pd.DataFrame, incluir_constante: bool = True) -> pd.DataFrame:
    """Gera a matriz simétrica do V de Cramér (com correção de viés) entre as variáveis categóricas."""
    colunas = (
        EXPECTED_COLUMNS
        if incluir_constante
        else [c for c in EXPECTED_COLUMNS if c != CONSTANT_COL]
    )
    n_cols = len(colunas)
    matriz = np.zeros((n_cols, n_cols), dtype=float)

    for i in range(n_cols):
        col_i = colunas[i]
        # Variável constante possui associação nula com qualquer outra ( inclusive consigo mesma )
        if df[col_i].nunique() <= 1:
            matriz[i, i] = 0.0
            continue
        matriz[i, i] = 1.0
        for j in range(i + 1, n_cols):
            col_j = colunas[j]
            val = cramers_v_corrigido(df[col_i], df[col_j])
            matriz[i, j] = val
            matriz[j, i] = val

    return pd.DataFrame(matriz, index=colunas, columns=colunas)
