"""Identidade visual corporativa, renderização HTML segura, SVG vetorial dinâmico e gráficos Plotly."""

from __future__ import annotations

import html
import textwrap
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import (
    BOTANICAL_COLOR_MAP,
    CATEGORY_LABELS_PT,
    FEATURE_DESCRIPTIONS_PT,
    traduzir_atributo,
)


def renderizar_html_seguro(conteudo_html: str) -> None:
    """Ponto único e controlado para renderização de HTML/SVG/CSS na interface Streamlit."""
    limpo = "\n".join(linha.lstrip() for linha in textwrap.dedent(conteudo_html).splitlines())
    st.markdown(limpo, unsafe_allow_html=True)


def injetar_css_corporativo() -> None:
    """Injeta a folha de estilos corporativa, responsiva e compatível com modo claro e escuro."""
    css = """
    <style>
    :root {
        --surface-adaptive: rgba(148, 163, 184, 0.10);
        --surface-adaptive-strong: rgba(148, 163, 184, 0.16);
        --border-adaptive: rgba(148, 163, 184, 0.30);
        --brand-primary: #1e3a5f;
        --brand-accent: #0f766e;
        --safe-green: #2ecc71;
        --danger-red: #e74c3c;
    }

    .block-container {
        padding-top: 1.6rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1280px !important;
    }

    /* =========================================================================
       SIDEBAR CORPORATIVA (Alto contraste garantido em modo claro e modo escuro)
       ========================================================================= */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #17253b 100%) !important;
        border-right: 1px solid #334155 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span:not(.sidebar-code),
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] div[role="radiogroup"] label,
    section[data-testid="stSidebar"] div[role="radiogroup"] label div,
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        color: #f8fafc !important;
    }

    /* Corrige trechos inline <code> e .sidebar-code na barra lateral (evita texto claro em fundo claro) */
    section[data-testid="stSidebar"] code,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] code,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span.sidebar-code {
        background-color: #08101e !important;
        color: #5eead4 !important;
        border: 1px solid rgba(94, 234, 212, 0.55) !important;
        border-radius: 6px !important;
        padding: 0.10rem 0.40rem !important;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        font-size: 0.82em !important;
        font-weight: 700 !important;
    }

    /* Botão de recolher/expandir sidebar sempre visível */
    section[data-testid="stSidebar"] button {
        color: #f8fafc !important;
    }

    /* Opções do menu lateral (st.sidebar.radio) */
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.40rem !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background: #192841 !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        border-radius: 10px !important;
        padding: 0.56rem 0.80rem !important;
        transition: all 0.2s ease !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background: #1e3652 !important;
        border-color: #34d399 !important;
        transform: translateY(-2px);
    }
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, #113a39 0%, #173654 100%) !important;
        border-color: #2ecc71 !important;
        box-shadow: 0 0 0 1px rgba(46, 204, 113, 0.35) !important;
    }

    .sidebar-brand-box {
        background: #17253d !important;
        border: 1px solid rgba(148, 163, 184, 0.30) !important;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        margin-bottom: 1rem;
        color: #f8fafc !important;
    }
    .sidebar-brand-title {
        font-size: 1.14rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        margin-bottom: 0.3rem;
        color: #ffffff !important;
    }
    .sidebar-brand-sub {
        font-size: 0.83rem;
        color: #e2e8f0 !important;
        line-height: 1.45;
    }
    .sidebar-safety-box {
        background: #0d2e36 !important;
        border: 1px solid #2dd4bf !important;
        border-left: 4px solid #2dd4bf !important;
        border-radius: 12px;
        padding: 0.88rem 0.96rem;
        margin-top: 0.95rem;
        font-size: 0.83rem;
        line-height: 1.5;
        color: #f0fdfa !important;
    }
    .sidebar-alert-box {
        background: #38191e !important;
        border: 1px solid #f87171 !important;
        border-left: 4px solid #ef4444 !important;
        border-radius: 12px;
        padding: 0.85rem 0.96rem;
        margin-top: 0.78rem;
        font-size: 0.82rem;
        line-height: 1.48;
        color: #fef2f2 !important;
    }
    .sidebar-meta-line {
        display: block;
        margin-top: 0.55rem;
        padding-top: 0.5rem;
        border-top: 1px solid rgba(248, 113, 113, 0.32);
        color: #fde8e8 !important;
        font-size: 0.80rem;
    }

    /* =========================================================================
       CABEÇALHO EXECUTIVO
       ========================================================================= */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0f766e 100%);
        color: #ffffff !important;
        padding: 1.65rem 1.9rem;
        border-radius: 16px;
        box-shadow: 0 10px 26px rgba(15, 23, 42, 0.18);
        margin-bottom: 1.35rem;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .hero-kicker {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        background: rgba(255, 255, 255, 0.16);
        color: #f8fafc !important;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.78rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.22;
        color: #ffffff !important;
    }
    .hero-subtitle {
        font-size: 0.97rem;
        margin: 0;
        line-height: 1.5;
        color: #e2e8f0 !important;
    }

    /* =========================================================================
       CARDS ADAPTATIVOS (Herdam texto nativo em modo claro e escuro)
       ========================================================================= */
    .corp-card {
        background: var(--surface-adaptive);
        border: 1px solid var(--border-adaptive);
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        height: 100%;
        margin-bottom: 0.9rem;
        color: inherit;
    }
    .corp-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 22px rgba(15, 23, 42, 0.12);
    }
    .corp-card h4 {
        margin: 0 0 0.45rem 0;
        font-size: 1.04rem;
        font-weight: 700;
        color: inherit !important;
    }
    .corp-card p {
        margin: 0;
        font-size: 0.91rem;
        color: inherit !important;
        opacity: 0.92;
        line-height: 1.52;
    }

    .matrix-quad-vn { border-left: 5px solid #2ecc71; }
    .matrix-quad-vp { border-left: 5px solid #14b8a6; }
    .matrix-quad-fp { border-left: 5px solid #f59e0b; }
    .matrix-quad-fn {
        border-left: 5px solid #e74c3c;
        background: rgba(231, 76, 60, 0.11);
    }

    /* Aviso educacional de segurança (contraste travado entre fundo e texto) */
    .educational-warning {
        background: #fffbeb !important;
        border: 1px solid #f59e0b !important;
        border-left: 6px solid #d97706 !important;
        border-radius: 12px;
        padding: 0.95rem 1.2rem;
        margin: 0.85rem 0 1.2rem 0;
        color: #78350f !important;
        font-size: 0.91rem;
        line-height: 1.5;
    }
    .educational-warning strong,
    .educational-warning span {
        color: #78350f !important;
    }

    /* Cards de veredito do Oráculo (#2ecc71 e #e74c3c com cores internas travadas) */
    .verdict-card-safe {
        background: linear-gradient(145deg, #eafaf1 0%, #d5f5e3 100%) !important;
        border: 2px solid #2ecc71 !important;
        border-left: 9px solid #2ecc71 !important;
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 8px 22px rgba(46, 204, 113, 0.22);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        margin: 0.8rem 0;
    }
    .verdict-card-safe:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(46, 204, 113, 0.30);
    }
    .verdict-title-safe {
        color: #145a32 !important;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
    }
    .verdict-body-safe,
    .verdict-body-safe strong {
        color: #195933 !important;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.5;
    }

    .verdict-card-poison {
        background: linear-gradient(145deg, #fdedec 0%, #fadbd8 100%) !important;
        border: 2px solid #e74c3c !important;
        border-left: 9px solid #e74c3c !important;
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 8px 22px rgba(231, 76, 60, 0.24);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        margin: 0.8rem 0;
    }
    .verdict-card-poison:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(231, 76, 60, 0.32);
    }
    .verdict-title-poison {
        color: #78281f !important;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
    }
    .verdict-body-poison,
    .verdict-body-poison strong {
        color: #641e16 !important;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Pílulas / Badges e subtítulo de impacto */
    .impact-heading {
        margin-top: 0.55rem;
        font-size: 0.85rem;
        font-weight: 700;
        color: inherit;
        opacity: 0.95;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.55rem;
        margin-bottom: 0.45rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
        border: 1px solid transparent;
    }
    .badge-danger {
        background: #fde8e6 !important;
        color: #78281f !important;
        border-color: #e74c3c !important;
    }
    .badge-safe {
        background: #e6f9ee !important;
        color: #145a32 !important;
        border-color: #2ecc71 !important;
    }
    .badge-neutral {
        background: #e0e7ff !important;
        color: #1e3a8a !important;
        border-color: #818cf8 !important;
    }

    /* Container do SVG */
    .svg-stage {
        background: linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%) !important;
        border: 1px solid rgba(148, 163, 184, 0.40);
        border-radius: 16px;
        padding: 0.9rem;
        box-shadow: inset 0 1px 3px rgba(15, 23, 42, 0.05), 0 4px 14px rgba(15, 23, 42, 0.08);
        text-align: center;
        transition: transform 0.22s ease;
    }
    .svg-stage:hover {
        transform: translateY(-3px);
    }

    /* Métricas, Abas, Botões, Tabelas e Expanders adaptativos */
    div[data-testid="stMetric"] {
        background: var(--surface-adaptive);
        border: 1px solid var(--border-adaptive);
        border-radius: 14px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 18px rgba(15, 23, 42, 0.10);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div {
        font-size: clamp(1.22rem, 1.75vw, 1.65rem) !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: break-word !important;
    }
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] > div {
        font-size: 0.80rem !important;
        line-height: 1.32 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: break-word !important;
    }

    button[kind="primary"],
    button[kind="primary"] * {
        color: #ffffff !important;
    }
    button[kind="primary"] {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f766e 100%) !important;
        border: 1px solid rgba(45, 212, 191, 0.35) !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 6px 16px rgba(15, 118, 110, 0.25) !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease !important;
    }
    button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 22px rgba(15, 118, 110, 0.36) !important;
    }

    div[data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: var(--surface-adaptive-strong);
        border: 1px solid var(--border-adaptive);
        padding: 0.35rem;
        border-radius: 12px;
    }
    div[data-baseweb="tab-list"] button {
        border-radius: 9px !important;
        font-weight: 600 !important;
        padding: 0.45rem 0.9rem !important;
    }

    details[data-testid="stExpander"] {
        background: var(--surface-adaptive);
        border: 1px solid var(--border-adaptive) !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.65rem;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-adaptive);
        border-radius: 12px;
        overflow: hidden;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
        .hero-banner {
            padding: 1.2rem 1.15rem;
        }
        .hero-title {
            font-size: 1.35rem;
        }
        .verdict-title-safe, .verdict-title-poison {
            font-size: 1.12rem;
        }
    }
    </style>
    """
    renderizar_html_seguro(css)


def _obter_paleta_cor(codigo: str | None, padrao: str) -> dict[str, str]:
    """Obtém as nuances hexadecimais (base, luz e sombra) de um código cromático real."""
    chave = str(codigo).strip() if codigo else padrao
    return BOTANICAL_COLOR_MAP.get(chave, BOTANICAL_COLOR_MAP[padrao])


def _obter_geometria_chapeu(formato_chapeu: str | None) -> tuple[str, str]:
    """Retorna o caminho SVG (path) do chapéu e o nome em português conforme `cap-shape`."""
    mapa_paths = {
        "x": ("M 72 176 C 74 88, 286 88, 288 176 Q 180 190 72 176 Z", "Convexo"),
        "b": ("M 88 180 C 98 135, 132 76, 180 76 C 228 76, 262 135, 272 180 Q 180 192 88 180 Z", "Sino"),
        "c": ("M 78 180 L 180 72 L 282 180 Q 180 190 78 180 Z", "Cônico"),
        "f": ("M 66 172 C 70 142, 290 142, 294 172 Q 180 186 66 172 Z", "Plano"),
        "k": (
            "M 74 178 C 82 134, 138 118, 154 94 C 166 74, 194 74, 206 94 "
            "C 222 118, 278 134, 286 178 Q 180 190 74 178 Z",
            "Com protuberância",
        ),
        "s": (
            "M 70 174 C 78 118, 136 116, 180 134 C 224 116, 282 118, 290 174 "
            "Q 180 188 70 174 Z",
            "Afundado",
        ),
    }
    chave = str(formato_chapeu).strip() if formato_chapeu else "x"
    return mapa_paths.get(chave, mapa_paths["x"])


def gerar_svg_cogumelo(
    cor_chapeu: str = "n",
    cor_lamelas: str = "w",
    cor_esporos: str = "w",
    formato_chapeu: str = "x",
) -> str:
    """
    Gera ilustração botânica vetorial (SVG inline) do cogumelo com chapéu, lamelas,
    haste/anel e nuvem + partículas de esporos atualizadas em tempo real.
    """
    chapeu = _obter_paleta_cor(cor_chapeu, padrao="n")
    lamelas = _obter_paleta_cor(cor_lamelas, padrao="w")
    esporos = _obter_paleta_cor(cor_esporos, padrao="w")
    path_chapeu, nome_formato = _obter_geometria_chapeu(formato_chapeu)

    # Contorno escuro sutil quando esporos ou lamelas são brancos/claros para manter legibilidade
    borda_esporo = "#64748b" if cor_esporos in ("w", "y", "b") else esporos["dark"]

    nome_chapeu = html.escape(chapeu["nome"])
    nome_lamelas = html.escape(lamelas["nome"])
    nome_esporos = html.escape(esporos["nome"])
    nome_fmt = html.escape(nome_formato)

    svg_bruto = f"""
    <div class="svg-stage">
    <svg viewBox="0 0 360 345" width="100%" style="max-width: 370px; height: auto; display: block; margin: 0 auto;" role="img" aria-label="Ilustração anatômica dinâmica do cogumelo">
    <defs>
    <radialGradient id="gradChapeu" cx="38%" cy="30%" r="70%">
    <stop offset="0%" stop-color="{chapeu['light']}"/>
    <stop offset="62%" stop-color="{chapeu['hex']}"/>
    <stop offset="100%" stop-color="{chapeu['dark']}"/>
    </radialGradient>
    <linearGradient id="gradHaste" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="#d6d1c4"/>
    <stop offset="45%" stop-color="#f5f2eb"/>
    <stop offset="100%" stop-color="#bfb8a8"/>
    </linearGradient>
    <radialGradient id="gradNuvemEsporos" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{esporos['hex']}" stop-opacity="0.46"/>
    <stop offset="65%" stop-color="{esporos['hex']}" stop-opacity="0.18"/>
    <stop offset="100%" stop-color="{esporos['hex']}" stop-opacity="0.0"/>
    </radialGradient>
    </defs>

    <!-- Sombra de solo -->
    <ellipse cx="180" cy="292" rx="108" ry="15" fill="#94a3b8" opacity="0.28"/>

    <!-- Nuvem difusa de esporos na base e sob as lamelas -->
    <ellipse cx="180" cy="246" rx="126" ry="52" fill="url(#gradNuvemEsporos)"/>
    <ellipse cx="122" cy="228" rx="54" ry="26" fill="url(#gradNuvemEsporos)"/>
    <ellipse cx="238" cy="228" rx="54" ry="26" fill="url(#gradNuvemEsporos)"/>

    <!-- Partículas microscópicas de esporos em dispersão -->
    <g fill="{esporos['hex']}" stroke="{borda_esporo}" stroke-width="0.9" opacity="0.92">
    <circle cx="88" cy="214" r="3.4"/>
    <circle cx="104" cy="238" r="2.8"/>
    <circle cx="76" cy="248" r="3.8"/>
    <circle cx="118" cy="264" r="3.2"/>
    <circle cx="136" cy="222" r="2.6"/>
    <circle cx="224" cy="220" r="2.8"/>
    <circle cx="254" cy="212" r="3.6"/>
    <circle cx="276" cy="242" r="3.2"/>
    <circle cx="244" cy="262" r="3.8"/>
    <circle cx="264" cy="272" r="2.7"/>
    <circle cx="98" cy="274" r="2.6"/>
    <circle cx="144" cy="282" r="3.0"/>
    <circle cx="216" cy="282" r="3.0"/>
    </g>

    <!-- Haste (Estipe) e bulbo basal -->
    <path d="M 157 182 C 155 222, 145 258, 142 280 C 140 292, 220 292, 218 280 C 215 258, 205 222, 203 182 Z" fill="url(#gradHaste)" stroke="#8c8577" stroke-width="1.6"/>
    <!-- Anel ( Véu parcial ) no estipe -->
    <path d="M 150 214 Q 180 226 210 214 L 214 224 Q 180 236 146 224 Z" fill="#ede9df" stroke="#9b9484" stroke-width="1.2"/>

    <!-- Camada inferior das Lamelas (Hymenium) -->
    <ellipse cx="180" cy="180" rx="104" ry="23" fill="{lamelas['hex']}" stroke="{lamelas['dark']}" stroke-width="1.8"/>
    <g stroke="{lamelas['dark']}" stroke-width="1.25" opacity="0.78">
    <line x1="180" y1="180" x2="82" y2="179"/>
    <line x1="180" y1="180" x2="92" y2="188"/>
    <line x1="180" y1="180" x2="108" y2="195"/>
    <line x1="180" y1="180" x2="128" y2="199"/>
    <line x1="180" y1="180" x2="152" y2="202"/>
    <line x1="180" y1="180" x2="180" y2="203"/>
    <line x1="180" y1="180" x2="208" y2="202"/>
    <line x1="180" y1="180" x2="232" y2="199"/>
    <line x1="180" y1="180" x2="252" y2="195"/>
    <line x1="180" y1="180" x2="268" y2="188"/>
    <line x1="180" y1="180" x2="278" y2="179"/>
    </g>
    <ellipse cx="180" cy="183" rx="23" ry="7" fill="url(#gradHaste)"/>

    <!-- Chapéu / Copa (Píleo) -->
    <path d="{path_chapeu}" fill="url(#gradChapeu)" stroke="{chapeu['dark']}" stroke-width="2.4"/>
    <!-- Reflexo especular orgânico no chapéu -->
    <ellipse cx="144" cy="126" rx="34" ry="11" transform="rotate(-14 144 126)" fill="#ffffff" opacity="0.22"/>

    <!-- Legenda anatômica vetorial integrada -->
    <rect x="14" y="308" width="332" height="28" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
    <circle cx="30" cy="322" r="5.5" fill="{chapeu['hex']}" stroke="{chapeu['dark']}" stroke-width="1"/>
    <text x="40" y="326" font-family="sans-serif" font-size="10.2" fill="#1e293b" font-weight="600">Copa: {nome_chapeu} ({nome_fmt})</text>
    <circle cx="168" cy="322" r="5.5" fill="{lamelas['hex']}" stroke="{lamelas['dark']}" stroke-width="1"/>
    <text x="178" y="326" font-family="sans-serif" font-size="10.2" fill="#1e293b" font-weight="600">Lamelas: {nome_lamelas}</text>
    <circle cx="268" cy="322" r="5.5" fill="{esporos['hex']}" stroke="{borda_esporo}" stroke-width="1"/>
    <text x="278" y="326" font-family="sans-serif" font-size="10.2" fill="#1e293b" font-weight="600">Esporos: {nome_esporos}</text>
    </svg>
    </div>
    """
    return "\n".join(linha.lstrip() for linha in textwrap.dedent(svg_bruto).splitlines()).strip()


def plot_distribuicao_alvo(auditoria: dict[str, Any]) -> go.Figure:
    """Gráfico interativo do balanceamento da variável alvo (`class`)."""
    classes = ["Comestível (e → 0)", "Venenoso (p → 1)"]
    quantidades = [auditoria["qtd_comestiveis"], auditoria["qtd_venenosos"]]
    percentuais = [auditoria["pct_comestiveis"], auditoria["pct_venenosos"]]
    cores = ["#2ecc71", "#e74c3c"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=classes,
                y=quantidades,
                marker_color=cores,
                text=[f"{q:,}".replace(",", ".") + f" ({p:.1f}%)" for q, p in zip(quantidades, percentuais)],
                textposition="outside",
                customdata=np.column_stack([percentuais]),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Quantidade: %{y:,} amostras<br>"
                    "Proporção na base: %{customdata[0]:.2f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Distribuição da Variável Alvo (class) — 8.124 Registros",
        xaxis_title="Classe Biológica / Codificação no Modelo",
        yaxis_title="Número de Amostras",
        yaxis=dict(range=[0, max(quantidades) * 1.18]),
        template="plotly_white",
        height=370,
        margin=dict(l=40, r=30, t=55, b=45),
    )
    return fig


def plot_distribuicao_atributo_eda(detalhes: dict[str, Any], titulo: str) -> go.Figure:
    """Gráfico de barras agrupadas interativo cruzando as categorias de um atributo com `class`."""
    df_d = detalhes["distribuicao"]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Comestível (e)",
            x=df_d["rotulo"],
            y=df_d["comestivel_e"],
            marker_color="#2ecc71",
            customdata=np.column_stack(
                [df_d["pct_comestivel"], df_d["total"], df_d["perfil_pureza"]]
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Classe: Comestível (e)<br>"
                "Amostras: %{y} de %{customdata[1]} (%{customdata[0]:.1f}%)<br>"
                "Perfil da categoria: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Venenoso (p)",
            x=df_d["rotulo"],
            y=df_d["venenoso_p"],
            marker_color="#e74c3c",
            customdata=np.column_stack(
                [df_d["pct_venenoso"], df_d["total"], df_d["perfil_pureza"]]
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Classe: Venenoso (p)<br>"
                "Amostras: %{y} de %{customdata[1]} (%{customdata[0]:.1f}%)<br>"
                "Perfil da categoria: %{customdata[2]}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        barmode="group",
        title=titulo,
        xaxis_title=f"{detalhes['nome_pt']} (código original - tradução)",
        yaxis_title="Quantidade de Cogumelos",
        legend_title_text="Classe Real",
        template="plotly_white",
        height=430,
        margin=dict(l=45, r=30, t=60, b=85),
    )
    fig.update_xaxes(tickangle=-22)
    return fig


def plot_proporcao_atributo_eda(detalhes: dict[str, Any]) -> go.Figure:
    """Gráfico empilhado 100% destacando pureza vs sobreposição entre classes por categoria."""
    df_d = detalhes["distribuicao"]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="% Comestível (e)",
            x=df_d["rotulo"],
            y=df_d["pct_comestivel"],
            marker_color="#2ecc71",
            customdata=df_d["comestivel_e"],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Proporção Comestível: %{y:.1f}% (%{customdata} amostras)<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="% Venenoso (p)",
            x=df_d["rotulo"],
            y=df_d["pct_venenoso"],
            marker_color="#e74c3c",
            customdata=df_d["venenoso_p"],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Proporção Venenosa: %{y:.1f}% (%{customdata} amostras)<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        barmode="stack",
        title=f"Taxa de Pureza / Sobreposição por Categoria — {detalhes['nome_pt']}",
        xaxis_title=f"{detalhes['nome_pt']}",
        yaxis_title="Participação Relativa (%)",
        yaxis=dict(range=[0, 100]),
        legend_title_text="Proporção",
        template="plotly_white",
        height=360,
        margin=dict(l=45, r=30, t=55, b=85),
    )
    fig.update_xaxes(tickangle=-22)
    return fig


def _classificar_forca_cramer(valor: float, mesma_variavel: bool) -> str:
    if mesma_variavel:
        return "Identidade (mesma variável)"
    if valor >= 0.70:
        return "Associação Muito Forte"
    if valor >= 0.45:
        return "Associação Forte"
    if valor >= 0.25:
        return "Associação Moderada"
    if valor > 0.0:
        return "Associação Fraca"
    return "Nula / Independente (ou constante)"


def _resumo_codigos_pt(coluna: str) -> str:
    mapa = CATEGORY_LABELS_PT.get(coluna, {})
    itens = [f"{k}={v}" for k, v in list(mapa.items())[:5]]
    sufixo = f" (+{len(mapa) - 5} cód.)" if len(mapa) > 5 else ""
    return ", ".join(itens) + sufixo


def plot_matriz_cramers_v(matriz_df: pd.DataFrame) -> go.Figure:
    """Gera o mapa de calor interativo Plotly do V de Cramér com tradução completa no hover."""
    colunas = matriz_df.columns.tolist()
    rotulos_eixo = [f"{traduzir_atributo(c)} ({c})" for c in colunas]
    valores = matriz_df.to_numpy()

    hover_grid: list[list[str]] = []
    for i, col_y in enumerate(colunas):
        linha_hover: list[str] = []
        nome_y = traduzir_atributo(col_y)
        cods_y = _resumo_codigos_pt(col_y)
        for j, col_x in enumerate(colunas):
            nome_x = traduzir_atributo(col_x)
            cods_x = _resumo_codigos_pt(col_x)
            v_val = float(valores[i, j])
            forca = _classificar_forca_cramer(v_val, i == j)
            desc_x = FEATURE_DESCRIPTIONS_PT.get(col_x, "")
            linha_hover.append(
                f"<b>{nome_y}</b> (<code>{col_y}</code>) × <b>{nome_x}</b> (<code>{col_x}</code>)<br>"
                f"<b>V de Cramér corrigido:</b> {v_val:.3f} — <i>{forca}</i><br>"
                f"• Códigos {nome_y}: {cods_y}<br>"
                f"• Códigos {nome_x}: {cods_x}<br>"
                f"<span style='font-size:11px'>{desc_x}</span>"
            )
        hover_grid.append(linha_hover)

    fig = go.Figure(
        data=go.Heatmap(
            z=valores,
            x=rotulos_eixo,
            y=rotulos_eixo,
            zmin=0.0,
            zmax=1.0,
            colorscale="YlOrRd",
            text=np.round(valores, 2),
            texttemplate="%{text:.2f}",
            textfont={"size": 9},
            hovertext=hover_grid,
            hoverinfo="text",
            colorbar=dict(title="V de Cramér<br>(0 a 1)"),
        )
    )
    fig.update_layout(
        title="Matriz Interativa de Associação Categórica (V de Cramér com Correção de Viés)",
        xaxis_title="Atributo Categórico",
        yaxis_title="Atributo Categórico",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        height=780,
        margin=dict(l=230, r=40, t=65, b=185),
    )
    fig.update_xaxes(tickangle=-42, tickfont=dict(size=10))
    fig.update_yaxes(tickfont=dict(size=10))
    return fig


def plot_curva_sigmoide(
    logit_z: float | None = None,
    prob_venenoso: float | None = None,
    limiar: float = 0.50,
) -> go.Figure:
    """Ilustra a função sigmoide da Regressão Logística e o ponto de operação do espécime."""
    limite_eixo = 10.0
    if logit_z is not None:
        limite_eixo = max(8.0, min(18.0, abs(logit_z) * 1.2))
    z_grid = np.linspace(-limite_eixo, limite_eixo, 300)
    sig_grid = 1.0 / (1.0 + np.exp(-z_grid))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=z_grid,
            y=sig_grid,
            mode="lines",
            name="Sigmoide σ(z)",
            line=dict(color="#0ea5e9", width=3.2),
            hovertemplate="Logit z = %{x:.2f}<br>P(Venenoso) = %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=limiar,
        line_dash="dash",
        line_color="#e74c3c",
        annotation_text=f"Limiar de decisão = {limiar:.2f}",
        annotation_position="top left",
    )

    if logit_z is not None and prob_venenoso is not None:
        z_plot = float(np.clip(logit_z, -limite_eixo, limite_eixo))
        cor_ponto = "#e74c3c" if prob_venenoso >= limiar else "#2ecc71"
        fig.add_trace(
            go.Scatter(
                x=[z_plot],
                y=[prob_venenoso],
                mode="markers",
                name="Cogumelo avaliado",
                marker=dict(size=13, color=cor_ponto, line=dict(color="#ffffff", width=2)),
                hovertemplate=(
                    f"<b>Espécime Avaliado</b><br>"
                    f"Score linear (z): {logit_z:.2f}<br>"
                    f"Probabilidade Venenoso: {prob_venenoso*100:.2f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Curva Sigmoide P(y=1 | x) e Limiar de Segurança",
        xaxis_title="Combinação Linear Padronizada (z = wᵀx + b)",
        yaxis_title="Probabilidade de ser Venenoso",
        yaxis=dict(range=[-0.04, 1.05]),
        template="plotly_white",
        height=290,
        margin=dict(l=45, r=25, t=48, b=42),
        showlegend=False,
    )
    return fig


def plot_matriz_confusao_plotly(info_matriz: dict[str, Any]) -> go.Figure:
    """
    Cria matriz de confusão interativa com Plotly:
    - Rótulos `Comestível` e `Venenoso`;
    - Eixo previsto na parte inferior (`side='bottom'`);
    - Destaque visual explícito para a célula de Falsos Negativos (FN).
    """
    cm = np.array(info_matriz["cm"], dtype=int)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    total = int(cm.sum())

    x_labels = ["Comestível", "Venenoso"]
    y_labels = ["Comestível", "Venenoso"]

    hover_text = [
        [
            f"<b>Verdadeiro Negativo (VN)</b><br>Modelo: {info_matriz['modelo']}<br>"
            f"Real: Comestível | Previsto: Comestível<br>"
            f"Quantidade: <b>{tn}</b> ({tn / total * 100:.2f}%)<br>"
            f"<i>Espécime seguro classificado corretamente.</i>",
            f"<b>Falso Positivo (FP — Erro Tipo I)</b><br>Modelo: {info_matriz['modelo']}<br>"
            f"Real: Comestível | Previsto: Venenoso<br>"
            f"Quantidade: <b>{fp}</b> ({fp / total * 100:.2f}%)<br>"
            f"<i>Alarme falso: descarte de cogumelo comestível (sem risco letal).</i>",
        ],
        [
            f"<b>FALSO NEGATIVO (FN — Erro Tipo II CRÍTICO)</b><br>Modelo: {info_matriz['modelo']}<br>"
            f"Real: Venenoso | Previsto: Comestível<br>"
            f"Quantidade: <b>{fn}</b> ({fn / total * 100:.2f}%)<br>"
            f"<i>PERIGO SANITÁRIO: Cogumelo venenoso classificado como seguro!</i>",
            f"<b>Verdadeiro Positivo (VP)</b><br>Modelo: {info_matriz['modelo']}<br>"
            f"Real: Venenoso | Previsto: Venenoso<br>"
            f"Quantidade: <b>{tp}</b> ({tp / total * 100:.2f}%)<br>"
            f"<i>Espécime tóxico bloqueado corretamente pelo algoritmo.</i>",
        ],
    ]

    texto_celulas = [
        [f"VN<br><b>{tn}</b>", f"FP<br><b>{fp}</b>"],
        [
            f"⚠️ FN: <b>{fn}</b>" if fn > 0 else f"✅ FN: <b>{fn}</b>",
            f"VP<br><b>{tp}</b>",
        ],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=x_labels,
            y=y_labels,
            colorscale=[
                [0.0, "#f8fafc"],
                [0.25, "#dbeafe"],
                [0.65, "#60a5fa"],
                [1.0, "#1e3a8a"],
            ],
            showscale=False,
            hovertext=hover_text,
            hoverinfo="text",
        )
    )

    # Anotações legíveis em cada quadrante com realce visual nos Falsos Negativos
    for r_idx in range(2):
        for c_idx in range(2):
            valor_celula = int(cm[r_idx, c_idx])
            eh_fn = r_idx == 1 and c_idx == 0
            if eh_fn and fn > 0:
                cor_fonte = "#922b21"
                bg_anot = "rgba(253, 237, 236, 0.95)"
                borda_anot = "#e74c3c"
            elif eh_fn and fn == 0:
                cor_fonte = "#145a32"
                bg_anot = "rgba(234, 250, 241, 0.95)"
                borda_anot = "#2ecc71"
            else:
                cor_fonte = "#ffffff" if valor_celula > (total * 0.28) else "#0f172a"
                bg_anot = "rgba(255,255,255,0.0)"
                borda_anot = "rgba(0,0,0,0.0)"

            fig.add_annotation(
                x=x_labels[c_idx],
                y=y_labels[r_idx],
                text=texto_celulas[r_idx][c_idx],
                showarrow=False,
                font=dict(size=13, color=cor_fonte),
                bgcolor=bg_anot,
                bordercolor=borda_anot,
                borderwidth=2 if eh_fn else 0,
                borderpad=5 if eh_fn else 1,
            )

    # Moldura destacada sobre o quadrante de Falsos Negativos (x=0, y=1)
    cor_moldura_fn = "#e74c3c" if fn > 0 else "#2ecc71"
    fig.add_shape(
        type="rect",
        x0=-0.48,
        x1=0.48,
        y0=0.52,
        y1=1.48,
        line=dict(color=cor_moldura_fn, width=3, dash="solid" if fn > 0 else "dot"),
    )

    subtitulo_fn = f"FN = {fn} (ALERTA)" if fn > 0 else "FN = 0 (Seguro no teste)"
    fig.update_layout(
        title=dict(
            text=f"<b>{info_matriz['modelo']}</b><br><span style='font-size:12px'>Recall: {info_matriz['recall_p']*100:.2f}% | {subtitulo_fn}</span>",
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(title="Classe Prevista", side="bottom"),
        yaxis=dict(title="Classe Real", autorange="reversed"),
        template="plotly_white",
        height=335,
        margin=dict(l=55, r=20, t=68, b=52),
    )
    return fig


def plot_comparativo_benchmark(df_metricas: pd.DataFrame) -> go.Figure:
    """Compara graficamente Acurácia de Teste, Recall Positivo e Latência de Predição."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Recall Classe Venenosa (%)",
            x=df_metricas["modelo"],
            y=df_metricas["recall_p"] * 100.0,
            marker_color="#e74c3c",
            hovertemplate="<b>%{x}</b><br>Recall (Venenoso): %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Acurácia no Teste (%)",
            x=df_metricas["modelo"],
            y=df_metricas["acuracia_teste"] * 100.0,
            marker_color="#3b82f6",
            hovertemplate="<b>%{x}</b><br>Acurácia de Teste: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1-Score Classe Venenosa (%)",
            x=df_metricas["modelo"],
            y=df_metricas["f1_p"] * 100.0,
            marker_color="#2ecc71",
            hovertemplate="<b>%{x}</b><br>F1-Score (Venenoso): %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Comparativo de Desempenho no Conjunto de Teste (30% Inédito — 2.438 Amostras)",
        xaxis_title="Algoritmo Avaliado",
        yaxis_title="Percentual (%)",
        yaxis=dict(range=[85, 102]),
        template="plotly_white",
        height=390,
        margin=dict(l=45, r=30, t=58, b=45),
    )
    return fig
