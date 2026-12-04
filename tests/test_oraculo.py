"""Suíte de testes automatizados (pipeline ML, artefatos, SVG, tratamento de erros e AppTest Streamlit)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app import gerar_svg_cogumelo
from src.app_sections import SECOES_MENU
from src.data import (
    FEATURE_COLUMNS_21,
    auditar_base_dados,
    calcular_detalhes_atributo,
    calcular_matriz_cramers_v,
    calcular_ranking_qui_quadrado,
    carregar_dados,
    obter_categorias_reais_por_coluna,
)
from src.model import (
    ARTIFACT_PATHS,
    executar_benchmark_seis_modelos,
    executar_predicao_oraculo,
    garantir_e_carregar_artefatos,
)
from src.preprocessing import (
    EXPECTED_ENCODED_FEATURES_COUNT,
    executar_pipeline_preprocessamento,
    preparar_entrada_inferencia,
)


class TestOraculoPreditivo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = carregar_dados()
        cls.categorias = obter_categorias_reais_por_coluna(cls.df)
        cls.artefatos = garantir_e_carregar_artefatos(cls.df)

    def test_01_dados_e_auditoria(self) -> None:
        aud = auditar_base_dados(self.df)
        self.assertEqual(aud["total_amostras"], 8124)
        self.assertEqual(aud["atributos_preditivos_originais"], 22)
        self.assertEqual(aud["atributos_uteis"], 21)
        self.assertEqual(aud["colunas_constantes"], ["veil-type"])
        self.assertEqual(aud["qtd_comestiveis"], 4208)
        self.assertEqual(aud["qtd_venenosos"], 3916)

    def test_02_estatisticas_eda_notebook(self) -> None:
        det_odor = calcular_detalhes_atributo(self.df, "odor")
        det_esp = calcular_detalhes_atributo(self.df, "spore-print-color")
        det_copa = calcular_detalhes_atributo(self.df, "cap-color")
        self.assertAlmostEqual(det_odor["chi2"], 7659.73, places=2)
        self.assertAlmostEqual(det_esp["chi2"], 4602.03, places=2)
        self.assertAlmostEqual(det_copa["chi2"], 387.60, places=2)

        rk = calcular_ranking_qui_quadrado(self.df)
        self.assertEqual(len(rk), 22)
        self.assertEqual(rk.iloc[0]["codigo_coluna"], "odor")

        cm_v = calcular_matriz_cramers_v(self.df)
        self.assertEqual(cm_v.shape, (23, 23))
        self.assertEqual(cm_v.loc["veil-type", "class"], 0.0)
        self.assertGreater(cm_v.loc["odor", "class"], 0.95)

    def test_03_pipeline_sem_vazamento_e_artefatos(self) -> None:
        prep = executar_pipeline_preprocessamento(self.df)
        self.assertEqual(prep.X_train_scaled.shape, (5686, 95))
        self.assertEqual(prep.X_test_scaled.shape, (2438, 95))
        self.assertEqual(len(prep.feature_columns), EXPECTED_ENCODED_FEATURES_COUNT)

        # Média ~0 no treino, confirmando ajuste exclusivo no treino
        media_abs_treino = float(np.abs(prep.X_train_scaled.mean()).max())
        self.assertLess(media_abs_treino, 1e-9)

        # Verifica existência física dos 4 arquivos .pkl obrigatórios
        for chave, caminho in ARTIFACT_PATHS.items():
            self.assertTrue(caminho.exists(), f"Artefato ausente: {chave} -> {caminho}")

    def test_04_inferencia_entradas_reais_e_validacao_erros(self) -> None:
        # Testa 20 linhas reais do CSV passando todos os 21 atributos
        amostra = self.df.sample(n=20, random_state=42)
        for _, row in amostra.iterrows():
            entrada_21 = {c: row[c] for c in FEATURE_COLUMNS_21}
            esperado = 1 if row["class"] == "p" else 0
            res = executar_predicao_oraculo(entrada_21, self.artefatos, self.categorias)
            self.assertEqual(res["classe_predita"], esperado)

        # Testa rejeição de código categórico inválido ou vazio
        with self.assertRaises(ValueError):
            preparar_entrada_inferencia(
                {"odor": "codigo_inexistente"},
                self.artefatos["feature_defaults"],
                self.artefatos["feature_columns"],
                self.artefatos["scaler"],
                self.categorias,
            )
        with self.assertRaises(ValueError):
            preparar_entrada_inferencia(
                {"odor": "   "},
                self.artefatos["feature_defaults"],
                self.artefatos["feature_columns"],
                self.artefatos["scaler"],
                self.categorias,
            )

        # Testa erro claro quando CSV está ausente ou sem coluna class
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_ruim = Path(tmpdir) / "invalido.csv"
            pd.DataFrame({"col_a": ["x"]}).to_csv(csv_ruim, index=False)
            with self.assertRaises(ValueError):
                carregar_dados(csv_ruim)

    def test_05_svg_dinamico_sem_indentacao(self) -> None:
        svg_1 = gerar_svg_cogumelo("e", "w", "k")
        svg_2 = gerar_svg_cogumelo("y", "h", "r")
        self.assertNotEqual(svg_1, svg_2)
        self.assertIn("<svg", svg_1)
        self.assertIn("#C83E37", svg_1)  # vermelho 'e'
        self.assertIn("#E2B93B", svg_2)  # amarelo 'y'
        for linha in svg_1.splitlines():
            self.assertFalse(linha.startswith("    "), "SVG não deve ter indentação de 4 espaços.")

    def test_06_benchmark_seis_modelos(self) -> None:
        bench = executar_benchmark_seis_modelos(self.df)
        df_m = bench["tabela_metricas"]
        self.assertEqual(len(df_m), 6)
        esperados = {
            "KNN",
            "Regressão Logística",
            "Árvore de Decisão",
            "Random Forest",
            "SVM",
            "Naive Bayes",
        }
        self.assertEqual(set(df_m["modelo"]), esperados)
        self.assertEqual(len(bench["matrizes"]), 6)
        row_lr = df_m[df_m["modelo"] == "Regressão Logística"].iloc[0]
        self.assertEqual(int(row_lr["falsos_negativos"]), 0)
        self.assertAlmostEqual(float(row_lr["recall_p"]), 1.0, places=5)

    def test_07_streamlit_apptest_cinco_secoes_e_simulador(self) -> None:
        caminho_app = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(caminho_app, default_timeout=45)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Exceção na abertura: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 4)

        # Navega pelas 5 seções do menu lateral e valida elementos específicos
        for nome_secao in SECOES_MENU:
            at.sidebar.radio[0].set_value(nome_secao).run()
            self.assertEqual(
                len(at.exception),
                0,
                f"Exceção ao navegar para '{nome_secao}': {at.exception}",
            )
            if nome_secao == "📊 Explorador de Dados":
                self.assertEqual(len(at.tabs), 4)
            elif nome_secao == "🏆 Benchmark dos 6 Algoritmos":
                self.assertGreaterEqual(len(at.dataframe), 1)
            elif nome_secao == "📚 Questões Teóricas":
                self.assertEqual(len(at.expander), 7)

        # Valida fluxo interativo completo no Simulador Preditivo + atualização real do SVG
        at.sidebar.radio[0].set_value("🧪 Simulador Preditivo").run()
        self.assertEqual(len(at.exception), 0)
        svg_antes = "\n".join(m.value for m in at.markdown if "<svg" in m.value)

        # Seleciona odor fétido ('f - Fétido / Ruim') e copa vermelha ('e - Vermelho')
        at.selectbox(key="sim_odor").set_value("f - Fétido / Ruim").run()
        at.selectbox(key="sim_cap-color").set_value("e - Vermelho").run()
        svg_depois = "\n".join(m.value for m in at.markdown if "<svg" in m.value)
        self.assertNotEqual(svg_antes, svg_depois, "O SVG deve mudar após alterar a cor do chapéu.")

        botoes_avaliar = [b for b in at.button if "Avaliar Cogumelo" in b.label]
        self.assertEqual(len(botoes_avaliar), 1)
        botoes_avaliar[0].click().run()
        self.assertEqual(len(at.exception), 0)
        textos_md_ven = "\n".join(m.value for m in at.markdown)
        self.assertIn("VENENOSO (ALERTA LETAL!)", textos_md_ven)

        # Altera para odor amêndoa ('a - Amêndoa') e esporo marrom ('n - Marrom') -> deve gerar card verde COMESTÍVEL
        at.selectbox(key="sim_odor").set_value("a - Amêndoa").run()
        at.selectbox(key="sim_spore-print-color").set_value("n - Marrom").run()
        botoes_avaliar = [b for b in at.button if "Avaliar Cogumelo" in b.label]
        botoes_avaliar[0].click().run()
        self.assertEqual(len(at.exception), 0)
        textos_md_seg = "\n".join(m.value for m in at.markdown)
        self.assertIn("COMESTÍVEL (SEGURO)", textos_md_seg)
        self.assertIn("Com o limiar calibrado em <strong>50%</strong>", textos_md_seg)

        # Valida calibração dinâmica do slider de limiar sanitário (ex.: reduzindo para 10%)
        at.slider(key="sim_limiar_corte").set_value(10).run()
        self.assertEqual(len(at.exception), 0)
        textos_md_limiar = "\n".join(m.value for m in at.markdown)
        self.assertIn("Com o limiar calibrado em <strong>10%</strong>", textos_md_limiar)


if __name__ == "__main__":
    unittest.main(verbosity=2)
