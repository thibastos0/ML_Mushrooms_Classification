# Oráculo Preditivo - Classificação de Cogumelos

Aplicação acadêmica em Streamlit para análise e classificação de cogumelos com base no **UCI Mushroom Dataset**. O projeto compara seis algoritmos de aprendizado de máquina e disponibiliza um simulador interativo baseado em Regressão Logística.

## Aplicação online

Acesse a versão publicada no Streamlit: [mushroomsclassification.streamlit.app](https://mushroomsclassification.streamlit.app/).

> [!WARNING]
> Este projeto é estritamente educacional. Nenhuma previsão da aplicação substitui avaliação micológica, laboratorial ou médica. Nunca consuma um cogumelo silvestre com base no resultado desta ferramenta.

## Funcionalidades

- **Visão geral:** auditória da base, distribuição das classes e explicação dos erros sanitários.
- **Explorador de dados:** testes Qui-Quadrado, V de Cramér corrigido e distribuições dos atributos.
- **Simulador preditivo:** seleção dos 21 atributos úteis e previsão interativa de comestibilidade.
- **Benchmark:** comparação de KNN, Regressão Logística, Árvore de Decisão, Random Forest, SVM e Naive Bayes.
- **Questões teóricas:** apresentação dos resultados empíricos e conceitos de classificação.
- **Artefatos persistidos:** modelo, escalonador e metadados preparados automaticamente em `models/`.

## Base de dados

O arquivo `data/mushrooms.csv` contém **8.124 registros** e 23 colunas, sendo:

- 22 atributos preditivos, incluindo `odor`, `habitat` e `spore-print-color`;
- 1 variável alvo, `class`;
- `e`: comestível, com 4.208 registros;
- `p`: venenoso, com 3.916 registros;
- `veil-type`: atributo constante e removido do treinamento;
- `stalk-root`: possui valores `?`, tratados como uma categoria nominal.

Após remover a variável alvo e o atributo constante, restam **21 atributos úteis**. A codificação One-Hot gera **95 variáveis** para modelagem.

## Tecnologias

- Python
- Streamlit
- pandas e NumPy
- scikit-learn
- SciPy
- Plotly
- joblib

## Estrutura do projeto

```text
.
├── app.py                       # Ponto de entrada da aplicação Streamlit
├── data/
│   └── mushrooms.csv            # Base oficial utilizada pelo projeto
├── models/
│   ├── modelo_reg_logistica.pkl
│   ├── scaler.pkl
│   ├── feature_columns.pkl
│   └── feature_defaults.pkl
├── notebooks/
│   ├── P2_ProjetoDSM_Alg_Classificação_Orientações_04Dez2026.ipynb
│   └── P2_ProjetoDSM_Alg_Classificação_Orientações_04Dez2026.ipynb - Colab.pdf
├── src/
│   ├── app_sections.py          # Seções e componentes da interface
│   ├── data.py                  # Carga, tradução e análises estatísticas
│   ├── model.py                 # Treinamento, benchmark e inferência
│   ├── preprocessing.py         # Split, codificação e padronização
│   └── visualization.py         # SVG, CSS e gráficos Plotly
├── tests/
│   └── test_oraculo.py          # Testes de dados, ML e interface Streamlit
└── requirements.txt
```

## Como executar

### 1. Criar e ativar um ambiente virtual

```bash
python -m venv .venv
source .venv/bin/activate
```

No Windows:

```bash
.venv\Scripts\activate
```

### 2. Instalar as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Iniciar a aplicação

```bash
streamlit run app.py
```

A interface estará disponível no endereço exibido pelo Streamlit, normalmente em `http://localhost:8501`.

## Metodologia de modelagem

O pipeline evita vazamento de dados (`data leakage`) e segue esta sequência:

1. Validação da estrutura e dos valores da base.
2. Remoção de `veil-type`, que é constante.
3. Conversão de `class` em binária: `e = 0` e `p = 1`.
4. Divisão estratificada de 70% treino e 30% teste, com `random_state = 42`.
5. Cálculo das modas apenas no conjunto de treino para preenchimento do simulador.
6. One-Hot Encoding com `drop_first=True`.
7. Ajuste do `StandardScaler` exclusivamente no conjunto de treino.
8. Treinamento dos seis modelos sobre o mesmo conjunto preparado.

Os modelos são avaliados por acurácia, precisão, recall e F1 da classe venenosa, além da matriz de confusão e do tempo de execução.

Para previsão, o aplicativo completa atributos não informados pela moda treinada, reconstrói as 95 colunas, aplica o escalonador e utiliza a Regressão Logística. O limiar padrão é `0,50`; valores de limiar mais baixos podem aumentar a proteção contra falsos negativos.

## Artefatos de produção

Na primeira execução, ou caso um artefato existente esteja ausente ou inconsistente, o sistema:

- executa o pipeline de pré-processamento;
- treina a Regressão Logística;
- valida as dimensões do modelo e das colunas;
- salva os quatro arquivos `.pkl` em `models/`.

Os artefatos são carregados nas próximas inicializações, desde que sejam validados corretamente.

## Testes

Execute a suíte automatizada com:

```bash
python -m unittest tests/test_oraculo.py -v
```

Os testes cobrem:

- auditoria e estrutura da base;
- cálculos estatísticos;
- partição sem vazamento;
- consistência dos artefatos;
- validação de entradas;
- inferência em amostras reais;
- benchmark dos seis modelos;
- geração de SVG;
- navegação e interações do aplicativo Streamlit.
