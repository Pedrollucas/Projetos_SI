# Sistemas Inteligentes — Segunda Lista de Projetos

Repositório desenvolvido como parte da **2ª Lista de Projetos** da disciplina **PAM0466 — Sistemas Inteligentes**, da Universidade Federal Rural do Semi-Árido (UFERSA), campus Pau dos Ferros, referente ao semestre 2026.2.

O trabalho contempla a implementação e a avaliação de três modelos de redes neurais artificiais — Adaline, Perceptron Multicamadas (MLP) e Rede Neural Convolucional (CNN) — aplicados a problemas de classificação supervisionada binária e multiclasse.

## Informações Acadêmicas

- **Instituição:** Universidade Federal Rural do Semi-Árido (UFERSA)
- **Disciplina:** PAM0466 — Sistemas Inteligentes
- **Professor:** Pedro Thiago Valério de Sousa
- **Aluno:** Pedro Lucas de Sousa Ferreira
- **Semestre:** 2026.2

## Tecnologias Utilizadas

- **Python:** linguagem principal de desenvolvimento.
- **PyTorch:** implementação e treinamento das redes MLP e CNN.
- **Torchvision:** carregamento do EuroSAT, pré-processamento de imagens e Data Augmentation.
- **Scikit-learn:** implementação da Adaline, pré-processamento, divisão estratificada e métricas de avaliação.
- **Pandas e NumPy:** manipulação e análise dos dados.
- **Matplotlib e Seaborn:** visualização dos resultados.
- **Jupyter Notebook:** desenvolvimento e execução dos experimentos.

## Projetos Desenvolvidos

### 1. Rede Adaline — Classificação de Retornos de Radares Ionosféricos

Implementação de uma rede Adaline (*Adaptive Linear Neuron*) para classificar retornos de radares ionosféricos nas categorias Good (+1), que indica a presença de estrutura eletrônica coerente, e Bad (−1), que indica a ausência dessa estrutura.

Foi utilizado o dataset *Ionosphere*, contendo 351 amostras e 34 atributos originais. Após a remoção de um atributo constante, permaneceram 33 atributos de entrada.

A implementação utiliza `SGDRegressor` do Scikit-learn, com perda quadrática e taxa de aprendizagem constante, aplicando um limiar bipolar à saída linear para realizar a classificação.

O projeto contempla padronização Z-score, divisão estratificada em 80% para treinamento e 20% para teste, análise de cinco taxas de aprendizagem ao longo de 200 épocas e avaliação por métricas de classificação.

**Resultados:**

| Métrica | Resultado |
|---|---:|
| Taxa de aprendizagem selecionada | 0,001 |
| Menor perda de treinamento | 0,186183 |
| Acurácia no teste | 92,96% |
| Precisão — Good | 90,20% |
| Recall — Good | 100,00% |
| F1-score — Good | 0,9485 |
| Precisão — Bad | 100,00% |
| Recall — Bad | 80,00% |
| F1-score — Bad | 0,8889 |

O modelo classificou corretamente 66 das 71 amostras de teste. Os cinco erros corresponderam a retornos Bad classificados como Good, evidenciando uma limitação relevante para aplicações de monitoramento ionosférico.

**Arquivos:**

- [Notebook — Adaline](projeto_01_adaline/adaline.ipynb)
- [Relatório — Adaline](projeto_01_adaline/relatorio.md)

### 2. Rede MLP — Detecção de Ataques em Redes de Computadores

Desenvolvimento de uma rede Perceptron Multicamadas (*Multi-layer Perceptron*) utilizando PyTorch para classificar conexões de rede como normais (0) ou ataques (1), considerando uma aplicação de detecção de intrusão (IDS).

Foi utilizado o dataset *NSL-KDD*, composto por 125.973 registros no arquivo de treinamento e 22.544 registros no arquivo de teste, com 41 atributos de entrada.

O projeto contempla binarização dos rótulos, One-Hot Encoding dos atributos categóricos, padronização Z-score dos atributos numéricos, divisão estratificada entre treino e validação, treinamento de três topologias por 50 épocas e análise da necessidade de Early Stopping.

As redes foram treinadas com o otimizador Adam, função de perda `BCEWithLogitsLoss` e mini-batches de 256 amostras. A arquitetura selecionada possui três camadas ocultas de 256, 128 e 64 neurônios, com ativação ReLU.

**Resultados:**

| Métrica | Resultado |
|---|---:|
| Arquitetura selecionada | MLP_3 (256, 128, 64) |
| Melhor época | 38 |
| Menor perda de validação | 0,009497 |
| Acurácia no teste | 79,01% |
| Precisão — Ataque | 92,75% |
| Recall — Ataque | 68,47% |
| F1-score — Ataque | 0,7878 |

Apesar da elevada precisão, o modelo apresentou 4.046 falsos negativos no conjunto de teste. A análise também investiga a influência do limiar de decisão no equilíbrio entre falsos positivos e falsos negativos, considerando os riscos de ataques não detectados.

**Arquivos:**

- [Notebook — MLP](projeto_02_mlp/mlp.ipynb)
- [Relatório — MLP](projeto_02_mlp/relatorio.md)

### 3. Rede CNN — Classificação de Uso e Cobertura do Solo em Imagens de Satélite

Implementação de uma Rede Neural Convolucional (*Convolutional Neural Network*) utilizando PyTorch para classificar imagens de satélite em dez categorias de uso e cobertura do solo.

Foi utilizada a versão RGB do dataset *EuroSAT*, contendo 27.000 imagens de 64 × 64 pixels, obtidas pelo satélite Sentinel-2. O conjunto foi dividido de forma estratificada em 70% para treinamento, 15% para validação e 15% para teste.

A arquitetura possui três camadas convolucionais com 32, 64 e 128 filtros, seguidas de Max Pooling, uma camada totalmente conectada de 128 neurônios e uma camada de saída com dez neurônios. O treinamento utiliza Adam, `CrossEntropyLoss`, mini-batches de 64 imagens e 30 épocas por experimento.

O projeto contempla análise da distribuição das classes, normalização dos canais RGB, monitoramento das curvas de aprendizagem, análise de overfitting e Early Stopping, avaliação por classe e análise visual dos erros de classificação.

Foram realizados dois experimentos com a mesma arquitetura: um sem Data Augmentation e outro com espelhamentos horizontais, verticais e rotações aleatórias aplicados exclusivamente ao treinamento.

**Resultados no conjunto de teste:**

| Métrica | Sem Data Augmentation | Com Data Augmentation |
|---|---:|---:|
| Melhor época (validação) | 7 | 29 |
| Menor perda de validação | 0,323320 | 0,201187 |
| Acurácia | 90,25% | 94,59% |
| Precisão macro | 90,18% | 94,68% |
| Recall macro | 90,02% | 94,49% |
| F1-score macro | 0,8995 | 0,9455 |
| Classificações incorretas | 395 | 219 |

A aplicação do Data Augmentation reduziu o sobreajuste e proporcionou um aumento de 4,35 pontos percentuais na acurácia e de 4,59 pontos percentuais no F1-score macro, além de uma redução de aproximadamente 44,56% na quantidade total de erros de classificação neste experimento.

**Arquivos:**

- [Notebook — CNN](projeto_03_cnn/cnn.ipynb)
- [Relatório — CNN](projeto_03_cnn/relatorio.md)

## Estrutura do Repositório

```text
Projetos_SI/
│
├── projeto_01_adaline/
│   ├── figuras/
│   ├── adaline.ipynb
│   └── relatorio.md
│
├── projeto_02_mlp/
│   ├── figuras/
│   ├── mlp.ipynb
│   └── relatorio.md
│
├── projeto_03_cnn/
│   ├── figuras/
│   ├── cnn.ipynb
│   └── relatorio.md
│
├── .gitignore
├── requirements.txt
└── README.md
```

Cada projeto possui um notebook com a implementação e os experimentos realizados, um relatório Markdown com a metodologia e a análise dos resultados e uma pasta de figuras com os gráficos e visualizações gerados.

As pastas locais de datasets (`data/`), os ambientes virtuais e os arquivos de pesos e checkpoints (`.pt` e `.pth`) são excluídos do versionamento pelo `.gitignore`.

## Como Executar

**1. Clone o repositório:**

```bash
git clone URL_DO_REPOSITORIO Projetos_SI
cd Projetos_SI
```

Substitua `URL_DO_REPOSITORIO` pelo endereço do repositório no GitHub.

**2. Crie um ambiente virtual:**

```bash
python -m venv .venv
```

**3. Ative o ambiente virtual no Windows:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**4. Instale as dependências:**

```bash
python -m pip install -r requirements.txt
```

Certifique-se de que as versões instaladas do PyTorch e do Torchvision sejam compatíveis.

**5. Prepare os datasets:**

- **Ionosphere:** carregado diretamente do repositório público da UCI durante a execução do notebook.
- **NSL-KDD:** baixe o dataset pelo Kaggle e coloque os arquivos `KDDTrain+.txt` e `KDDTest+.txt` na pasta `projeto_02_mlp/data/` (crie a pasta, caso não exista).
- **EuroSAT:** baixado automaticamente pelo `torchvision.datasets.EuroSAT` e armazenado em `projeto_03_cnn/data/`.

Os links para os datasets estão disponíveis na seção de referências. É necessária conexão com a internet para o carregamento ou download inicial.

**6. Execute os notebooks:**

Abra o projeto no Visual Studio Code, selecione o interpretador Python do ambiente virtual e execute as células dos arquivos `.ipynb` em ordem utilizando a extensão Jupyter.

Os modelos PyTorch podem ser executados em CPU ou GPU. A utilização de uma GPU compatível é recomendada para o treinamento das redes convolucionais. Os checkpoints da CNN são salvos localmente para permitir a retomada do treinamento.

## Organização dos Experimentos

Os projetos foram desenvolvidos com foco na compreensão dos modelos de redes neurais, na reprodutibilidade dos experimentos e na interpretação crítica dos resultados.

As implementações incluem técnicas de pré-processamento, divisão estratificada dos dados, seleção de hiperparâmetros e modelos, monitoramento das curvas de aprendizagem e avaliação por métricas de classificação. Nos experimentos MLP e CNN, os melhores pesos foram selecionados pela menor perda de validação, sem utilizar o conjunto de teste para essa seleção.

Os resultados, incluindo as limitações identificadas, a análise dos erros de classificação e o efeito das técnicas de regularização, foram documentados individualmente nos relatórios Markdown.

## Referências dos Datasets

- [Ionosphere — UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Ionosphere)
- [NSL-KDD — Kaggle](https://www.kaggle.com/datasets/hassan06/nslkdd)
- [EuroSAT — Repositório oficial](https://github.com/phelber/EuroSAT)
