# Problema 2 — Rede MLP para Detecção de Ataques em Redes de Computadores

**Disciplina:** Sistemas Inteligentes  
**Algoritmo:** Perceptron Multicamadas (MLP)  
**Framework:** PyTorch

## 1. Objetivo

O objetivo deste projeto é desenvolver e avaliar uma rede neural Perceptron Multicamadas (MLP) para classificar conexões de redes de computadores como normais ou ataques, utilizando atributos extraídos de registros de conexões do dataset NSL-KDD.

A utilização de uma MLP permite modelar relações não lineares entre os atributos, superando as limitações de classificadores lineares em problemas nos quais o tráfego legítimo e o malicioso apresentam características semelhantes. Além da avaliação das métricas de classificação, o projeto compara diferentes topologias, analisa a necessidade de parada antecipada e discute os impactos dos erros de classificação em sistemas de detecção de intrusão (IDS).

## 2. Dataset e Pré-processamento

Foi utilizado o dataset *NSL-KDD*, disponibilizado por meio do Kaggle e indicado no enunciado. O conjunto contém 41 atributos de entrada, dos quais 38 são numéricos e três são categóricos (`protocol_type`, `service` e `flag`). Os arquivos também possuem as colunas `attack_type`, correspondente ao rótulo original, e `difficulty_level`, referente ao nível de dificuldade.

Os arquivos `KDDTrain+.txt` e `KDDTest+.txt` foram carregados com a biblioteca Pandas, atribuindo-se os 43 nomes de colunas fornecidos no enunciado. A análise exploratória não identificou valores ausentes em nenhum dos conjuntos. O atributo `difficulty_level` foi descartado, e os rótulos foram binarizados: 0 para conexões normais e 1 para qualquer tipo de ataque.

| Classe | Rótulo | KDDTrain+ | KDDTest+ |
|---|---:|---:|---:|
| Normal | 0 | 67.343 | 9.711 |
| Ataque | 1 | 58.630 | 12.833 |
| Total | — | 125.973 | 22.544 |

![Figura 1 - Distribuição das classes](figuras/01_distribuicao_classes.png)

*Figura 1 – Distribuição das classes nos arquivos originais de treinamento e teste.*

O arquivo de treinamento apresenta uma distribuição relativamente equilibrada, com aproximadamente 53,46% de conexões normais e 46,54% de ataques. No arquivo de teste, os ataques representam aproximadamente 56,92% das amostras. Essa diferença na proporção das classes deve ser considerada na interpretação dos resultados.

### 2.1. Divisão dos Dados

Do arquivo `KDDTrain+.txt`, foram reservados 20% das amostras para validação, utilizando a função `train_test_split`, com divisão estratificada e semente aleatória igual a 42. O arquivo `KDDTest+.txt` foi preservado como conjunto de teste independente.

| Conjunto | Amostras | Atributos originais | Atributos após pré-processamento |
|---|---:|---:|---:|
| Treinamento | 100.778 | 41 | 121 |
| Validação | 25.195 | 41 | 121 |
| Teste | 22.544 | 41 | 121 |

A divisão foi realizada antes do ajuste das transformações, evitando que as estatísticas da validação e do teste influenciassem o pré-processamento do treinamento.

### 2.2. Codificação e Padronização

Os três atributos categóricos foram transformados por meio de *one-hot encoding*, utilizando `OneHotEncoder` com `handle_unknown="ignore"`. Essa configuração permite transformar categorias não observadas no treinamento sem gerar erros, mantendo a mesma estrutura de atributos nos três conjuntos.

Os 38 atributos numéricos foram padronizados pelo método Z-score, utilizando `StandardScaler`. A transformação é representada por:

$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}
$$

Os valores de média $\mu_j$ e desvio-padrão $\sigma_j$ foram calculados exclusivamente sobre o subconjunto de treinamento. A padronização reduz as diferenças de escala entre atributos, favorecendo o processo de otimização dos pesos da rede neural.

As transformações foram agrupadas em um `ColumnTransformer`, ajustado com `fit_transform()` no treino e aplicado por `transform()` à validação e ao teste. Após o processamento, cada conexão passou a ser representada por 121 atributos: 38 numéricos e 83 indicadores binários provenientes da codificação categórica.

A verificação das estatísticas do treinamento apresentou médias aproximadamente iguais a zero e desvios-padrão iguais a um para os atributos numéricos não constantes. A exceção foi `num_outbound_cmds`, que apresentou desvio-padrão zero. O atributo foi mantido, e o `StandardScaler` evitou a divisão por zero, produzindo valores nulos para essa coluna constante no treino.

## 3. Implementação da Rede MLP

A rede foi implementada em PyTorch por meio da classe `MLP`, que herda de `nn.Module`. Sua construção utiliza camadas totalmente conectadas (`nn.Linear`), organizadas com `nn.Sequential`, e o método `forward()` define a propagação direta da entrada até a saída.

As camadas ocultas utilizam a função de ativação ReLU, definida por:

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

A camada de saída possui um único neurônio linear, sem função de ativação, produzindo um *logit*. A sigmoide não foi adicionada à arquitetura, pois a função de perda `BCEWithLogitsLoss` já incorpora essa operação de maneira numericamente estável.

### 3.1. Topologias Avaliadas

Foram implementadas três arquiteturas com diferentes quantidades de camadas ocultas e neurônios, visando analisar o impacto da capacidade da rede sobre a perda de validação.

| Modelo | Entrada | Camadas ocultas | Saída | Parâmetros treináveis |
|---|---:|---|---:|---:|
| MLP_1 | 121 | 64 | 1 | 7.873 |
| MLP_2 | 121 | 128, 64 | 1 | 23.937 |
| MLP_3 | 121 | 256, 128, 64 | 1 | 72.449 |

As três arquiteturas utilizam ReLU nas camadas ocultas e saída linear. O aumento do número de camadas e neurônios amplia a capacidade de representação da rede, mas também pode aumentar o risco de sobreajuste.

### 3.2. Função de Perda e Otimizador

A função de perda utilizada foi `BCEWithLogitsLoss`, que combina a operação sigmoide com a entropia cruzada binária. Conceitualmente, considerando $p_i=\sigma(z_i)$, em que $z_i$ é o logit produzido pelo modelo, a perda é dada por:

$$
\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(p_i)+(1-y_i)\log(1-p_i)\right]
$$

O otimizador Adam foi utilizado para atualizar os parâmetros da rede durante a retropropagação. Os hiperparâmetros foram mantidos fixos entre as arquiteturas para permitir a comparação:

| Hiperparâmetro | Configuração |
|---|---|
| Função de perda | BCEWithLogitsLoss |
| Otimizador | Adam |
| Taxa de aprendizagem | 0,001 |
| Épocas | 50 por arquitetura |
| Tamanho do mini-batch | 256 |
| Ativação das camadas ocultas | ReLU |
| Ativação da saída | Nenhuma |
| Semente aleatória | 42 |
| Dispositivo de execução | CPU |

Os atributos e rótulos foram convertidos em tensores `float32` e encapsulados em objetos `TensorDataset`. Foram criados `DataLoader` independentes para treinamento, validação e teste, com mini-batches de tamanho 256, resultando em 394, 99 e 89 mini-batches, respectivamente. Conforme solicitado, não foi realizado embaralhamento após a divisão (`shuffle=False`).

## 4. Treinamento e Monitoramento

Cada arquitetura foi treinada durante 50 épocas. Em cada mini-batch de treinamento, foram realizadas a propagação direta, o cálculo da perda, a retropropagação dos gradientes e a atualização dos pesos pelo Adam.

As perdas de treinamento e validação foram registradas a cada época, ponderando a perda média de cada mini-batch por sua quantidade de amostras. A validação foi realizada com `model.eval()` e `torch.no_grad()`, sem atualização dos parâmetros.

Durante o treinamento, foram armazenados os pesos correspondentes à menor perda de validação de cada arquitetura. Ao final das 50 épocas, esses pesos foram restaurados.

### 4.1. Análise das Curvas de Convergência

![Figura 2 - Curvas de convergência](figuras/02_curvas_convergencia.png)

*Figura 2 – Evolução das perdas de treinamento e validação das três arquiteturas durante 50 épocas. A linha tracejada indica a época de menor perda de validação.*

![Figura 3 - Comparação das topologias](figuras/03_comparacao_topologias.png)

*Figura 3 – Comparação das perdas de validação das três arquiteturas MLP.*

| Modelo | Loss final de treino | Loss final de validação | Loss de treino na melhor época | Menor loss de validação | Melhor época |
|---|---:|---:|---:|---:|---:|
| MLP_1 | 0,008955 | 0,011039 | 0,008955 | 0,011039 | 50 |
| MLP_2 | 0,005531 | 0,014221 | 0,006730 | 0,010798 | 29 |
| MLP_3 | 0,004779 | 0,018933 | 0,006790 | 0,009497 | 38 |

A MLP_1 apresentou a convergência mais estável, com redução progressiva das perdas e menor divergência entre as curvas. Sua menor perda de validação foi registrada na última época, sem indícios expressivos de sobreajuste no intervalo analisado.

A MLP_2 atingiu sua menor perda de validação na época 29. Nas épocas posteriores, a perda de treinamento continuou baixa, enquanto a perda de validação apresentou oscilações e tendência de aumento, indicando sobreajuste.

A MLP_3 obteve a menor perda de validação entre as arquiteturas avaliadas (0,009497), na época 38. Entretanto, ao final do treinamento, a perda de validação aumentou para 0,018933, enquanto a perda de treinamento diminuiu para 0,004779. Essa divergência evidencia indícios de *overfitting* após a melhor época.

### 4.2. Análise da Necessidade de Parada Antecipada

Para avaliar a necessidade de *Early Stopping*, foi simulada uma estratégia com `patience=5`, correspondente a cinco épocas consecutivas sem redução da perda de validação. A simulação foi realizada sobre os históricos completos, sem interromper efetivamente os treinamentos de 50 épocas.

| Modelo | Época de parada simulada | Melhor época até a parada | Melhor loss até a parada | Melhor época nas 50 épocas | Menor loss nas 50 épocas | Épocas que seriam economizadas |
|---|---:|---:|---:|---:|---:|---:|
| MLP_1 | Não ocorreu | 50 | 0,011039 | 50 | 0,011039 | 0 |
| MLP_2 | 34 | 29 | 0,010798 | 29 | 0,010798 | 16 |
| MLP_3 | 12 | 7 | 0,014007 | 38 | 0,009497 | 38 |

Para a MLP_1, a parada antecipada não seria acionada nas 50 épocas. Para a MLP_2, a interrupção na época 34 permitiria economizar 16 épocas sem comprometer a menor perda de validação observada.

Na MLP_3, entretanto, a mesma estratégia interromperia prematuramente o treinamento na época 12, restaurando os pesos da época 7. Isso impediria a obtenção do melhor resultado observado na época 38. Portanto, embora os gráficos indiquem a utilidade de controlar o sobreajuste, a escolha de uma paciência de cinco épocas não se mostrou adequada para todas as arquiteturas.

Optou-se por preservar as 50 épocas exigidas no enunciado e restaurar os melhores pesos de validação. A arquitetura selecionada foi a **MLP_3**, com topologia 121 → 256 → 128 → 64 → 1, utilizando os pesos da época 38. A seleção foi baseada exclusivamente na menor perda de validação, sem utilizar os resultados do teste para escolher a arquitetura.

## 5. Avaliação Final do Modelo

A MLP_3 foi avaliada no arquivo independente `KDDTest+.txt`, composto por 22.544 conexões. A função sigmoide foi aplicada aos logits durante a inferência:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Foi utilizado o limiar de decisão de 0,5, conforme solicitado no enunciado. Valores iguais ou superiores ao limiar foram classificados como Ataque (1), enquanto valores inferiores foram classificados como Normal (0).

### 5.1. Métricas de Classificação

| Métrica | Valor | Percentual |
|---|---:|---:|
| Acurácia global | 0,790055 | 79,01% |
| Precisão (Ataque) | 0,927486 | 92,75% |
| Recall (Ataque) | 0,684719 | 68,47% |
| F1-score (Ataque) | 0,787824 | 78,78% |

As métricas de precisão, recall e F1-score acima consideram Ataque (1) como classe positiva. O relatório de classificação por classe apresentou os seguintes valores:

| Classe | Precisão | Recall | F1-score | Amostras |
|---|---:|---:|---:|---:|
| Normal (0) | 0,6904 | 0,9293 | 0,7922 | 9.711 |
| Ataque (1) | 0,9275 | 0,6847 | 0,7878 | 12.833 |
| Média macro | 0,8090 | 0,8070 | 0,7900 | 22.544 |
| Média ponderada | 0,8254 | 0,7901 | 0,7897 | 22.544 |

A precisão de 92,75% para a classe Ataque indica que a maior parte das conexões sinalizadas como ataques era efetivamente maliciosa. Entretanto, o recall de 68,47% demonstra que uma parcela relevante dos ataques não foi identificada pelo modelo.

### 5.2. Matriz de Confusão

| Classe real / Classe predita | Normal (0) | Ataque (1) |
|---|---:|---:|
| Normal (0) | 9.024 | 687 |
| Ataque (1) | 4.046 | 8.787 |

![Figura 4 - Matriz de confusão da MLP_3](figuras/04_matriz_confusao.png)

*Figura 4 – Matriz de confusão da arquitetura selecionada no conjunto de teste, com limiar de decisão igual a 0,5.*

Considerando Ataque como classe positiva, foram registrados 9.024 verdadeiros negativos, 687 falsos positivos, 4.046 falsos negativos e 8.787 verdadeiros positivos. Ao todo, foram realizadas 17.811 classificações corretas e 4.733 incorretas.

A taxa de falsos positivos foi de 7,07%, calculada sobre as 9.711 conexões normais. A taxa de falsos negativos foi de 31,53%, calculada sobre os 12.833 ataques reais. A maior concentração de erros ocorreu, portanto, na classificação de ataques como conexões normais.

No conjunto de validação, o mesmo limiar apresentou acurácia de 99,71% e recall de ataques de 99,76%. A diferença expressiva em relação ao teste independente indica uma limitação na generalização do modelo. Diferenças na distribuição dos atributos e nos padrões de ataque entre os arquivos são possíveis explicações, mas sua contribuição específica não foi investigada neste experimento. Além disso, a validação foi utilizada na seleção da arquitetura e dos pesos, não constituindo uma avaliação final independente.

### 5.3. Análise do Erro Mais Crítico

Em um sistema de detecção de intrusão em produção, o falso negativo é geralmente o erro mais crítico, pois corresponde a um ataque classificado como uma conexão normal. Esse erro pode permitir que uma atividade maliciosa permaneça sem detecção, ocasionando comprometimento de sistemas, vazamento de informações e interrupção de serviços.

Um falso positivo, por sua vez, corresponde a uma conexão legítima classificada como ataque. Embora esse erro também possa causar bloqueios indevidos e fadiga de alertas, o falso negativo tende a representar um risco direto à segurança do sistema no cenário considerado.

O modelo apresentou 4.046 falsos negativos, correspondentes a 31,53% dos ataques reais. Esse resultado evidencia que a acurácia global e a precisão, isoladamente, não são suficientes para avaliar a adequação do modelo a um IDS. O recall da classe Ataque deve receber especial atenção.

### 5.4. Influência do Limiar de Decisão

A redução do limiar de decisão torna a classificação mais sensível a possíveis ataques. Para um mesmo conjunto de previsões, reduzir o limiar não aumenta a quantidade de falsos negativos, mas pode aumentar os falsos positivos. Elevar o limiar produz o efeito inverso.

Para analisar esse compromisso, foram avaliados nove limiares exclusivamente no conjunto de validação, preservando o limiar de 0,5 no teste oficial.

| Limiar | Acurácia | Precisão | Recall | F1-score | Falsos positivos | Falsos negativos |
|---:|---:|---:|---:|---:|---:|---:|
| 0,1 | 0,994523 | 0,989275 | 0,999062 | 0,994145 | 127 | 11 |
| 0,2 | 0,995753 | 0,991872 | 0,999062 | 0,995454 | 96 | 11 |
| 0,3 | 0,996388 | 0,993385 | 0,998891 | 0,996130 | 78 | 13 |
| 0,4 | 0,996984 | 0,995071 | 0,998465 | 0,996765 | 58 | 18 |
| 0,5 | 0,997142 | 0,996253 | 0,997612 | 0,996932 | 44 | 28 |
| 0,6 | 0,997500 | 0,997186 | 0,997442 | 0,997314 | 33 | 30 |
| 0,7 | 0,997460 | 0,997865 | 0,996674 | 0,997269 | 25 | 39 |
| 0,8 | 0,997261 | 0,998546 | 0,995565 | 0,997053 | 17 | 52 |
| 0,9 | 0,996904 | 0,998972 | 0,994371 | 0,996666 | 12 | 66 |

![Figura 5 - Influência do limiar de decisão](figuras/05_analise_limiares.png)

*Figura 5 – Relação entre o limiar de classificação e a quantidade de falsos positivos e falsos negativos no conjunto de validação.*

O limiar de 0,5 produziu 44 falsos positivos e 28 falsos negativos na validação. Ao reduzi-lo para 0,2, os falsos negativos diminuíram para 11, enquanto os falsos positivos aumentaram para 96. O limiar de 0,1 apresentou a mesma quantidade de falsos negativos que 0,2, porém com mais falsos positivos (127).

Embora o limiar de 0,6 tenha apresentado a maior acurácia e o maior F1-score entre os valores avaliados, o limiar de 0,2 constitui uma alternativa a investigar quando a prioridade é reduzir ataques não detectados. A escolha operacional deve considerar os custos relativos dos dois tipos de erro e a capacidade da equipe de segurança de tratar os alertas gerados.

Esses resultados descrevem exclusivamente o conjunto de validação e não garantem o mesmo comportamento quantitativo em dados independentes ou em produção. Seria necessário validar a estratégia em dados representativos do ambiente operacional. O resultado oficial deste projeto permanece associado ao limiar de 0,5 no conjunto de teste.

## 6. Conclusão

As três arquiteturas MLP foram implementadas e treinadas em PyTorch para a classificação binária de conexões de rede do dataset NSL-KDD. A MLP_3 apresentou a menor perda de validação, de 0,009497 na época 38, sendo selecionada para a avaliação final.

A análise das curvas demonstrou que redes mais complexas podem apresentar perdas de treinamento menores, mas também maior tendência ao sobreajuste. A simulação de parada antecipada revelou que uma paciência de cinco épocas seria vantajosa para a MLP_2, porém interromperia prematuramente o aprendizado da MLP_3.

No conjunto de teste, o modelo selecionado obteve acurácia de 79,01%, precisão de 92,75%, recall de 68,47% e F1-score de 78,78%, considerando Ataque como classe positiva nas três últimas métricas. Apesar da elevada precisão, a ocorrência de 4.046 falsos negativos demonstra que o modelo ainda apresenta limitações relevantes para sua utilização em sistemas reais de detecção de intrusão.

O estudo do limiar de decisão evidenciou que sua redução pode favorecer a detecção de ataques, em contrapartida ao aumento de alarmes indevidos. Como trabalhos futuros, recomenda-se investigar a distribuição dos erros por tipo de ataque, estratégias de regularização e critérios de seleção orientados ao recall e aos custos operacionais, utilizando dados de validação representativos e uma avaliação independente.

## 7. Referência

NSL-KDD. Dataset disponibilizado no Kaggle. Disponível em: <https://www.kaggle.com/datasets/hassan06/nslkdd>.
