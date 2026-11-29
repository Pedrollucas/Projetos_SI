# Problema 3 — Rede CNN para Classificação de Uso e Cobertura do Solo em Imagens de Satélite

**Disciplina:** Sistemas Inteligentes  
**Algoritmo:** CNN (Convolutional Neural Network)  
**Framework:** PyTorch e Torchvision  
**Dataset:** EuroSAT RGB

## 1. Objetivo

O objetivo deste projeto é desenvolver uma Rede Neural Convolucional (CNN) para classificar imagens de satélite em dez categorias de uso e cobertura do solo. Busca-se avaliar a capacidade de extração de características espaciais da rede, investigar a ocorrência de sobreajuste (*overfitting*) e analisar a influência do *Data Augmentation* sobre a generalização do modelo.

Foram realizados dois experimentos utilizando a mesma arquitetura, hiperparâmetros, divisão dos dados e critério de seleção dos pesos. A diferença experimental consiste na aplicação de transformações aleatórias exclusivamente às imagens de treinamento do segundo modelo.

## 2. Dataset e Pré-processamento

Foi utilizada a versão RGB do dataset EuroSAT, proposta por Helber et al. (2019), composta por 27.000 imagens obtidas pelo satélite Sentinel-2, com dimensões de 64 × 64 pixels e resolução espacial de 10 metros por pixel. O carregamento foi realizado por meio de `torchvision.datasets.EuroSAT`.

### 2.1. Distribuição e balanceamento das classes

| Classe | Descrição | Total | Treino | Validação | Teste |
|---|---|---:|---:|---:|---:|
| AnnualCrop | Cultura anual | 3.000 | 2.100 | 450 | 450 |
| Forest | Floresta | 3.000 | 2.100 | 450 | 450 |
| HerbaceousVegetation | Vegetação herbácea | 3.000 | 2.100 | 450 | 450 |
| Highway | Rodovia | 2.500 | 1.750 | 375 | 375 |
| Industrial | Área industrial | 2.500 | 1.750 | 375 | 375 |
| Pasture | Pastagem | 2.000 | 1.400 | 300 | 300 |
| PermanentCrop | Cultura permanente | 2.500 | 1.750 | 375 | 375 |
| Residential | Área residencial | 3.000 | 2.100 | 450 | 450 |
| River | Rio | 2.500 | 1.750 | 375 | 375 |
| SeaLake | Mar ou lago | 3.000 | 2.100 | 450 | 450 |
| **Total** | — | **27.000** | **18.900** | **4.050** | **4.050** |

O conjunto apresenta distribuição relativamente equilibrada, embora não perfeitamente balanceada. A classe minoritária, Pasture, possui 2.000 imagens, enquanto as classes majoritárias possuem 3.000, resultando em uma razão de desbalanceamento de 1,5. Como a diferença é moderada, não foram utilizadas técnicas específicas de rebalanceamento nem ponderação da função de perda.

![Distribuição das classes](figuras/01_distribuicao_classes.png)

*Figura 1 – Distribuição das imagens entre as dez classes do EuroSAT.*

### 2.2. Visualização das imagens

Foi construída uma grade com cinco imagens de cada classe, totalizando 50 exemplos selecionados com semente fixa. A visualização permite observar diferenças de textura, tonalidade, geometria e organização espacial, assim como possíveis semelhanças entre classes agrícolas e entre estruturas lineares, como rios e rodovias.

![Cinco imagens de cada classe](figuras/02_exemplos_classes.png)

*Figura 2 – Exemplos de imagens RGB das dez classes do dataset.*

### 2.3. Divisão estratificada

O conjunto foi separado em 70% para treinamento (18.900 imagens), 15% para validação (4.050 imagens) e 15% para teste (4.050 imagens), utilizando `train_test_split` com estratificação e semente aleatória 42. A divisão preservou a proporção das classes, conforme apresentado na tabela da seção 2.1.

A verificação da interseção dos índices confirmou a inexistência de imagens compartilhadas entre os subconjuntos. Os mesmos índices foram utilizados nos dois experimentos, evitando que diferenças de composição dos conjuntos influenciassem a comparação.

### 2.4. Normalização dos canais RGB

As imagens foram convertidas em tensores `float32` por meio de `ToTensor`, com dimensões 3 × 64 × 64 e intensidades inicialmente no intervalo [0, 1]. Foram calculadas a média e a variância populacional dos pixels de cada canal utilizando exclusivamente as imagens originais do conjunto de treinamento:

$$
\mu_c=\frac{1}{N}\sum_{i=1}^{N}x_{ic}, \qquad
\sigma_c=\sqrt{\frac{1}{N}\sum_{i=1}^{N}x_{ic}^{2}-\mu_c^2}
$$

Em que $N$ representa o número total de pixels de um canal no conjunto de treinamento. A padronização Z-score é dada por:

$$
z_{ic}=\frac{x_{ic}-\mu_c}{\sigma_c}
$$

| Canal | Média | Desvio-padrão |
|---|---:|---:|
| Vermelho (R) | 0,343901 | 0,202425 |
| Verde (G) | 0,379954 | 0,136683 |
| Azul (B) | 0,407549 | 0,115408 |

As estatísticas acima foram utilizadas em `transforms.Normalize` para os três subconjuntos. A verificação das imagens de treinamento normalizadas apresentou média aproximadamente zero e desvio-padrão igual a um para cada canal. A transformação de validação e teste não empregou suas próprias estatísticas, evitando vazamento de informações.

### 2.5. DataLoaders

Os subconjuntos foram disponibilizados mediante `DataLoader`, utilizando mini-batches de tamanho 64, com embaralhamento exclusivamente no treinamento. Foram obtidos 296 mini-batches de treino, 64 de validação e 64 de teste, incluindo os mini-batches finais incompletos. Os rótulos foram mantidos como inteiros `int64`, correspondentes aos índices de 0 a 9.

## 3. Implementação da CNN

A arquitetura foi implementada em uma classe `CNN` que herda de `nn.Module`, seguindo a topologia especificada no enunciado. A rede possui três blocos convolucionais, cada um composto por uma convolução 3 × 3, ativação ReLU e Max Pooling 2 × 2.

As convoluções utilizam stride igual a 1 e padding de zeros igual a 1, preservando a dimensão espacial. O Max Pooling utiliza janela 2 × 2 e stride 2, reduzindo pela metade a altura e a largura dos mapas de características.

| Camada | Dimensão da saída (sem batch) | Parâmetros treináveis |
|---|---|---:|
| Entrada | 3 × 64 × 64 | 0 |
| Conv2d + ReLU | 32 × 64 × 64 | 896 |
| MaxPool2d | 32 × 32 × 32 | 0 |
| Conv2d + ReLU | 64 × 32 × 32 | 18.496 |
| MaxPool2d | 64 × 16 × 16 | 0 |
| Conv2d + ReLU | 128 × 16 × 16 | 73.856 |
| MaxPool2d | 128 × 8 × 8 | 0 |
| Flatten | 8.192 | 0 |
| Linear + ReLU | 128 | 1.048.704 |
| Linear (saída) | 10 | 1.290 |
| **Total** | — | **1.143.242** |

A dimensão espacial de saída da convolução pode ser determinada por:

$$
H_{out}=\left\lfloor\frac{H_{in}+2P-K}{S}\right\rfloor+1
$$

Com kernel $K=3$, padding $P=1$ e stride $S=1$, a dimensão espacial é preservada. Após três operações de Max Pooling, a resolução passa de 64 × 64 para 32 × 32, 16 × 16 e, finalmente, 8 × 8. Assim, o achatamento dos 128 mapas de características produz $128\times8\times8=8192$ atributos.

A primeira camada totalmente conectada concentra aproximadamente 91,7% dos parâmetros treináveis, o que representa uma elevada capacidade de ajuste e pode favorecer o sobreajuste quando não há regularização suficiente.

### 3.1. Função de perda e hiperparâmetros

A camada de saída possui dez neurônios que produzem logits, sem função de ativação. Foi utilizada a função `CrossEntropyLoss`, que combina internamente `LogSoftmax` e `NLLLoss`. Para uma amostra de classe verdadeira $y$, a perda é dada por:

$$
\mathcal{L}=-\log\left(\frac{e^{z_y}}{\sum_{j=1}^{10}e^{z_j}}\right)
$$

A classificação é realizada por `argmax` sobre os logits. A Softmax é utilizada apenas externamente na avaliação para obter os valores de probabilidade associados às previsões, não como camada da arquitetura.

| Hiperparâmetro | Configuração em ambos os experimentos |
|---|---|
| Otimizador | Adam |
| Learning rate | 0,001 |
| Função de perda | CrossEntropyLoss |
| Épocas | 30 |
| Batch size | 64 |
| Semente aleatória | 42 |
| Patience (simulação) | 5 |
| Seleção de pesos | Menor loss de validação |
| Dispositivo | CPU |

A verificação da propagação direta produziu uma saída de dimensão [64, 10] e loss inicial de 2,300760, próxima de $\ln(10)\approx2,302585$, valor de referência para uma distribuição uniforme de probabilidades entre as dez classes.

## 4. Treinamento e Monitoramento da CNN Convencional

A CNN sem Data Augmentation foi treinada durante 30 épocas, registrando a perda média por amostra e a acurácia de treinamento e validação a cada época. Durante a validação, o modelo foi colocado em modo de avaliação, sem cálculo de gradientes ou atualização dos pesos. Foram armazenados checkpoints por época e os melhores pesos foram selecionados exclusivamente pela menor loss de validação.

### 4.1. Curvas de aprendizagem e análise de overfitting

![Curvas da CNN convencional](figuras/03_curvas_cnn_baseline.png)

*Figura 3 – Curvas de perda e acurácia de treinamento e validação da CNN convencional.*

| Métrica | Melhor época (7) | Última época (30) |
|---|---:|---:|
| Loss de treinamento | 0,172079 | 0,007349 |
| Loss de validação | 0,323320 | 0,657455 |
| Acurácia de treinamento | 93,93% | 99,79% |
| Acurácia de validação | 89,41% | 89,51% |
| Loss Gap | 0,151240 | 0,650106 |
| Accuracy Gap (p.p.) | 4,523810 | 10,282187 |

O modelo apresentou redução progressiva da perda de treinamento e atingiu sua menor perda de validação na época 7. Nas épocas seguintes, a acurácia de treinamento aproximou-se de 100%, enquanto a acurácia de validação permaneceu aproximadamente na faixa de 85% a 90%. A perda de validação aumentou para 0,657455 na última época, mais que o dobro do mínimo observado.

A diferença entre as métricas de treino e validação aumentou substancialmente, evidenciando sobreajuste. A perda crescente, mesmo com acurácia de validação relativamente estável, é compatível com previsões incorretas mais confiantes, embora a curva isoladamente não permita confirmar a contribuição de cada amostra.

### 4.2. Parada antecipada

Foi simulada uma estratégia de *Early Stopping* com paciência de cinco épocas consecutivas sem redução da perda de validação. As 30 épocas foram executadas integralmente, permitindo analisar retrospectivamente o efeito de uma eventual interrupção.

A parada simulada ocorreria na época 12 e preservaria os pesos da época 7, correspondentes à menor loss de validação de 0,323320. Assim, seria possível economizar 18 épocas (60% do treinamento previsto) sem perder o melhor resultado observado pelo critério adotado. A parada antecipada mostrou-se vantajosa para o modelo convencional.

## 5. Avaliação da CNN Convencional no Teste

Os pesos da época 7 foram restaurados e avaliados sobre as 4.050 imagens do conjunto de teste. A loss de teste foi de 0,325566, com 3.655 acertos e 395 erros.

### 5.1. Métricas de classificação

| Classe | Precisão | Recall | F1-score | Amostras |
|---|---:|---:|---:|---:|
| AnnualCrop | 0,836364 | 0,920000 | 0,876190 | 450 |
| Forest | 0,935897 | 0,973333 | 0,954248 | 450 |
| HerbaceousVegetation | 0,900000 | 0,860000 | 0,879545 | 450 |
| Highway | 0,925566 | 0,762667 | 0,836257 | 375 |
| Industrial | 0,903226 | 0,970667 | 0,935733 | 375 |
| Pasture | 0,864780 | 0,916667 | 0,889968 | 300 |
| PermanentCrop | 0,809524 | 0,861333 | 0,834625 | 375 |
| Residential | 0,970787 | 0,960000 | 0,965363 | 450 |
| River | 0,881543 | 0,853333 | 0,867209 | 375 |
| SeaLake | 0,990476 | 0,924444 | 0,956322 | 450 |
| **Média macro** | **0,901816** | **0,900244** | **0,899546** | **4.050** |

**Acurácia global: 0,902469 (90,25%).**

As médias macro correspondem à média aritmética das métricas calculadas individualmente para as dez classes, atribuindo a mesma importância a cada categoria. Para cada classe, a precisão mede a proporção de acertos entre as previsões daquela classe, o recall mede a proporção de amostras reais corretamente recuperadas, e o F1-score representa a média harmônica entre precisão e recall.

![Métricas por classe da CNN convencional](figuras/04_metricas_classes_baseline.png)

*Figura 4 – Precisão, recall e F1-score por classe, sem Data Augmentation.*

Residential apresentou o maior F1-score (96,54%), seguida por SeaLake (95,63%) e Forest (95,42%). PermanentCrop obteve o menor F1-score (83,46%), enquanto Highway apresentou o menor recall (76,27%), com apenas 286 das 375 imagens corretamente reconhecidas.

### 5.2. Matriz de confusão

![Matriz de confusão da CNN convencional](figuras/05_matriz_confusao_baseline.png)

*Figura 5 – Matriz de confusão 10 × 10 da CNN convencional no teste, com classes reais nas linhas e preditas nas colunas.*

### 5.3. Três pares de classes mais confundidos

Para identificar os principais pares confundidos, foram somados os elementos simétricos fora da diagonal principal da matriz de confusão:

$$
C(i,j)=M_{ij}+M_{ji},\qquad i<j
$$

Esse procedimento permite contabilizar as duas direções do erro sem duplicar os pares.

| Classe A | Classe B | A → B | B → A | Total |
|---|---|---:|---:|---:|
| HerbaceousVegetation | PermanentCrop | 25 | 18 | 43 |
| AnnualCrop | PermanentCrop | 21 | 19 | 40 |
| Highway | River | 27 | 10 | 37 |
| **Total** | — | **73** | **47** | **120** |

Os três pares representam 120 dos 395 erros, ou aproximadamente 30,38% das classificações incorretas.

![Pares confundidos pela CNN convencional](figuras/06_pares_confundidos_baseline.png)

*Figura 6 – Três pares mais confundidos pela CNN convencional.*

### 5.4. Análise visual das classificações incorretas

![Imagens classificadas incorretamente pela CNN convencional](figuras/07_imagens_incorretas_baseline.png)

*Figura 7 – Exemplos reais de erros da CNN convencional, com classe real, classe predita e probabilidade atribuída à previsão.*

**HerbaceousVegetation × PermanentCrop:** na primeira linha da figura, observam-se regiões de vegetação com tonalidades verdes, azuladas e amarronzadas, texturas irregulares e limites pouco definidos. Esses aspectos podem dificultar a distinção entre vegetação herbácea e culturas permanentes, especialmente quando as estruturas de cultivo não estão claramente visíveis.

**AnnualCrop × PermanentCrop:** os exemplos da segunda linha apresentam talhões retangulares, faixas agrícolas e contrastes semelhantes entre solo exposto e vegetação. Uma imagem RGB isolada não fornece informações temporais sobre a duração do ciclo agrícola, fator que também limita a distinção entre culturas anuais e permanentes. Dois exemplos de AnnualCrop receberam previsões incorretas de PermanentCrop com probabilidades de 93,32% e 98,33%.

**Highway × River:** os exemplos da terceira linha apresentam estruturas lineares ou curvilíneas, frequentemente delimitadas por vegetação ou vias paralelas. A resolução espacial pode dificultar a identificação de elementos discriminativos, como veículos, pavimentação e margens de cursos d'água. Esses padrões espaciais semelhantes podem explicar parte das confusões.

As explicações constituem hipóteses fundamentadas nas características visuais observadas, não uma demonstração causal do funcionamento interno da rede. As probabilidades da Softmax também não constituem, por si só, medidas calibradas de confiança.

## 6. CNN com Data Augmentation

O segundo experimento foi realizado com uma nova instância da mesma CNN, inicializada com a mesma semente, sem reutilizar os pesos treinados no primeiro experimento. Foram preservados os hiperparâmetros, os índices dos subconjuntos e as estatísticas RGB originais.

### 6.1. Transformações aplicadas

| Transformação | Configuração |
|---|---|
| RandomHorizontalFlip | Probabilidade de 0,5 |
| RandomVerticalFlip | Probabilidade de 0,5 |
| RandomRotation | Ângulo aleatório entre −15° e +15° |
| Interpolação da rotação | Bilinear |
| Preenchimento da rotação | Aproximação da média RGB de treinamento |
| ToTensor e Normalize | Mesmas operações da CNN convencional |

As transformações foram aplicadas dinamicamente às 18.900 imagens de treinamento, sem aumento físico do número de arquivos. A validação e o teste permaneceram inalterados, recebendo apenas conversão em tensor e normalização.

![Exemplos de Data Augmentation](figuras/08_exemplos_augmentation.png)

*Figura 8 – Exemplos de imagens de treinamento e suas variações produzidas pelas transformações aleatórias.*

### 6.2. Justificativa das transformações aplicadas

Espelhamentos horizontais e verticais e rotações aleatórias são adequados à classificação de imagens de satélite porque a categoria de uso e cobertura do solo, em geral, não depende da orientação da cena. Uma floresta, uma pastagem, um rio ou uma região industrial tende a manter sua identidade semântica após essas transformações. Rotações moderadas ajudam a preservar o conteúdo relevante, embora possam introduzir bordas artificiais ou recortar pequenas regiões nas extremidades.

Ao apresentar diferentes versões das imagens a cada época, o Data Augmentation reduz a dependência de orientações específicas e dificulta a memorização de padrões particulares do conjunto original. Dessa forma, pode favorecer a aprendizagem de características mais robustas relacionadas à textura, à geometria e à organização espacial da cobertura do solo.

Essas transformações aleatórias não devem ser aplicadas à validação e ao teste neste experimento, pois esses conjuntos têm a finalidade de medir o desempenho em condições fixas, independentes e reproduzíveis. Alterá-los aleatoriamente introduziria variação na avaliação e dificultaria a comparação direta dos modelos. Portanto, os dois conjuntos recebem somente `ToTensor` e normalização Z-score, utilizando as estatísticas calculadas no treinamento original.

### 6.3. Treinamento e monitoramento

![Curvas da CNN com Data Augmentation](figuras/09_curvas_cnn_augmented.png)

*Figura 9 – Curvas de perda e acurácia da CNN treinada com Data Augmentation.*

O modelo com Data Augmentation atingiu sua menor perda de validação de 0,201187 na época 29, com acurácia de treinamento de 96,53% e de validação de 94,07%. As curvas apresentaram oscilações de validação, mas a diferença entre treinamento e validação permaneceu consideravelmente menor que a observada no modelo convencional ao final do treinamento.

A simulação de Early Stopping, mantendo `patience=5`, indicou uma possível interrupção na época 20, com recuperação dos pesos da época 15 (loss de validação de 0,227429). Entretanto, o menor valor de loss ocorreu posteriormente, na época 29. Logo, a interrupção teria sido prematura para este experimento. Os melhores pesos das 30 épocas completas foram utilizados na avaliação final, seguindo o mesmo procedimento do modelo convencional.

## 7. Avaliação da CNN com Data Augmentation no Teste

A CNN com Data Augmentation foi avaliada sobre as mesmas 4.050 imagens de teste, utilizando os pesos correspondentes à época 29. Foram obtidas 3.831 classificações corretas e 219 incorretas, conforme a matriz de confusão.

### 7.1. Métricas de classificação

| Classe | Precisão | Recall | F1-score | Amostras |
|---|---:|---:|---:|---:|
| AnnualCrop | 0,919565 | 0,940000 | 0,929670 | 450 |
| Forest | 0,964758 | 0,973333 | 0,969027 | 450 |
| HerbaceousVegetation | 0,918367 | 0,900000 | 0,909091 | 450 |
| Highway | 0,958791 | 0,930667 | 0,944520 | 375 |
| Industrial | 0,983333 | 0,944000 | 0,963265 | 375 |
| Pasture | 0,966216 | 0,953333 | 0,959732 | 300 |
| PermanentCrop | 0,933908 | 0,866667 | 0,899032 | 375 |
| Residential | 0,942797 | 0,988889 | 0,965293 | 450 |
| River | 0,893827 | 0,965333 | 0,928205 | 375 |
| SeaLake | 0,986667 | 0,986667 | 0,986667 | 450 |
| **Média macro** | **0,946823** | **0,944889** | **0,945450** | **4.050** |

**Acurácia global: 0,945926 (94,59%).**

![Métricas por classe da CNN com Data Augmentation](figuras/10_metricas_classes_augmented.png)

*Figura 10 – Precisão, recall e F1-score por classe, com Data Augmentation.*

SeaLake apresentou o maior F1-score (98,67%). PermanentCrop permaneceu como a classe de menor F1-score (89,90%), mas obteve melhoria em relação à CNN convencional. Highway apresentou aumento substancial do recall, passando de 76,27% para 93,07%, com 349 das 375 imagens corretamente classificadas.

### 7.2. Matriz de confusão e principais pares

![Matriz de confusão da CNN com Data Augmentation](figuras/11_matriz_confusao_augmented.png)

*Figura 11 – Matriz de confusão 10 × 10 da CNN com Data Augmentation no teste.*

| Classe A | Classe B | A → B | B → A | Total |
|---|---|---:|---:|---:|
| HerbaceousVegetation | PermanentCrop | 9 | 28 | 37 |
| AnnualCrop | PermanentCrop | 10 | 12 | 22 |
| Highway | River | 16 | 2 | 18 |
| **Total** | — | **35** | **42** | **77** |

![Pares confundidos pela CNN com Data Augmentation](figuras/12_pares_confundidos_augmented.png)

*Figura 12 – Três pares mais confundidos pela CNN com Data Augmentation.*

Os mesmos três pares permaneceram como os mais confundidos, embora com redução do número total de erros em cada par. Juntos, representam 77 dos 219 erros do segundo modelo, aproximadamente 35,16% das classificações incorretas.

### 7.3. Análise visual das classificações incorretas

![Imagens classificadas incorretamente pela CNN com Data Augmentation](figuras/13_imagens_incorretas_augmented.png)

*Figura 13 – Exemplos de erros da CNN com Data Augmentation.*

Os exemplos da primeira linha ainda apresentam regiões de vegetação com limites irregulares e texturas que se assemelham às culturas permanentes. Na segunda linha, persistem os padrões de talhões agrícolas e faixas de cultivo compartilhados entre AnnualCrop e PermanentCrop. Na terceira linha, rodovias e rios apresentam traçados alongados e regiões adjacentes semelhantes.

A persistência dessas confusões indica que a diversidade de orientações não elimina ambiguidades semânticas decorrentes da informação RGB e da resolução das imagens. Um exemplo de Highway foi classificado como River com probabilidade de 98,83%, reforçando a necessidade de cautela ao interpretar probabilidades elevadas como garantia de acerto.

## 8. Comparação dos Experimentos

### 8.1. Curvas de aprendizagem e generalização

![Comparação das curvas de aprendizagem](figuras/14_comparacao_curvas.png)

*Figura 14 – Comparação das curvas de loss e acurácia dos dois experimentos.*

Para quantificar a distância entre as curvas, foram utilizadas as diferenças:

$$
Gap_{loss}=Loss_{val}-Loss_{train}
$$

$$
Gap_{acc}=100(Acc_{train}-Acc_{val})
$$

| Indicador | Sem Augmentation | Com Augmentation |
|---|---:|---:|
| Melhor época | 7 | 29 |
| Menor loss de validação | 0,323320 | 0,201187 |
| Acurácia de treino na melhor época | 93,93% | 96,53% |
| Acurácia de validação na melhor época | 89,41% | 94,07% |
| Loss Gap na melhor época | 0,151240 | 0,102405 |
| Accuracy Gap na melhor época (p.p.) | 4,523810 | 2,460317 |
| Loss Gap na última época | 0,650106 | 0,191669 |
| Accuracy Gap na última época (p.p.) | 10,282187 | 4,721340 |

![Comparação dos gaps](figuras/15_comparacao_gaps.png)

*Figura 15 – Diferenças entre as curvas de treinamento e validação.*

A menor loss de validação passou de 0,323320 para 0,201187, representando redução de aproximadamente 37,77%. Na última época, o gap de acurácia diminuiu de 10,28 para 4,72 pontos percentuais, e o gap de loss passou de 0,650106 para 0,191669. Os resultados indicam menor sobreajuste com Data Augmentation, embora ainda existam diferenças entre os desempenhos de treinamento e validação.

As métricas registradas durante o treinamento com Data Augmentation são obtidas sobre imagens transformadas e enquanto os pesos são atualizados. Para complementar a comparação, os melhores modelos foram avaliados novamente, sem atualização de pesos, sobre as mesmas imagens originais de treinamento e validação:

| Indicador (pesos selecionados) | Sem Augmentation | Com Augmentation |
|---|---:|---:|
| Loss no treino original | 0,102944 | 0,061755 |
| Loss na validação | 0,323320 | 0,201187 |
| Acurácia no treino original | 96,74% | 97,81% |
| Acurácia na validação | 89,41% | 94,07% |
| Loss Gap | 0,220376 | 0,139431 |
| Accuracy Gap (p.p.) | 7,333333 | 3,735450 |

A avaliação complementar em condições idênticas confirma a redução dos gaps nos modelos selecionados, além da melhoria da acurácia de validação. Assim, a diferença observada não se explica apenas pelo aumento da dificuldade das imagens de treinamento transformadas.

### 8.2. Comparação da parada antecipada

| Indicador | Sem Augmentation | Com Augmentation |
|---|---:|---:|
| Patience | 5 | 5 |
| Época de interrupção simulada | 12 | 20 |
| Melhor época antes da parada | 7 | 15 |
| Menor loss antes da parada | 0,323320 | 0,227429 |
| Melhor época nas 30 épocas | 7 | 29 |
| Menor loss nas 30 épocas | 0,323320 | 0,201187 |
| Épocas potencialmente economizadas | 18 | 10 |

O critério de parada antecipada teria preservado o melhor desempenho da CNN convencional, mas impediria a CNN com Data Augmentation de alcançar sua melhor época. Isso evidencia que o aumento de dados pode prolongar o processo de aprendizagem e que a escolha da paciência deve considerar as oscilações da loss de validação. Uma paciência maior poderia ser investigada em trabalhos futuros. Nos dois experimentos realizados, a parada foi simulada, não executada; a avaliação utiliza o mínimo de validação entre as 30 épocas completas.

### 8.3. Comparação das métricas globais no teste

| Métrica | Sem Augmentation | Com Augmentation | Diferença (p.p.) |
|---|---:|---:|---:|
| Acurácia | 90,2469% | 94,5926% | +4,345679 |
| Precisão macro | 90,1816% | 94,6823% | +4,500672 |
| Recall macro | 90,0244% | 94,4889% | +4,464444 |
| F1-score macro | 89,9546% | 94,5450% | +4,590399 |

![Comparação das métricas globais](figuras/16_comparacao_metricas_globais.png)

*Figura 16 – Comparação das métricas globais no conjunto de teste.*

A CNN com Data Augmentation apresentou melhoria em todas as métricas globais. A acurácia aumentou 4,35 pontos percentuais, enquanto o F1-score macro aumentou 4,59 pontos percentuais. O número de erros diminuiu de 395 para 219, correspondendo a 176 classificações corretas adicionais e redução relativa de aproximadamente 44,56% dos erros.

### 8.4. Comparação do F1-score por classe

| Classe | Sem Augmentation | Com Augmentation | Diferença (p.p.) |
|---|---:|---:|---:|
| AnnualCrop | 0,876190 | 0,929670 | +5,347985 |
| Forest | 0,954248 | 0,969027 | +1,477818 |
| HerbaceousVegetation | 0,879545 | 0,909091 | +2,954545 |
| Highway | 0,836257 | 0,944520 | +10,826231 |
| Industrial | 0,935733 | 0,963265 | +2,753266 |
| Pasture | 0,889968 | 0,959732 | +6,976391 |
| PermanentCrop | 0,834625 | 0,899032 | +6,440649 |
| Residential | 0,965363 | 0,965293 | −0,007029 |
| River | 0,867209 | 0,928205 | +6,099646 |
| SeaLake | 0,956322 | 0,986667 | +3,034483 |

![Comparação do F1-score por classe](figuras/17_comparacao_f1_classes.png)

*Figura 17 – Comparação do F1-score das dez classes.*

Houve melhoria em nove das dez classes. Highway apresentou o maior ganho de F1-score, de 10,83 pontos percentuais, seguido por Pasture (6,98 p.p.), PermanentCrop (6,44 p.p.) e River (6,10 p.p.). A classe Residential apresentou variação negativa de apenas 0,007 ponto percentual, mantendo desempenho praticamente inalterado. Nessa classe, o recall aumentou, mas a precisão diminuiu, explicando a pequena redução do F1-score.

### 8.5. Comparação dos pares mais confundidos

| Par de classes | Sem Augmentation | Com Augmentation | Redução absoluta | Redução relativa |
|---|---:|---:|---:|---:|
| HerbaceousVegetation ↔ PermanentCrop | 43 | 37 | 6 | 13,95% |
| AnnualCrop ↔ PermanentCrop | 40 | 22 | 18 | 45,00% |
| Highway ↔ River | 37 | 18 | 19 | 51,35% |
| **Total** | **120** | **77** | **43** | **35,83%** |

![Comparação dos pares confundidos](figuras/18_comparacao_pares_confundidos.png)

*Figura 18 – Comparação dos erros nos três principais pares de classes.*

A maior redução relativa foi observada no par Highway e River, com diminuição de 51,35% dos erros. Isso é compatível com a hipótese de que o aumento da diversidade de orientações favoreceu a identificação de estruturas lineares. No par AnnualCrop e PermanentCrop, os erros diminuíram 45,00%.

Embora HerbaceousVegetation e PermanentCrop tenham apresentado redução total de seis erros, a análise direcional revela uma limitação: os erros de HerbaceousVegetation para PermanentCrop diminuíram de 25 para 9, enquanto os de PermanentCrop para HerbaceousVegetation aumentaram de 18 para 28. Portanto, a melhoria global não implica redução de todos os tipos de erro. Esse comportamento evidencia a necessidade de analisar as matrizes de confusão em conjunto com as métricas agregadas.

## 9. Conclusão

A CNN implementada em PyTorch apresentou desempenho satisfatório na classificação de imagens RGB do EuroSAT, seguindo a arquitetura especificada, composta por três blocos convolucionais e duas camadas totalmente conectadas. O modelo convencional atingiu acurácia de 90,25% e F1-score macro de 89,95%, mas apresentou sobreajuste após a época de menor perda de validação.

A aplicação de espelhamentos horizontais, verticais e rotações aleatórias exclusivamente no conjunto de treinamento melhorou a generalização neste experimento. A CNN com Data Augmentation atingiu acurácia de 94,59% e F1-score macro de 94,55%, reduzindo o número total de erros em 44,56% e diminuindo a distância entre treinamento e validação. A análise da parada antecipada demonstrou que uma paciência de cinco épocas seria adequada para o modelo convencional, mas insuficiente para preservar o melhor resultado do modelo aumentado.

Os três principais pares confundidos permaneceram relacionados às semelhanças visuais entre culturas agrícolas, vegetação e estruturas lineares. Apesar disso, o Data Augmentation reduziu a soma dos erros em todos esses pares. Permanecem limitações decorrentes da resolução espacial e do uso exclusivo de informações RGB. Além disso, os resultados correspondem a uma divisão estratificada e uma semente experimental; a robustez em outras divisões, regiões geográficas ou condições de aquisição exigiria avaliações adicionais. Como trabalhos futuros, poderiam ser investigadas informações multiespectrais e temporais, outras estratégias de regularização e divisões geograficamente independentes.

## 10. Referências

HELBER, P.; BISCHKE, B.; DENGEL, A.; BORTH, D. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, v. 12, n. 7, p. 2217–2226, 2019. DOI: 10.1109/JSTARS.2019.2918242. Repositório: https://github.com/phelber/EuroSAT.

PYTORCH. *PyTorch Documentation*. Disponível em: https://docs.pytorch.org/docs/stable/.

TORCHVISION. *EuroSAT Dataset*. Disponível em: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html.

SCIKIT-LEARN. *Model evaluation: quantifying the quality of predictions*. Disponível em: https://scikit-learn.org/stable/modules/model_evaluation.html.
