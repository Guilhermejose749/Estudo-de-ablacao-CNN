Implementação e Estudo de Ablação em Redes Neurais Convolucionais (CNNs)

## 1. Introdução e Contextualização
Este relatório sintetiza os resultados obtidos no desenvolvimento e análise de Redes Neurais Convolucionais (CNNs), aplicadas aos conjuntos de dados MNIST e CIFAR-10. O objetivo principal foi não apenas encontrar uma arquitetura otimizada, mas também avaliar, por meio de um **estudo de ablação**, a importância de componentes estruturais como as camadas de regularização (**Dropout**) e de subamostragem espacial (**Max Pooling**).

## 2. Metodologia e Otimização da Arquitetura
Para o treinamento, foi implementada uma CNN modular construída no framework PyTorch, suportando configurações flexíveis de blocos convolucionais. O processo contou com as seguintes estratégias:
- **Early Stopping**: Implementado para monitorar a *validation loss* (com paciência ajustável), interrompendo o treinamento preventivamente para evitar *overfitting* e restaurando os melhores pesos encontrados na época mais eficiente.
- **Busca de Hiperparâmetros (Random Search)**: Utilizada para definir empiricamente as configurações ótimas da rede (número de blocos, quantidade de filtros, tamanhos de *kernel*, aplicação ou não de pooling por bloco, neurônios na camada *Fully Connected*, taxas de *dropout* e *learning rate*). Para as análises comparativas e divisões dos dataloaders (80% treino e 20% validação), foram fixadas sementes de reprodutibilidade (`SEED = 42`).

### 2.1 Resultados da Otimização (Dataset MNIST)
Durante a execução do *Random Search* de 10 tentativas para o MNIST, a melhor arquitetura obtida consistiu em:
- **Blocos Convolucionais**: 1 único bloco contendo 3 convoluções sequenciais de 16 canais (Kernel 3x3), seguidas por uma camada de *Max Pooling*.
- **Hiperparâmetros do Classificador**: Otimizador Adam, *Learning Rate* de 0.0005, *Dropout* severo de 0.5, e 128 neurônios na camada oculta.
- **Métricas Finais**: Esta configuração alcançou uma acurácia de validação de **99.13%** e, no momento da inferência com o conjunto oficial de teste (10.000 imagens), cravou uma acurácia de **99.24%** (Loss de 0.0234), com *Precision*, *Recall* e *F1-score* consistentemente altos (0.99~1.00) para todos os dígitos.

## 3. Estudo de Ablação
Após definir uma arquitetura base e os parâmetros de treinamento, foi executado o estudo de ablação, consistindo em remover sistematicamente as camadas de **Dropout** e **Max Pooling** e treinar a rede novamente para medir a degradação de desempenho sob as mesmas condições.

- **Comportamento no MNIST**: Por se tratar de um dataset de baixa complexidade (imagens em tons de cinza de dimensões 28x28, dígitos centralizados e com padrões majoritariamente lineares), a exclusão do *Dropout* e do *Pooling* resultou em diferenças apenas sutis. A natureza "simples" da tarefa torna a rede menos dependente de fortes mecanismos de generalização.
  
- **Comportamento no CIFAR-10**: Por outro lado, para o CIFAR-10 (imagens coloridas 3x32x32, fundos complexos e considerável ruído intraclasse do mundo real), a ablação causou uma perda expressiva de desempenho. A simples remoção da camada de *Dropout* expôs o modelo a um forte cenário de **overfitting**, onde a rede decorou o conjunto de treinamento, mas perdeu grande parte da capacidade preditiva ao deparar-se com os dados inéditos de teste. A remoção do *Pooling* também afetou o aprendizado hierárquico e espacial da rede.

## 4. Conclusão e Trabalhos Futuros
O desenvolvimento confirmou a capacidade de generalização e eficácia das arquiteturas modulares acompanhadas de boas práticas (Early Stopping + Tuning de Hiperparâmetros). Adicionalmente, o estudo de ablação deixou claro que a dependência de regularizadores está intrinsecamente ligada à complexidade da base de dados. 

**Oportunidades de Melhoria (Especialmente para o CIFAR-10):**
Visando mitigar o *overfitting* verificado sem afetar a complexidade do modelo, aponta-se para próximos estudos a adoção de:
1. **Batch Normalization (Normalização em Lote)**: Para estabilizar o fluxo dos gradientes e permitir convergências mais rápidas e robustas, sem depender puramente de restrições por *Dropout*.
2. **Data Augmentation (Aumento de Dados)**: Aplicação de transformações nas imagens durante o treino (rotações, flips horizontais, distorções de cor) para ensinar o modelo a focar nas características robustas do objeto e não no fundo, fundamental para conjuntos desafiadores como o CIFAR-10.
