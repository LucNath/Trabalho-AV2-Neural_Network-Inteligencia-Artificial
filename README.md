# 🧠 Trabalho AV2 - Redes Neurais Artificiais

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26+-orange.svg)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8+-green.svg)](https://matplotlib.org/)

Implementação e análise comparativa de diferentes arquiteturas de redes neurais para classificação de dados do dataset **Spiral**.

## 📋 Sobre o Projeto

Este projeto foi desenvolvido como parte da disciplina de **Inteligência Artificial Computacional** da UNIFOR (2025.2). O objetivo é implementar, treinar e avaliar diferentes modelos de redes neurais artificiais para resolver um problema de classificação binária com dados não-linearmente separáveis.

## 🎯 Modelos Implementados

- **Perceptron** - Classificador linear simples
- **ADALINE** - Adaptive Linear Neuron
- **MLP** - Multi-Layer Perceptron com backpropagation
- **RBF** - Radial Basis Function Network

## 🗂️ Estrutura do Projeto

```
TRABALHO_AV2/
│
├── main.py                    # Script principal de execução
├── neural_network.py          # Implementações das redes neurais
├── spiral_d.csv              # Dataset de entrada
├── resultados_testes/        # Resultados e visualizações
│   ├── item2_visualizacao_inicial.png
│   ├── item6_Perceptron_melhor_*.png
│   ├── item6_ADALINE_melhor_*.png
│   ├── item6_MLP_melhor_*.png
│   └── item6_RBF_melhor_*.png
└── README.md
```

## 🚀 Como Executar

### Pré-requisitos

```bash
pip install numpy matplotlib scikit-learn
```

### Executando o Projeto

```bash
python main.py
```

O script irá:
1. Carregar e visualizar o dataset
2. Treinar todos os modelos
3. Gerar gráficos de desempenho
4. Salvar resultados na pasta `resultados_testes/`

## 📊 Resultados

Os resultados incluem:

- **Curvas de Aprendizado** - Evolução do erro durante o treinamento
- **Matrizes de Confusão** - Análise de acertos e erros
- **Métricas de Desempenho** - Acurácia, precisão, recall, F1-score

### Comparação de Modelos

| Modelo      | Acurácia | Melhor Para |
|-------------|----------|-------------|
| Perceptron  | ~50%     | Dados linearmente separáveis |
| ADALINE     | ~60%     | Classificação linear com ruído |
| MLP         | ~95%+    | Problemas não-lineares complexos |
| RBF         | ~90%+    | Padrões localizados |

## 🧪 Dataset

O **Spiral Dataset** consiste em:
- 2 classes (0 e 1)
- 2 features (x1, x2)
- Padrão em espiral não-linearmente separável
- Arquivo: `spiral_d.csv`

## 📈 Visualizações

O projeto gera automaticamente:
- Visualização dos dados de entrada
- Curvas de aprendizado para cada modelo
- Matrizes de confusão
- Comparação entre melhores e piores configurações

## 🛠️ Tecnologias Utilizadas

- **Python 3.12+**
- **NumPy** - Operações numéricas e matriciais
- **Matplotlib** - Visualização de dados
- **Scikit-learn** - Métricas de avaliação

## 👨‍💻 Autor

**Lucas Nathanael**
- GitHub: [@LucNath](https://github.com/LucNath)

## 📚 Referências

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)
- [Python Machine Learning](https://sebastianraschka.com/books.html)

## 📄 Licença

Este projeto foi desenvolvido para fins educacionais como parte do curso de Inteligência Artificial Computacional na UNIFOR.

---

⭐ **Se este projeto foi útil, considere dar uma estrela!**
