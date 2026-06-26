# 🎓 Previsão de Rendimento Escolar com Inteligência Artificial

Este repositório contém uma aplicação web interativa desenvolvida com **Streamlit** que utiliza um modelo de **Rede Neural Artificial (MLP - Multi-layer Perceptron)** para prever a faixa de rendimento acadêmico de estudantes (Alto, Médio ou Baixo).

O projeto foi desenvolvido como parte de um trabalho de análise de dados e machine learning voltado para a área educacional.

## 🚀 Funcionalidades
* **Previsão em Tempo Real:** Uma interface simples onde você insere os dados do aluno e recebe a classificação instantaneamente.
* **Modelo de Rede Neural:** Utiliza uma arquitetura MLP treinada para reconhecer relações complexas e não-lineares entre hábitos de vida e desempenho escolar.
* **Interface Fluida:** Layout limpo, responsivo e intuitivo dividido em colunas estruturadas.

## 🧠 Sobre o Modelo e Experimentos
Antes da escolha do modelo final, foram testados e avaliados múltiplos algoritmos clássicos de classificação para encontrar a melhor taxa de acerto (acurácia):
1.  **KNN (K-Nearest Neighbors)** com validação cruzada K-Fold (Acurácia média: ~68.4%)
2.  **SVM (Support Vector Machine)** com kernel polinomial (Acurácia: ~76.0%)
3.  **Random Forest** com balanceamento de classes (Acurácia: ~74.0%)
4.  **Rede Neural Artificial (MLPClassifier):** Escolhida como o **modelo final** devido ao seu excelente desempenho geral, alcançando **77% de acurácia** e demonstrando maior capacidade de generalização para os dados.

Os dados utilizados incluem 10.000 registros de alunos, analisando as seguintes variáveis preditoras:
* Horas de estudo (`study_hours`)
* Frequência escolar % (`attendance`)
* Horas de sono (`sleep_hours`)
* Uso de internet (`internet_usage`)
* Trabalhos concluídos (`assignments_completed`)
* Nota anterior (`previous_score`)

## 📁 Estrutura do Repositório
* `app.py`: Código principal da aplicação Streamlit.
* `modelo_mlp_alunos.pkl`: Arquivo compactado (pickle) contendo o modelo MLP treinado, o `StandardScaler` e o `LabelEncoder`.
* `trabalho final.ipynb`: O notebook Jupyter original contendo toda a esteira de Ciência de Dados: análise exploratória, tratamento de dados, engenharia de recursos, testes comparativos de modelos e o treinamento final da rede neural.
* `requirements.txt`: Lista de bibliotecas Python necessárias para rodar o projeto.

