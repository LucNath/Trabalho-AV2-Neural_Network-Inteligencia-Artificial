import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import time
import os

# Importar as classes e funções do neural_network.py
from neural_network import Perceptron, ADALINE, MultilayerPerceptron, RBF, calcular_metricas, calcular_matriz_confusao

# --- CONFIGURAÇÕES GERAIS ---
N_RODADAS = 500  # Mantém 5 para o teste no Colab. Muda para 500 no PC potente.
FILE_PATH = 'spiral_d.csv'
PASTA_RESULTADOS = 'resultados_testes' # Pasta onde tudo será salvo

# Cria a pasta de resultados se não existir
if not os.path.exists(PASTA_RESULTADOS):
    os.makedirs(PASTA_RESULTADOS)

# --- FUNÇÕES AUXILIARES ---
def carregar_dados(caminho):
    data = np.loadtxt(caminho, delimiter=',')
    X = data[:, :-1].T
    y = data[:, -1]
    # Normalização [-1, 1]
    X_norm = 2 * (X - np.min(X)) / (np.max(X) - np.min(X)) - 1
    return X_norm, y

def dividir_treino_teste(X, y, train_ratio=0.8):
    num_samples = X.shape[1]
    indices = np.random.permutation(num_samples)
    train_size = int(num_samples * train_ratio)
    train_idx, test_idx = indices[:train_size], indices[train_size:]
    return X[:, train_idx], y[train_idx], X[:, test_idx], y[test_idx]

def preparar_y_mlp(y):
    return y.reshape(1, -1)

# Funções para o ITEM 6 (Gráficos)
def plot_confusion_matrix(y_true, y_pred, titulo, nome_arquivo):
    """Gera e salva a matriz de confusão usando Seaborn"""
    try:
        tp, tn, fp, fn = calcular_matriz_confusao(y_true, y_pred)
        cm = np.array([[tp, fp], [fn, tn]])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Positivo (Prev)', 'Negativo (Prev)'],
                    yticklabels=['Positivo (Real)', 'Negativo (Real)'])
        plt.title(titulo)
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_RESULTADOS, nome_arquivo), dpi=150)
        plt.close()
    except Exception as e:
        print(f"Erro ao plotar matriz de confusão {nome_arquivo}: {e}")

def plot_learning_curve(history, titulo, nome_arquivo):
    """Gera e salva a curva de aprendizado"""
    try:
        plt.figure(figsize=(6, 4))
        plt.plot(history, linewidth=2)
        plt.title(titulo)
        plt.xlabel("Épocas")
        plt.ylabel("Erro")
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_RESULTADOS, nome_arquivo), dpi=150)
        plt.close()
    except Exception as e:
        print(f"Erro ao plotar curva de aprendizado {nome_arquivo}: {e}")

# =============================================================================
# INÍCIO DA SIMULAÇÃO
# =============================================================================
if __name__ == "__main__":
    X, y = carregar_dados(FILE_PATH)
    print(f"Dados carregados. X: {X.shape}, y: {y.shape}")

    # --- ITEM 2: Visualização Inicial ---
    print("Gerando gráfico inicial (Item 2)...")
    plt.figure(figsize=(8, 6))
    plt.scatter(X[0, :], X[1, :], c=y, cmap='viridis', edgecolors='k', s=40, alpha=0.8)
    plt.title("Visualização Inicial dos Dados 'spiral_d.csv'")
    plt.xlabel("Atributo 1")
    plt.ylabel("Atributo 2")
    plt.savefig(os.path.join(PASTA_RESULTADOS, "item2_visualizacao_inicial.png"), dpi=150)
    plt.close()

    # --- ESTRUTURAS DE DADOS ---
    modelos_nomes = ["Perceptron", "ADALINE", "MLP", "RBF"]
    metricas_nomes = ["Acurácia", "Sensibilidade", "Especificidade", "Precisão", "F1-Score"]
    # Para guardar todas as métricas de todas as rodadas (Item 7)
    resultados = {m: {met: [] for met in metricas_nomes} for m in modelos_nomes}

    # [ITEM 6] Estrutura para guardar os dados das Melhores e Piores rodadas
    # Inicializamos 'pior' com acurácia 2.0 (impossível) e 'melhor' com -1.0 (impossível)
    # para garantir que a primeira rodada os substitua.
    extremes = {
        m: {
            "melhor": {"acc": -1.0, "y_true": None, "y_pred": None, "hist": None},
            "pior":   {"acc":  2.0, "y_true": None, "y_pred": None, "hist": None}
        } for m in modelos_nomes
    }

    print(f"\n--- INICIANDO SIMULAÇÃO DE {N_RODADAS} RODADAS ---")
    start_total = time.time()

    for r in range(N_RODADAS):
        start_rodada = time.time()
        print(f"Rodada {r+1}/{N_RODADAS}...", end=" ")
        
        # 1. Divisão dos dados
        X_tr, y_tr, X_te, y_te = dividir_treino_teste(X, y)

        # =====================================================================
        # TREINO E TESTE DOS MODELOS
        # =====================================================================
        
        # --- PERCEPTRON ---
        perc = Perceptron(X_tr, y_tr, learning_rate=0.01, max_epoch=500, plot=False)
        perc.fit()
        y_pred_perc = perc.predict(X_te)
        m_perc = calcular_metricas(y_te, y_pred_perc)
        
        # Guarda métricas
        for i, met in enumerate(metricas_nomes): resultados["Perceptron"][met].append(m_perc[i])
        # Verifica se é extremo (Item 6)
        acc = m_perc[0] # Acurácia é o primeiro elemento
        if acc > extremes["Perceptron"]["melhor"]["acc"]:
            extremes["Perceptron"]["melhor"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_perc, "hist": perc.history}
        if acc < extremes["Perceptron"]["pior"]["acc"]:
            extremes["Perceptron"]["pior"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_perc, "hist": perc.history}

        # --- ADALINE ---
        adal = ADALINE(X_tr, y_tr, learning_rate=0.001, max_epoch=500, tol=1e-6, plot=False)
        adal.fit()
        X_te_bias = np.vstack((-np.ones((1, X_te.shape[1])), X_te))
        y_pred_adal = np.where(adal.w.T @ X_te_bias >= 0, 1, -1).flatten()
        m_adal = calcular_metricas(y_te, y_pred_adal)
        
        for i, met in enumerate(metricas_nomes): resultados["ADALINE"][met].append(m_adal[i])
        acc = m_adal[0]
        if acc > extremes["ADALINE"]["melhor"]["acc"]:
            extremes["ADALINE"]["melhor"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_adal, "hist": adal.history}
        if acc < extremes["ADALINE"]["pior"]["acc"]:
            extremes["ADALINE"]["pior"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_adal, "hist": adal.history}

        # --- MLP ---
        # Nota: Aumentei max_epoch para 1000 para dar mais tempo de convergência se necessário
        mlp = MultilayerPerceptron(X_tr, preparar_y_mlp(y_tr), topology=[10, 8], learning_rate=0.01, max_epoch=500, tol=1e-5)
        mlp.fit()
        y_pred_mlp = mlp.predict_classes(X_te)
        m_mlp = calcular_metricas(y_te, y_pred_mlp)
        
        for i, met in enumerate(metricas_nomes): resultados["MLP"][met].append(m_mlp[i])
        acc = m_mlp[0]
        if acc > extremes["MLP"]["melhor"]["acc"]:
            extremes["MLP"]["melhor"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_mlp, "hist": mlp.history}
        if acc < extremes["MLP"]["pior"]["acc"]:
            extremes["MLP"]["pior"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_mlp, "hist": mlp.history}

        # --- RBF ---
        rbf = RBF(X_tr, y_tr, num_hidden_neurons=30, learning_rate=0.01, max_epoch=500, tol=1e-5)
        rbf.fit()
        y_pred_rbf = rbf.predict(X_te)
        m_rbf = calcular_metricas(y_te, y_pred_rbf)
        
        for i, met in enumerate(metricas_nomes): resultados["RBF"][met].append(m_rbf[i])
        acc = m_rbf[0]
        if acc > extremes["RBF"]["melhor"]["acc"]:
            extremes["RBF"]["melhor"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_rbf, "hist": rbf.history}
        if acc < extremes["RBF"]["pior"]["acc"]:
            extremes["RBF"]["pior"] = {"acc": acc, "y_true": y_te, "y_pred": y_pred_rbf, "hist": rbf.history}

        print(f"({time.time() - start_rodada:.1f}s)")

    print(f"\n>>> SIMULAÇÃO FINALIZADA EM {(time.time() - start_total)/60:.1f} MINUTOS <<<")

    # --- ITEM 7: TABELA FINAL ---
    print("\n=== TABELA FINAL (ITEM 7) ===")
    for modelo in modelos_nomes:
        print(f"\n>> Modelo: {modelo}")
        if len(resultados[modelo]["Acurácia"]) > 0:
            print(f"{'Métrica':<15} | {'Média':<10} | {'Desvio':<10} | {'Max':<10} | {'Min':<10}")
            print("-" * 65)
            for metrica in metricas_nomes:
                vals = resultados[modelo][metrica]
                print(f"{metrica:<15} | {np.mean(vals):<10.4f} | {np.std(vals):<10.4f} | {np.max(vals):<10.4f} | {np.min(vals):<10.4f}")

    # --- ITEM 6: GERAR GRÁFICOS MELHOR/PIOR ---
    print(f"\n=== GERANDO GRÁFICOS DO ITEM 6 ===")
    print(f"Verifique a pasta: '{PASTA_RESULTADOS}'")
    
    for modelo in modelos_nomes:
        # Gráficos do Melhor Caso
        best = extremes[modelo]["melhor"]
        if best["y_true"] is not None:
            plot_confusion_matrix(best["y_true"], best["y_pred"], 
                                  f"{modelo} - Melhor Caso (Acc: {best['acc']:.4f})", 
                                  f"item6_{modelo}_melhor_MatrizConfusao.png")
        if best["hist"] is not None and len(best["hist"]) > 0:
             plot_learning_curve(best["hist"], 
                                f"{modelo} - Curva Aprendizado (Melhor Caso)", 
                                f"item6_{modelo}_melhor_CurvaAprendizado.png")
        
        # Gráficos do Pior Caso
        worst = extremes[modelo]["pior"]
        if worst["y_true"] is not None:
            plot_confusion_matrix(worst["y_true"], worst["y_pred"], 
                                  f"{modelo} - Pior Caso (Acc: {worst['acc']:.4f})", 
                                  f"item6_{modelo}_pior_MatrizConfusao.png")
        if worst["hist"] is not None and len(worst["hist"]) > 0:
            plot_learning_curve(worst["hist"], 
                                f"{modelo} - Curva Aprendizado (Pior Caso)", 
                                f"item6_{modelo}_pior_CurvaAprendizado.png")

    print("\nProcesso completo! Pode baixar a pasta de resultados.")