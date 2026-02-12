import numpy as np
import matplotlib.pyplot as plt
from time import time

class MultilayerPerceptron:
    def __init__(self,X_train:np.ndarray, Y_train:np.ndarray, topology:list, learning_rate = 1e-3, tol = 1e-5, max_epoch = 500):
        self.p, self.N = X_train.shape
        self.m = Y_train.shape[0]
        self.X_train = np.vstack((
            -np.ones((1,self.N)), X_train
        ))
        self.D = Y_train
        self.tol = tol
        self.lr = learning_rate
        self.history = [] # [ITEM 6] Histórico para curva de aprendizado

        topology.append(self.m)
        # print(topology)
        self.W = [None]*len(topology)
        Z = 0
        for i in range(len(self.W)):
            if i == 0:
                W = np.random.random_sample((topology[i],self.p+1))-.5
            else:
                W = np.random.random_sample((topology[i], topology[i-1]+1))-.5
            self.W[i] = W
            Z += W.size
        # print(f"Rede MLP com {Z} parâmetros")
        self.y = [None]*len(topology)
        self.u = [None]*len(topology)
        self.delta = [None]*len(topology)
        self.max_epoch = max_epoch
    
    def g(self,u):
        return (1-np.exp(-u))/(1+np.exp(-u))
    
    def g_d(self, u):
        y = self.g(u)
        return .5*(1 - y**2)
    
    def forward(self,x):
        n_current = x.shape[1]
        for i,W in enumerate(self.W):
            if i == 0:
                self.u[i] = W@x                
            else:
                yb = np.vstack((
                    -np.ones((1, n_current)), self.y[i-1]
                ))
                self.u[i] = W@yb
            self.y[i] = self.g(self.u[i])
    
    def predict(self, x):
        self.forward(x)
        return self.y[-1]

    def predict_classes(self, X):
        X_bias = np.vstack((-np.ones((1, X.shape[1])), X))
        self.forward(X_bias)
        Y_pred = self.y[-1]
        if Y_pred.shape[0] == 1:
            return np.where(Y_pred >= 0, 1, -1).flatten()
        else:
             return np.argmax(Y_pred, axis=0)
    
    def EQM(self):
        s = 0
        for k in range(self.N):
            x_k = self.X_train[:,k].reshape(self.p+1,1)
            self.forward(x_k)
            y = self.y[-1]
            d = self.D[:,k].reshape(self.m,1)
            e = d - y
            s += np.sum(e**2)
        return s/(2*self.N)
            
    def backward(self,e,x):
        for i in range(len(self.W)-1,-1,-1):
            if i == len(self.W)-1:
                yb = np.vstack((
                   -np.ones((1, self.y[i-1].shape[1])), self.y[i-1]
                ))
                self.delta[i] = self.g_d(self.u[i]) * e
                self.W[i] = self.W[i] + self.lr*(self.delta[i]@yb.T)
            elif i == 0:
                Wnb = self.W[i+1][:,1:]
                self.delta[i] = self.g_d(self.u[i]) * (Wnb.T@self.delta[i+1])
                self.W[i] = self.W[i] + self.lr*(self.delta[i]@x.T)                
            else:
                yb = np.vstack((
                   -np.ones((1, self.y[i-1].shape[1])), self.y[i-1]
                ))
                Wnb = self.W[i+1][:,1:]
                self.delta[i] = self.g_d(self.u[i]) * (Wnb.T@self.delta[i+1])
                self.W[i] = self.W[i] + self.lr*(self.delta[i]@yb.T)
                
    def fit(self):
        epoch = 0
        EQM = self.EQM()
        self.history.append(EQM) # Salva erro inicial
        # print(f'EQM: {EQM:.15f}, época: {epoch}')
        while epoch < self.max_epoch and EQM > self.tol:
            for k in range(self.N):
                x_k = self.X_train[:,k].reshape(self.p+1,1)
                self.forward(x_k)
                y = self.y[-1]
                d = self.D[:,k].reshape(self.m,1)
                e = d - y
                self.backward(e,x_k)
            EQM = self.EQM()
            self.history.append(EQM) # [ITEM 6] Salva erro da época
            epoch+=1

class RBF:
    def __init__(self, X_train, y_train, num_hidden_neurons=10, learning_rate=1e-2, max_epoch=500, tol=1e-5):
        self.X_train = X_train
        self.d = y_train
        self.p, self.N = X_train.shape
        self.k = num_hidden_neurons
        self.lr = learning_rate
        self.max_epoch = max_epoch
        self.tol = tol
        self.history = [] # [ITEM 6] Histórico

        idx = np.random.choice(self.N, self.k, replace=False)
        self.centers = self.X_train[:, idx]
        dists = np.linalg.norm(self.centers[:, np.newaxis, :] - self.centers[:, :, np.newaxis], axis=0)
        self.sigma = np.max(dists) / np.sqrt(2 * self.k)
        if self.sigma == 0: self.sigma = 1.0
        self.w = np.random.random_sample((self.k + 1, 1)) - 0.5

    def gaussian(self, x, c):
        dist = np.linalg.norm(x - c)
        return np.exp(- (dist ** 2) / (2 * self.sigma ** 2))

    def forward(self, X):
        N_samples = X.shape[1]
        H = np.zeros((self.k + 1, N_samples))
        H[0, :] = -1
        for j in range(self.k):
            center = self.centers[:, j].reshape(-1, 1)
            dists = np.linalg.norm(X - center, axis=0)
            H[j+1, :] = np.exp(- (dists ** 2) / (2 * self.sigma ** 2))
        return H

    def predict(self, X):
        H = self.forward(X)
        y_pred_linear = self.w.T @ H
        return np.where(y_pred_linear >= 0, 1, -1).flatten()

    def eqm(self, H):
        y_pred = (self.w.T @ H).flatten()
        errors = self.d - y_pred
        return np.mean(errors ** 2)

    def fit(self):
        H_train = self.forward(self.X_train)
        epochs = 0
        previous_eqm = float('inf')
        current_eqm = self.eqm(H_train)
        self.history.append(current_eqm) # Salva erro inicial

        while epochs < self.max_epoch and abs(previous_eqm - current_eqm) > self.tol:
            previous_eqm = current_eqm
            y_linear = self.w.T @ H_train
            errors = self.d.reshape(1, -1) - y_linear
            gradient = -(errors @ H_train.T).T / self.N 
            self.w = self.w - self.lr * gradient
            current_eqm = self.eqm(H_train)
            self.history.append(current_eqm) # [ITEM 6] Salva erro da época
            epochs += 1
        # print(f"Treino RBF finalizado em {epochs} épocas. EQM final: {current_eqm:.6f}")

class Perceptron:
    def __init__(self, X_train, y_train, learning_rate=1e-3, max_epoch=500, plot=True):
        self.p, self.N = X_train.shape
        self.X_train = np.vstack((-np.ones((1, self.N)), X_train))
        self.d = y_train
        self.lr = learning_rate
        self.max_epoch = max_epoch
        self.w = np.random.random_sample((self.p + 1, 1)) - .5
        self.plot = plot
        self.history = [] # [ITEM 6] Histórico de erros

    def activation_function(self, u):
        return 1 if u >= 0 else -1

    def predict(self, X_test):
        p_test, N_test = X_test.shape
        X_test_bias = np.vstack((-np.ones((1, N_test)), X_test))
        y_pred = np.zeros(N_test)
        for k in range(N_test):
            u_k = self.w.T @ X_test_bias[:, k].reshape(self.p + 1, 1)
            y_pred[k] = self.activation_function(u_k[0, 0])
        return y_pred

    def fit(self):
        epochs = 0
        error = True
        while error and epochs < self.max_epoch:
            error = False
            num_errors = 0 # Contador de erros na época
            for k in range(self.N):
                x_k = self.X_train[:, k].reshape(self.p + 1, 1)
                u_k = (self.w.T @ x_k)[0, 0]
                y_k = self.activation_function(u_k)
                d_k = self.d[k]
                e_k = d_k - y_k
                if e_k != 0:
                    error = True
                    num_errors += 1
                    self.w = self.w + self.lr * e_k * x_k
            self.history.append(num_errors) # [ITEM 6] Salva total de erros
            epochs += 1

class ADALINE:
    def __init__(self,X_train,y_train,learning_rate=1e-3,max_epoch=10000,tol=1e-5,plot=True):
        self.p, self.N = X_train.shape
        self.X_train = np.vstack((-np.ones((1,self.N)), X_train))
        self.tol = tol
        self.max_epoch = max_epoch
        self.d = y_train
        self.lr = learning_rate
        self.w = np.random.random_sample((self.p+1,1))-.5
        self.plot = plot
        self.history = [] # [ITEM 6] Histórico
        
    def eqm(self):
        s = 0
        for k in range(self.N):
            x_k = self.X_train[:,k].reshape(self.p+1,1)
            u_k = (self.w.T@x_k)[0,0]
            d_k = self.d[k]
            s += (d_k - u_k)**2
        return s/(2*self.N)
    
    def fit(self):
        epochs = 0
        EQM1 = self.eqm()
        EQM2 = 1
        self.history.append(EQM1) # Salva erro inicial
        while epochs < self.max_epoch and abs(EQM1 - EQM2) > self.tol:
            EQM1 = self.eqm()
            for k in range(self.N):
                x_k = self.X_train[:, k].reshape(self.p + 1, 1)
                u_k = (self.w.T @ x_k)[0, 0]
                d_k = self.d[k]
                e_k = d_k - u_k
                self.w = self.w + self.lr * e_k * x_k
            EQM2 = self.eqm()
            self.history.append(EQM2) # [ITEM 6] Salva erro da época
            epochs += 1

# --- FUNÇÕES AUXILIARES DE MÉTRICAS ---
def calcular_matriz_confusao(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == -1) & (y_pred == -1))
    FP = np.sum((y_true == -1) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == -1))
    return TP, TN, FP, FN

def calcular_metricas(y_true, y_pred):
    TP, TN, FP, FN = calcular_matriz_confusao(y_true, y_pred)
    total = TP + TN + FP + FN
    acuracia = (TP + TN) / total if total > 0 else 0
    sensibilidade = TP / (TP + FN) if (TP + FN) > 0 else 0
    especificidade = TN / (TN + FP) if (TN + FP) > 0 else 0
    precisao = TP / (TP + FP) if (TP + FP) > 0 else 0
    f1_score = 2 * (precisao * sensibilidade) / (precisao + sensibilidade) if (precisao + sensibilidade) > 0 else 0
    return acuracia, sensibilidade, especificidade, precisao, f1_score