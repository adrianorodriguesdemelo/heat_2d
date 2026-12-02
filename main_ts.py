# Variáveis do modelo numériro que podem ser modificadas pelo usuário:
#       nx, ny, nt, lx, ly, tf, tol, it_m, 
# Variáveis do modelo físico que podem ser modificadas pelo usuário:
#       ho, cp, k0, k1, T1, qs, ql, qn, T0, To

# Bibliotecas
import functions_ts
import math
import numpy as np
import copy as copy
import matplotlib.pyplot as plt

# Parâmetros do modelo numérico
nx = 33         # PAR: Número de pontos na direção x
ny = 33         # PAR: Número de pontos na direção y
nt = 20         # Número de pontos na direção t
lx = 1.0        # Comprimento do retângulo (domínio)
ly = 1.0        # Altura do retângulo (domínio)
tf = 2        # Tempo (final) da simulação
dx = lx/(nx-1)      # Tamanho do incremento na direção x
dy = ly/(ny-1)      # Tamanho do incremento na direção y
dt = tf/(nt-1)  # Tamanho do incremento na direção t
tol = 10**(-7)  # Tolerância ao erro
it_m = 100      # Número máximo de iterações

# Parametros do Modelo Físico: Condutiviade térmica - K(T) = k0*exp(k1*(T-T1))
# rho = 1.0
# cp = 3.0
# k0 = 0.5
# k1 = 0.01
# T1 = 100.0
# qs = 0.0
# ql = 10.0
# qn = 10.0
rho = 1.0
cp = 1.0
k0 = 1.0
k1 = -1.0
T1 = 0.0
qs = 0.0
ql = 0.0
qn = 0.0
# Condições iniciais, condições de contorno, termo fonte e fonte de calor
# T0 = 20.0
# To = 100.0
# Condições iniciais, condições de contorno, termo fonte e fonte de calor
T0 = 0.5
To = 0.5

prob = 0    # Se 1, prob padrão. Se 0, problema fabricado

# Coeficientes do sistema algébrico
dxm1 = 1.0/dx
dym1 = 1.0/dy
dxm2 = dxm1*dxm1
dym2 = dym1*dym1
a0 = rho*cp/dt
a2 = k0*dxm2/k1
a3 = k0*dym2/k1
a1 = 2.0*(a2+a3)

# Condições iniciais, condições de contorno, termo fonte e fonte de calor
Te = To*np.ones((ny,1))
T = T0*np.ones((ny,nx))
Ta = np.zeros((ny,nx))
F = np.zeros((ny,nx))
Q = np.zeros((ny,nx))

# Estimativa inicial
T_n = T.copy()
T_n[:,0] = Te[:,0]
# Tensor de soluções
T_g = np.zeros((ny,nx,nt))
T_g[:,:,0] = T.copy()
x = np.linspace(0,lx,nx)
y = np.linspace(0,ly,ny)

# Varredura temporal
for k in range(1,nt):
    Q = functions_ts.calcula_Q(prob,Q,k*dt,x,y,nx,ny)
    F = a0*T + Q # Fonte fixa
    T_n = functions_ts.solver(T_n,F,T1,nx,ny,a0,a1,a2,a3,k1,qs,qn,ql,dym1,dxm1,tol,it_m)
    T = T_n.copy()
    T_g[:,:,k] = T

Ta = functions_ts.solucao(Ta,x,y,nx,ny,tf)
print(T)
print(np.max(abs(T-Ta)))

# Saída Gráfica
fig, ax = plt.subplots()
extent = np.min(x), np.max(x), np.min(y), np.max(y)
cax = ax.imshow(T_g[:,:,nt-1], origin='lower', extent=extent,cmap='coolwarm') # 'magma', 'coolwarm' ou 'viridis' são ótimas opções
# 3. Adicione uma barra lateral para indicar a escala de valores
fig.colorbar(cax)

plt.title("Mapa de Calor")
plt.show()
