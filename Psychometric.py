import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pytictoc import TicToc
import math
from os import path
from matplotlib.backends.backend_pdf import PdfPages
import warnings
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.set_printoptions(legacy='1.25')

def sigmoid(x, L ,x0, k, b):
    y = L / (1 + np.exp(-k*(x-x0))) + b
    return (y)
    
    
C_st=[0.0,0.05,0.075,0.10,0.125,0.15,0.175,0.20,0.225,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,1.0]

St_sf=[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.926,0.864,0.765,0.506,0.333,0.148,0.0,0.0,0.0,0.0,0.0]
Tr_sf=[0.0,0.0,0.148,0.44,0.555,0.765,0.889,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]

St_s=[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.914,0.842,0.725,0.609,0.425,0.333,0.145,0.074,0.0,0.0,0.0,0.0]
Tr_s=[0.0,0.0,0.185,0.518,0.691,0.790,0.925,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]


p0 = [max(St_sf), np.median(C_st),1,min(St_sf)]
p_ssf, pcov = curve_fit(sigmoid, C_st, St_sf,p0, method='dogbox')

p0 = [max(St_s), np.median(C_st),1,min(St_s)]
p_ss, pcov = curve_fit(sigmoid, C_st, St_s,p0, method='dogbox')

p0 = [max(Tr_sf), np.median(C_st),1,min(Tr_sf)]
p_tsf, pcov = curve_fit(sigmoid, C_st, Tr_sf,p0, method='lm')

p0 = [max(Tr_s), np.median(C_st),1,min(Tr_s)]
p_ts, pcov = curve_fit(sigmoid, C_st, Tr_s,p0, method='lm')

Sf=np.zeros(len(C_st))
S=np.zeros(len(C_st))
Ts=np.zeros(len(C_st))
T=np.zeros(len(C_st))
for i in range(len(C_st)):
  Sf[i]=p_ssf[0] / (1 + np.exp(-p_ssf[2]*(C_st[i]-p_ssf[1]))) + p_ssf[3]
  S[i]=p_ss[0] / (1 + np.exp(-p_ss[2]*(C_st[i]-p_ss[1]))) + p_ss[3]
  
  Ts[i]=p_tsf[0] / (1 + np.exp(-p_tsf[2]*(C_st[i]-p_tsf[1]))) + p_tsf[3]
  T[i]=p_ts[0] / (1 + np.exp(-p_ts[2]*(C_st[i]-p_ts[1]))) + p_ts[3]

fig1, ax1 = plt.subplots()

ax1.plot(C_st,Sf,color='tab:gray',label='Encoding with synaptic plasticity')
ax1.plot(C_st,S,color='tab:red',label='Encoding with static synapses')
ax1.plot(C_st,Ts,color='tab:blue',label='Transport with synaptic plasticity')
ax1.plot(C_st,T,color='tab:brown',label='Transport with static synapses')
ax1.plot([0,1],[0.85,0.85],'k',linestyle='dashed')
ax1.scatter(C_st,St_sf,c ='tab:gray')
ax1.scatter(C_st,St_s,c ='tab:red')
ax1.scatter(C_st,Tr_sf,c ='tab:blue')
ax1.scatter(C_st,Tr_s,c ='tab:brown')
ax1.set_xlabel('coupling strength')
ax1.set_ylabel('probability')

fig2, ax2 = plt.subplots()

ax2.plot(C_st,S,'tab:red',label='Encoding')
ax2.plot(C_st,T,'tab:brown',label='Transport')
ax2.plot([0,1],[0.85,0.85],'k',linestyle='dashed')
ax2.scatter(C_st,St_s,c ='tab:red')
ax2.scatter(C_st,Tr_s,c ='tab:brown')
ax2.set_xlabel('coupling strength')
ax2.set_ylabel('probability')

ax1.legend(loc='best')
ax2.legend(loc='best')

fig1.set_size_inches(16,8)
fig2.set_size_inches(16,8)


plt.show()
