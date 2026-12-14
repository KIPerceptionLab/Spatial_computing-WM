import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import sys
from pytictoc import TicToc
import math
import scipy.io
#import pickle
from os import path
from matplotlib.backends.backend_pdf import PdfPages
import os
import cv2
from PIL import Image
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.set_printoptions(legacy='1.25')

outpath_fig2 =os.getcwd()   
           

def create_dark_sparse_colors(n,tol):
    if n==1:
       clr=[[0,0,1]]
       
    elif n==2:
       clr=[[0,0,1],[0,1,0]] 
       
    elif n==3:
       clr=[[1,0,0],[0,1,0],[0,0,1]]   
       
    else:   
       clr=[]
    
       num=len(clr)
    
       temp=[(1,1,1)]
    
       while num<n:
          
         m=len(temp)
      
         mx=7500
         mn=10000
      
         r = np.random.randint(0,mx)/mn
         g = np.random.randint(0,mx)/mn
         b = np.random.randint(0,mx)/mn
      
         flag=0
      
         for j in range(m):
           test=((temp[j][0]-r)**2)+((temp[j][1]-g)**2)+((temp[j][2]-b)**2)
           test=math.sqrt(test)
        
           if test<tol:
              flag=1
           
         if flag==0: 
            temp.append((r, g, b))    
            clr.append([r, g, b])
      
         num=len(clr)
               
         
    return clr
            
            
def close(func, *args):
    def newfunc(x, t):
        return func(x, t, *args)
    return newfunc
    
       
    
    
Par={
     'tau_e':0.0576,#0.0288,# time scale parameter for Excitatory population E
     'tau_a':0.00192,#0.00096,# time scale parameter for AMPA population
     'tau_I':0.0048,#0.0024,# time scale parameter for Inhibitory population I
     
     'tau_n':0.00192,#0.00096,# time scale parameter for noise equations
     'tau_r':0.004,#0.002,# time scale parameter for firing rate equations
     'tau_f':2.500,#1.500,# time scale parameter for synaptic fecilitation
     'tau_d':0.500,#0.003,# time scale parameter for synaptic fecilitation
     
     'gamma_e':1.3375,#2.675,# Gamma parameter for Excitatory population E
     'gamma_a':8.5,#17.0,# Gamma parameter for AMPA population
     'gamma_I':2.08125,#4.1625,# Gamma parameter for Inhibitory population I
     
     'gamma_r':1.0,
     'U_sf':0.3,#0.2,
     'sy_fac':3.0,#2.85,#3.0,
     
     'g_I':4,
     'c_1':615,
     'c_0':177,
     'r_0':5.5,
    
     'a':150.0,#175.0,##(175.0 -- for full oscilation and 150.0 -- for stable focus)
     'b':54,
     'd':0.275,#0.25,#0.308,     
     'b_a':0.40,    
            
        
     'J_s':1.75,
     'J_c':0.0107,
     'J_ei':-0.36,
     'J_ii':-0.12,
     'J_ie':1.5,
     
     'J_Aa':0.475,
     'J_Ab':0.325,
     'J_AI':1.0,
     
     'J_0':0.2112,     
     'J_I':0.2005,
     
     'sc_fac':0.15,#0.4,
     
     'Iback_e':0.325,
     'Iback_i':0.425,
     
     'In_reset1':0.0,
     'In_reset2':24.0,#20.0,#27.0,
     
     'In_reset3':0.0,
     'In_reset4':30.0,#30.0,#27.0,#24.0
     
     'st_im1':5.0,#4.0,
     'st_im2':6.0,#6.0,
     
     'st_il1':0.00001,
     'st_il2':0.00002,
     
     'frq':20*math.pi,#40*math.pi,
     
          
     't1st':1.0,
     't1ed':4.0,
     't1id':6.0,
     't2st':10.0,
     't2ed':13.0,
     't2id':15.0,
     
     'tied':25.0,
     'tied2':35.0,
     
     'delay1':1.45,#1.7,#1.6,#1.7,
     'delay2':0.95,#1.1,#1.3,#1.2,
     'sig_delay':0.5,#0.10,#0.1,
     'alw':0.25,
     
     'trst':0.6,#0.9,
     'tred':0.2,#0.4,
          
     'tzstq1':9.6,
     'tzedq1':14.0,
     'tzstq2':21.0,
     'tzedq2':27.0,
     'tzstcq':21.0,
     'tzedcq':48.0,
     
     'tsy1':50.0,
     'tsy2':85.0,
     
     'vel':2.6667,
     'tix':2.00,
     'tix_rs':0.1,
     'tix_rs2':0.4,#0.6,
     'wm_dif':10.0,
     'In_dif':0.1,
     'tol':0.05,
     'tolz':0.9,
     'tolz2':0.75,
               
     'st_e':1.0,
     'st_a':1.0,
     'st_i':1.0,
     
     'G':2.0,#8.0,#16.0,
     'dcst':1.0,
          
     'Ts':45.0,
     'num':45001,
     
     
     'st_l1':0.50,#0.60,
     'st_h1':1.25,#4.80,#0.90,
     'st_2':0.05,
     'st_r':0.048,#0.05
     
     'yfr':45.0,
     'yfr2':60.0,
     'yfr3':30.0,
     
    }


def rungekutta4_reset(func, y0, t,  args=()):
    tix=Par['tix']
    tix_rs=Par['tix_rs']
    tol=Par['tol']
    
    global t_inst
    global t_rst
    
    ## ................................................RK4 Solver............................................................................................................
    dim=len(y0)
    n = len(t)
    y = np.zeros((n, len(y0)))
    y[0] = y0
    for i in range(n - 1):
        
        h = t[i+1] - t[i]
        k1 = func(y[i], t[i], *args)
        k2 = func(y[i] + k1 * ((h/2.)*np.ones(len(y0))), t[i] + h / 2., *args)
        k3 = func(y[i] + k2 * ((h/2.)*np.ones(len(y0))), t[i] + h / 2., *args)
        k4 = func(y[i] + k3 * (h*np.ones(len(y0))), t[i] + h, *args)
        y[i+1] = y[i] + ((h/6.)*np.ones(len(y0))) * (k1 + 2*(np.ones(len(y0)))*k2 + 2*(np.ones(len(y0)))*k3 + k4)
        
    ## ................................................RK4 Solver ends here....................................................................................................
      
        ##.............................................For integrating the decision variables .................................................................................
        #
        
        K=func(y[i], t[i], *args)
        if K[dim-2]==0:
           y[i+1,dim-2]=0
                
        if y[i,dim-1]==0 and y[i+1,dim-2]>0:
           y[i+1,dim-1]=0
           
           
        if y[i+1,dim-1]>=tix_rs:
           y[i+1,dim-1]=0
                      
           t_rst.append(t[i])
           #print(['t_rst',t[i],t_rst])
           
           
        if y[i+1,dim-2]>0:
           y[i+1,dim-3]=0
           y[i+1,dim-4]=0
           
        if y[i,dim-3]==0 and y[i+1,dim-4]>tix-tol:
           y[i+1,dim-3]=0   
                
        
        if y[i+1,dim-3]>=tix:
           y[i+1,dim-3]=0
                      
           t_inst.append(t[i])
           #print(['t_inst',t[i],t_inst])
                       
        ##.......................................................................................................................................................................   
        
              
              
    return y
        



def Input_stimulus(t,n_inp,ns,n):  
    
    m=int(math.sqrt(n))
    
    t1st=Par['t1st']
    t1ed=Par['t1ed']
    t2st=Par['t2st']
    t2ed=Par['t2ed']
            
    Tst=[t1st,t2st]
    Ted=[t1ed,t2ed]
    
    idx=np.zeros(n_inp)
    
    for i in range(n_inp):
      idx[i]=(t>Tst[i] and t<Ted[i])
         
               
    Idx=max(idx)  
       
        
    
    kix2=(t>=t2st)
                  
    if kix2==0:  
       k=0 
    elif kix2==1:
       k=1
    
    
    st_1=Par['st_l1']
    st_h=Par['st_h1']
    st_2=Par['st_2']
    st_r=Par['st_r']
    
    sig_1=st_1/25
    sig_h=st_h/25
    sig_2=st_2/25
    
    sig_r=st_r/25
    #sig_r=0
    
        
    #indx=1
    indx=ns+1

    In=np.zeros((ns,n))
    
    for i in range(n):
      ij=i%m 
      ii=int((i-ij)/m)
            
      for j in range(ns):
        if j==k:
           if k==indx:
              #In[j,i]= st_h
              In[j,i]= st_h+sig_h*np.random.randn()
           else:
              #In[j,i]= st_1
              In[j,i]= st_1+sig_1*np.random.randn()          
        else:   
           #In[j,i]= st_2
           In[j,i]= st_2+sig_2*np.random.randn()
             
        In[j,i]=In[j,i]*Idx  
      
           
    return In      


def Inhivitory_pattern2(t,T_inst,T_rst,n):
    m=int(math.sqrt(n))
    st_im1=Par['st_im1']
    st_im2=Par['st_im2']
    st_il1=Par['st_il1']
    st_il2=Par['st_il2']
    
    temp_din=st_il1
    temp_in=st_im1
    
    In_h=np.ones(n)*temp_din
    
    for i in range(m):
      In_h[m*i+m-i-1]=temp_in
      
    return In_h  
    
    


def Inhivition_reset(t,T_rst,In,Rd):
    m=int(math.sqrt(n))
    mk=int(m/3)
    
    In_reset1 = Par['In_reset1']
    In_reset2 = Par['In_reset2']
    In_reset3 = Par['In_reset3']
    In_reset4 = Par['In_reset4']
    frq = Par['frq']
    
    
    In_dif=Par['In_dif']
    tix_rs2=Par['tix_rs2']
    tied=Par['tied']
    tied2=Par['tied2']
    tolz=Par['tolz']
    tolz2=Par['tolz2']
    delay1=Par['delay1']
    delay2=Par['delay2']
    
    trst=Par['trst']
    tred=Par['tred']
    
    Iback_e = Par['Iback_e']
    st_r=Par['st_r']
    #sig_r=st_r/25
    sig_r=0
    
    n_rst=len(T_rst)        
    
    Im_reset=np.zeros(n)
    Ib=np.zeros(n)
    for i in range(n):
      ij=i%m
      ii=int((i-ij)/m)
             
      if t<tied:
         kiy=0
                  
         if n_rst>0:
            t_rst=max(T_rst)
         else:   
            t_rst=-1   
            
         In_reset=In_reset4 
         
         if ii+ij>m-1:
            i_sum=sum(In[:,i])
            if i_sum>=In_dif and t<t_rst+tix_rs2:
               Idxy=1         
            else:
               Idxy=0
         else:
            Idxy=0      
 
      else: 
         Idxy=1  
         In_reset=In_reset2
         
         if ii+ij>m-1: 
            d1=delay1
            d2=delay2            
         elif ii+ij<m-1:
            d1=delay2
            d2=delay1
            
         
         #####################################################################
         if t<tied2:
            if t<tied+Rd[i]:
               t_rst=-1
            else:   
               t_temp=t-(tied+Rd[i])
               iy=int(t_temp/d1)
               t_rst=tied+iy*d1+Rd[i]
         else:
            t_temp1=tied2-(tied+Rd[i])
            iy1=int(t_temp1/d1)
            t_pv=t_rst=tied+iy1*d1+Rd[i]
            t_temp=t-t_pv
            iy=int(t_temp/d2)
            t_rst=t_pv+iy*d2 
         ##########################################################################   
         
         
         kiy=(t>=t_rst+trst and t<=t_rst+trst+tred)
         
         
      if t<t_rst+tix_rs2/2:
         In_r=In_reset3+(math.exp(t-t_rst)-1)*(In_reset-In_reset3)/(math.exp(tix_rs2/2)-1)
         temp=((In_reset3+In_r)/2)+((In_r-In_reset3)/2)*math.sin(frq*(t-t_rst))
      elif t>=t_rst+tix_rs2/2 and t<t_rst+tix_rs2:
         In_r=In_reset+(math.exp(t-t_rst-tix_rs2/2)-1)*(In_reset3-In_reset)/(math.exp(tix_rs2/2)-1) 
         temp=((In_reset3+In_r)/2)+((In_r-In_reset3)/2)*math.sin(frq*(t-t_rst))
      else:   
         temp=0
      
            
      Im_reset[i]= temp*Idxy
      
      if kiy==1:
         Ib[i]=Iback_e+st_r+sig_r
      else:   
         Ib[i]=Iback_e
    
    return [Im_reset,Ib]
   
       
  
def model_SWM_net(z,t,dt,FLN,ns,n_inp,Rd):

    ns=ns[0]
    n_inp=n_inp[0]
    
    dim=5*ns+2
    no=np.shape(FLN)
    n=no[1]
    m=int(math.sqrt(n))
    mk=int(m/3)
    
    
    tau_e = Par['tau_e']
    tau_a = Par['tau_a']
    tau_I = Par['tau_I']
        
    tau_n = Par['tau_n']
    tau_r = Par['tau_r']
    tau_f = Par['tau_f']
    tau_d = Par['tau_d']
    
    gamma_e = Par['gamma_e']
    gamma_a = Par['gamma_a']
    gamma_I = Par['gamma_I']
    
    gamma_r = Par['gamma_r']
    U_sf=Par['U_sf']
    
    g_I = Par['g_I']
    c_1 = Par['c_1']
    c_0 = Par['c_0']
    r_0 = Par['r_0']
    
    a = Par['a']
    b = Par['b']
    d = Par['d']
    b_a=Par['b_a']
    
    J_c = Par['J_c']/(ns-1)
    
    J_0 = Par['J_0']
    J_I = Par['J_I']
    
    J_s = Par['J_s'] 
    J_ei = Par['J_ei']
    J_ii = Par['J_ii']
    J_ie = Par['J_ie']
    
    J_Aa = Par['J_Aa']
    
    J_Ab = Par['J_Ab']/(ns-1)
       
    J_AI = Par['J_AI']
    
        
    Iback_e = Par['Iback_e']
    Iback_i = Par['Iback_i']
    
        
    sc_fac=Par['sc_fac']
        
    st_e = Par['st_e']
    st_a = Par['st_a']
    st_i = Par['st_i']   
    
    wm_dif=Par['wm_dif']
    In_dif=Par['In_dif']
    
    #sy_fac=1/U_sf
    sy_fac=Par['sy_fac']
    
    tied=Par['tied']
    
        
    global t_inst
    global t_rst
    
    dz=np.zeros(dim*n+4)
           
    In=Input_stimulus(t,n_inp,ns,n)
    
    dif=0 
    dif2=0
    
    for i in range(n):
      ij=i%m 
      ii=int((i-ij)/m)
           
       
      if ii+ij<m-1:
         for j in range(ns):
           dif= dif+In[j,i]           
           for k in range(ns):
             dif2= dif2+abs(z[dim*i+2*ns+1+j]-z[dim*i+2*ns+1+k])
    dif=dif/(m/2)
    dif2=dif2/(m*(ns-1)/2)
    
    if dif<In_dif:
       dy=0
    else:
       dy=1 
       
    if dif2<wm_dif:
       dx=0
    else:
       dx=1    
               
    dz[dim*n+3]=dy
    dz[dim*n+2]=dy  
                           
    dz[dim*n]=dx
    dz[dim*n+1]=dx    
    
        
    input_net=np.zeros((ns+1,n))
    AplusB=np.zeros(n)
    for j in range(ns):
      input_net[j,:]=(np.matmul(FLN,z[j:dim*n:dim])) 
    
      AplusB=AplusB+z[j:dim*n:dim]
    
    FLNn=FLN
    input_net[ns,:]=(np.matmul(FLNn,AplusB))
    
    ###################################################################################################################
    if t>=tied:
       input_net=np.zeros((ns+1,n))
    ###################################################################################################################   
                   
    input_ee=np.zeros(ns)
    phi_e=np.zeros(ns)
    
    dns=ns+1
    noise=np.random.normal(0,1,n*(ns+1)+ns)
    
    
    Im_i=Inhivitory_pattern2(t,t_inst,t_rst,n) 
    [In_reset,Ib]=Inhivition_reset(t,t_rst,In,Rd)    
    
         
    for i in range(n):
    
       
      sI    = z[dim*i+2*ns]
      rI    = z[dim*i+3*ns+1]
      
      loc_cup=J_c*np.ones((ns,ns))
      loc_cupa=J_Ab*np.ones((ns,ns))
            
      se=np.zeros(ns)
      sea=np.zeros(ns)
      re=np.zeros(ns)
      u=np.zeros(ns)
      ux=np.zeros(ns)
      Ie=np.zeros(ns)
      
      for j in range(ns):
               
        se[j]    = z[dim*i+j]
        sea[j]    = z[dim*i+ns+j]
        re[j]    = z[dim*i+2*ns+1+j] 
        u[j] = z[dim*i+3*ns+2+j] 
        ux[j] = z[dim*i+4*ns+2+j] 
        
        Ie[j] = In[j,i]
        
        loc_cup[j,j]=sy_fac*u[j]*ux[j]*J_s
        loc_cupa[j,j]=sy_fac*u[j]*ux[j]*J_Aa
        
            
      input_e = np.matmul(loc_cup,se)+np.matmul(loc_cupa,sea)  
        
      I_i = Im_i[i]+ In_reset[i]
      input_I = J_ie*sum(se)+J_AI*sum(sea)+J_ii*sI+Iback_i+input_net[ns,i]+I_i     
      
      
      for j in range(ns):
              
        input_ee[j]=input_e[j]+J_ei*sI+Ib[i]+input_net[j,i]+Ie[j]    
        
        phi_e[j] = a*(input_ee[j]-b_a)/(1-np.exp(-d*a*(input_ee[j]-b_a)))   
        
        dz[dim*i+j] = (-(se[j]/tau_e)+(1-se[j])*(gamma_e/sc_fac)*re[j])+st_e*math.sqrt(dt)*noise[dns*i+j]
        dz[dim*i+ns+j] = (-(sea[j]/tau_a)+(gamma_a/sc_fac)*re[j])+st_a*math.sqrt(dt)*noise[dns*i+ns+j]
        dz[dim*i+2*ns+1+j] = ((sc_fac*phi_e[j]-re[j])/tau_r)*gamma_r
        dz[dim*i+3*ns+2+j] = ((U_sf-u[j])/tau_f)+U_sf*(1-u[j])*re[j]
        dz[dim*i+4*ns+2+j] = ((1-ux[j])/tau_d)-u[j]*ux[j]*re[j]
        
               
      g1=int(input_I>=(c_0-r_0*g_I)/c_1)
      phi_I = g1*(((c_1*input_I-c_0)/g_I)+r_0)
      
      dz[dim*i+2*ns] = (-(sI/tau_I)+(gamma_I/sc_fac)*rI)+st_i*math.sqrt(dt)*noise[dns*i+2*ns]
      dz[dim*i+3*ns+1] = ((sc_fac*phi_I-rI)/tau_r)*gamma_r
     
    
    return dz 



    
## ...................................
t_in = TicToc() #create instance of class

t_in.tic() #Start timer


##..Defining dimenson of the problem ........................................................

ns=4
#ns=5

dim=5*ns+2


m=9
mk=int(m/3)
n=m*m

##.................................................................................................

G_cup=Par['G']
G=G_cup/n
dcst=Par['dcst']


##.................................................................................................
#n_inp=4 
n_inp=2 

st_s=0.1
st_a=0.1
st_r=0.01
st_u=0.2
st_x=1.0

st_1=Par['st_l1']
st_h=Par['st_h1']
st_2=Par['st_2']

#sig_1=st_1/10
#sig_h=st_h/10
#sig_2=st_2/10

sig_1=st_1/25
sig_h=st_h/25
sig_2=st_2/25


stm=round(st_2/st_1,3)
stm2=round(st_2/st_h,3)

#indx=1
indx=n_inp+1


##.................................................................................................  
GLN=np.zeros((n,n))
dst=np.zeros((n,n))

z1=np.zeros(dim*n+4)
##.................................................................................................

seed=np.random.random(n)

seed_test=0.0001
seed_test2=0.55

for i in range(n):
  z1[dim*i]=st_s*np.random.random()
  z1[dim*i+ns+1]=st_a*np.random.random()
  z1[dim*i+2*ns+1]=st_r*np.random.random()
  z1[dim*i+3*ns+2]=st_u*np.random.random()
  z1[dim*i+4*ns+2]=st_x*np.random.random()
  
  z1[dim*i+2*ns]=z1[dim*i]
  z1[dim*i+3*ns+1]=z1[dim*i+2*ns+1]
  
  ij=i%m
  ii=int((i-ij)/m)  
       
  for j in range(i+1,n):
    
    
    jj=j%m
    ji=int((j-jj)/m)
    
    dst[i,j]=math.sqrt(((ii-ji)**2)+((ij-jj)**2))    
    dst[j,i]=dst[i,j]
    
    GLN[i,j]=G*(dcst/math.pow(dst[i,j],2))  
    
    GLN[j,i]=GLN[i,j]   
    
  
  for j in range(ns-1):
    z1[dim*i+j+1]=z1[dim*i]
    z1[dim*i+ns+j+1]=z1[dim*i+ns+1]
    z1[dim*i+2*ns+j+2]=z1[dim*i+2*ns+1]
    z1[dim*i+3*ns+j+3]=z1[dim*i+3*ns+2]
    z1[dim*i+4*ns+j+3]=z1[dim*i+4*ns+2]

z1[dim*n]=0
z1[dim*n+1]=0
z1[dim*n+2]=0
z1[dim*n+3]=0 

Q=[np.array(G)]
FLN=[np.array(GLN)]
Ns=[ns]
N_inp=[n_inp]
Np=Par['Ts']
nn1=Par['num']
n0=0

t = np.linspace(0,Np,nn1)

dt=Np/(nn1-1)

DT=[dt]

t1st=Par['t1st']
t1ed=Par['t1ed']
t1id=Par['t1id']
t2st=Par['t2st']
t2ed=Par['t2ed']
t2id=Par['t2id']
tied=Par['tied']
tied2=Par['tied2']

tix_rs = Par['tix_rs']
tix_rs2 = Par['tix_rs2']

##.........................................................................
tol=(3/ns)*0.75
#csa=1
csa=1.2

#clr=create_dark_sparse_colors(ns,tol)
if ns<=4:
   clr=[]
   clr.append([0, 1/(csa), 1/(csa)])
   clr.append([1/(csa), 0, 1/(csa)])
   clr.append([1/(csa), 1/(csa), 0])
   clr.append([1/(csa+1), 0, 1/(csa+1)])
else:
   clr=create_dark_sparse_colors(ns,tol)

#print('plots start')

Tem=np.zeros((m,m,nn1-n0,ns))

###############################################################
n_try=302
###############################################################
#inum=51

#inum=101
inum=11

X=np.zeros((nn1,ns+1))
Y=np.zeros((nn1,ns+1))

delay1=Par['delay1']
delay2=Par['delay2']
tix_rs=Par['tix_rs']
alw=Par['alw']
sig_delay=max(delay1,delay2)+alw

#sig_delay=Par['sig_delay']

for ii in range(inum):
  global t_inst
  global t_rst
  t_rst=[]
  t_inst=[]

  rd=np.random.rand(n)*sig_delay
  Rd=[rd]

  x=rungekutta4_reset(close(model_SWM_net,*DT,*FLN,Ns,N_inp,*Rd), z1, t)
  
  for i in range (n):
    jk=i%m
    ik=int((i-jk)/m)
    for j in range(ns):
      X[:,j]=X[:,j]+x[:,dim*i+2*ns+1+j]/(n*inum)
      Tem[ik,jk,:,j]=Tem[ik,jk,:,j]+x[:,dim*i+2*ns+1+j]/inum
      if ii==inum-1:
         Y[:,j]=Y[:,j]+x[:,dim*i+2*ns+1+j]/n
    X[:,ns]=X[:,ns]+x[:,dim*i+3*ns+1]/(n*inum)
    if ii==inum-1:
       Y[:,ns]=Y[:,ns]+x[:,dim*i+3*ns+1]/n
  print(ii)  
#print('simulation completed')
##.........................................................................

tt=t[n0:nn1]

nk=int(m-2*mk)

fig1, ax1 = plt.subplots(m, m)
fig3, ax3 = plt.subplots(2,1)

tst=t1st
ted=t1ed

tied=Par['tied']
tzstq1=Par['tzstq1']
tzedq1=Par['tzedq1']
tzstq2=Par['tzstq2']
tzedq2=Par['tzedq2']
tzstcq=Par['tzstcq']
tzedcq=Par['tzedcq']
t_stz=int(tzstq1/dt)
t_edz=int(tzedq1/dt)

idx00=int(tied*(nn1-1)/Np)
idx11=nn1-1


temp=np.zeros((n,2*ns))
y=np.zeros((ns+1,nn1-n0))
z=np.zeros((ns+1,nn1-n0))

Emn=np.zeros(n)
Emx=np.zeros(n)


#print('plots start')


for i in range (n):
  jk=i%m
  ik=int((i-jk)/m)
    
  
  for j in range(ns):
    y[j,:]=x[n0:nn1,dim*i+2*ns+1+j]
    z[j,:]=Tem[ik,jk,:,j]
    
    temp[:,2*j]=np.amin(y[j,:],axis=0)
    temp[:,2*j+1]=np.amax(y[j,:],axis=0)
     
  y[ns,:]=x[n0:nn1,dim*i+3*ns+1]
  
   
     
  emn=np.amin(temp,axis=1)
  emx=np.amax(temp,axis=1)  
  Emn[i]=min(emn)
  Emx[i]=max(emx)
  
  
  if m>1:
     for j in range(ns):        
       if i==0:
          text='pop'+str(j+1)
     
          ax1[ik,jk].plot(tt,y[j,:],linestyle='-',color=clr[j],label=text)
          ax3[0].plot(tt,y[j,:],linestyle='-',color=clr[j],label=text)
          
          
          
       else:
          ax1[ik,jk].plot(tt,y[j,:],linestyle='-',color=clr[j])
          
       if i==n-1:
          ax3[1].plot(tt,y[j,:],linestyle='-',color=clr[j])
          
 
     
  else:
     for j in range(ns): 
       if i==0:
          text='pop'+str(j+1)
      
          ax1.plot(tt,y[j,:],linestyle='-',color=clr[j],label=text)
          
       else:
          ax1[ik,jk].plot(tt,y[j,:],linestyle='-',color=clr[j])
          
Ex=max(Emx)
En=min(Emn)
  
ws=3500
Xm=np.zeros((nn1-ws+1,ns+1))
tm=np.zeros(nn1-ws+1)
i=0
while i < nn1 - ws + 1:
   temp=tt[i : i+ws]
   tm[i]=sum(temp)/ws
   for j in range(ns+1):
     temp2 = X[i : i+ws,j]
     Xm[i,j] = sum(temp2)/ws
   i=i+1

figm,axm = plt.subplots()
mxx=np.zeros(ns)
mnx=np.zeros(ns)
for j in range(ns):
  text='pop'+str(j+1)      
  axm.plot(tm,Xm[:,j],linestyle='-',color=clr[j],label=text)
  mxx[j]=max(Xm[:,j])
  mnx[j]=min(Xm[:,j])
Mx=max(mxx)
Mn=min(mnx)

t1=tied
t2=tied2
axm.plot([t1,t1],[Mn,Mx],'r--') 
axm.plot([t2,t2],[Mn,Mx],'r--') 

lines_labels = [axm.get_legend_handles_labels() for axm in figm.axes]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
figm.legend(lines, labels,loc='upper center',ncol=ns)



for i in range (n):
  jk=i%m
  ik=int((i-jk)/m)              
     
     
  if jk>0:
     ax1[ik,jk].yaxis.set_major_locator(plt.NullLocator())
        
  else:   
     ax1[ik,jk].tick_params(axis='y', labelsize=4)
        
       
  if ik<m-1:
     ax1[ik,jk].xaxis.set_major_formatter(plt.NullFormatter())
        
  else: 
     ax1[ik,jk].tick_params(axis='x', labelsize=4)
        
 
lines_labels = [ax1.get_legend_handles_labels() for ax1 in fig1.axes]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
fig1.legend(lines, labels,loc='upper center',ncol=ns)


axm.set_xlim([tied-1,max(tm)])
idx1=int((nn1-ws+1)*tied/(Np-ws/2))+1
idx2=int(nn1-ws+1)
mnmz=min(np.min(Xm[idx1:idx2,0:ns],axis=1))
mxmz=max(np.max(Xm[idx1:idx2,0:ns],axis=1))+0.4
axm.set_ylim([mnmz,mxmz])

tol01=0.01
tdx=1

tied=Par['tied']
tolzz=5.0
#tz1=tied-tolzz
tz1=0
tz2=Np        

    
tolzz=2.0
tz1=tz1=tied-tolzz
tz2=Np-tolzz
ax3[0].set_xlim([tz1,tz2])
ax3[0].plot([tied2,tied2],[Emn[0],Emx[0]],'r--')
ax3[0].plot([tied,tied],[Emn[0],Emx[0]],'r--')

ax3[1].set_xlim([tz1,tz2])
ax3[1].plot([tied2,tied2],[Emn[n-1],Emx[n-1]],'r--')
ax3[1].plot([tied,tied],[Emn[n-1],Emx[n-1]],'r--')

yfr3=Par['yfr3']
for i in range(m):
  for j in range(m):
    ax1[i,j].set_xlim([tied,tz2])
    ax1[i,j].set_ylim([-0.5,yfr3])
            
    ax1[i,j].plot([tied2,tied2],[En,Ex],'r--')
    
    

plt.show()


t_in.toc()
