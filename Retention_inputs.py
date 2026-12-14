import numpy as np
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
import matplotlib.image as img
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
     
     'gamma_e':1.3375,#2.675,# Gamma parameter for Excitatory population E
     'gamma_a':8.5,#17.0,# Gamma parameter for AMPA population
     'gamma_I':2.08125,#4.1625,# Gamma parameter for Inhibitory population I
     
     'gamma_r':1.0,
     
     'g_I':4,
     'c_1':615,
     'c_0':177,
     'r_0':5.5,
    
     'a':150.0,#175.0,##(175.0 -- for full oscilation and 150.0 -- for stable focus)
     'b':54,
     'd':0.308,     
     'b_a':0.40,    
            
        
     'J_s':1.75,
     'J_c':0.0107,
     'J_ei':-0.36,
     'J_ii':-0.12,
     'J_ie':1.5,
     
     'J_Aa':0.2,#0.475,
     'J_Ab':0.1,#0.325,
     'J_AI':0.33,#1.0,
     
     'J_0':0.2112,     
     'J_I':0.2005,
     
     'sc_fac':0.15,#0.4,
     
     'Iback_e':0.325,
     'Iback_i':0.425,
     
     'In_reset1':0.0,
     'In_reset2':30.0,#27.0,#30.0,
     
     
     'st_im1':0.8,#0.5,#1.25,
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
     't3st':25.0,#19.0,
     't3ed':26.0,#22.0,
     't3id':27.0,#24.0,
     't4st':28.0,
     't4ed':31.0,
     't4id':33.0,
     
     'trs1':16.0,
     'trs2':20.0,
     
     'tzstq1':9.6,#0.6,
     'tzedq1':14.0,#5.0,
     'tzstcq':15.0,#6.0,
     'tzedcq':24.0,#15.0,
     
     'vel':2.6667,
     'tix':2.00,
     'tix_rs':0.1,
     'tix_rs2':0.8,
     'wm_dif':10.0,
     'In_dif':0.1,
     'tol':0.05,
               
     'st_e':200.0,
     'st_a':200.0,
     'st_i':200.0,
     
     'G':1.0,#16.0,#12.0,
     'dcst':1.0,#2.5,
          
     'Ts':24.0,#70.0,
     'num':24001,#70001,
     
     
     'st_l1':0.90,#1.60,#2.00,#4.0,#0.60,
     'st_h1':1.25,#4.80,#0.90,
     'st_2':0.06,
     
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
    mk=int(m/2)
    
    t1st=Par['t1st']
    t1ed=Par['t1ed']
    t2st=Par['t2st']
    t2ed=Par['t2ed']
    t3st=Par['t3st']
    t3ed=Par['t3ed']
    t4st=Par['t4st']
    t4ed=Par['t4ed']
    
    Tst=[t1st,t2st,t3st,t4st]
    Ted=[t1ed,t2ed,t3ed,t4ed]
    
    idx=np.zeros(n_inp)
    
    for i in range(n_inp):
      idx[i]=(t>Tst[i] and t<Ted[i])
         
               
    Idx=max(idx)  
       
        
    #kix1=(t>=t1st)
    kix2=(t>=t2st)
    kix3=(t>=t3st)
    kix4=(t>=t4st)
              
    if kix2==0:  
       k=0 
    elif kix2==1 and kix3==0:
       k=1
    elif kix3==1 and kix4==0:
       k=2   
    elif kix4==1:
       k=3      
    
    st_1=Par['st_l1']
    st_h=Par['st_h1']
    st_2=Par['st_2']
    
    sig_1=st_1/25
    sig_h=st_h/25
    sig_2=st_2/25
    
        
    #indx=1
    indx=n_inp+1

    In=np.zeros((ns,n))
    
    for i in range(n):
      ij=i%m 
      ii=int((i-ij)/m)
      
      if ii<ij:
         flag=1
      elif ii>ij:
         flag=2
      elif ii==ij:
         if ii<mk:
            flag=1
         elif ii>=mk:
            flag=2      
            
      if flag==1:            
         for j in range(ns):
           if j==0:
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
           
           
      elif flag==2:            
         for j in range(ns):
           if j==1:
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


def Input_stimulus2(t,n_inp,ns,n):  
    
    m=int(math.sqrt(n))
    
    t1st=Par['t1st']
    t1ed=Par['t1ed']
    t2st=Par['t2st']
    t2ed=Par['t2ed']
    t3st=Par['t3st']
    t3ed=Par['t3ed']
    t4st=Par['t4st']
    t4ed=Par['t4ed']
    
    Tst=[t1st,t2st,t3st,t4st]
    Ted=[t1ed,t2ed,t3ed,t4ed]
    
    idx=np.zeros(n_inp)
    
    for i in range(n_inp):
      idx[i]=(t>Tst[i] and t<Ted[i])
         
               
    Idx=max(idx)  
       
        
    #kix1=(t>=t1st)
    kix2=(t>=t2st)
    kix3=(t>=t3st)
    kix4=(t>=t4st)
              
    if kix2==0:  
       k=0 
    elif kix2==1 and kix3==0:
       k=1
    elif kix3==1 and kix4==0:
       k=2   
    elif kix4==1:
       k=3      
    
    st_1=Par['st_l1']
    st_h=Par['st_h1']
    st_2=Par['st_2']
    
    sig_1=st_1/25
    sig_h=st_h/25
    sig_2=st_2/25
    
        
    #indx=1
    indx=n_inp+1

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



def Inhivitory_pattern(t,n):  
    
    m=int(math.sqrt(n))
    mk=int(m/2)
    
    trs1=Par['trs1'] 
    trs2=Par['trs2']  
    
    st_im1=Par['st_im1']
    st_im2=Par['st_im2']
    st_il1=Par['st_il1']
    st_il2=Par['st_il2']
    
        
    temp_din=st_il1
    temp_in=st_im1
    
    Im=np.zeros(n)
    
    for i in range(n):
      ij=i%m 
      ii=int((i-ij)/m)
      
      if t>=trs1 and t<trs2: 
         if ij>=m-mk and ii<mk:         
            Im[i]= temp_in
         else:         
            Im[i]= temp_din
            
      elif t>=trs2: 
         if ij<mk and ii>=m-mk:         
            Im[i]= temp_in
         else:         
            Im[i]= temp_din    
            
      else:
         Im[i]=temp_din        
      
    
    return Im




def Inhivition_reset(t,T_rst,In):
    m=int(math.sqrt(n))
    mk=int(m/2)
    
    In_reset1 = Par['In_reset1']
    In_reset2 = Par['In_reset2']
    
    frq = Par['frq']
    
    
    In_dif=Par['In_dif']
    tix_rs2=Par['tix_rs2']
    
        
    n_rst=len(T_rst)
    
    if n_rst>0:
       t_rst=max(T_rst)
    else:   
       t_rst=0
    
        
    Im_reset=np.zeros(n)
    
    for i in range(n):
      ij=i%m
      ii=int((i-ij)/m)
      
      if ii<ij:
         flag=1
      elif ii>ij:
         flag=2
      elif ii==ij:
         if ii<mk:
            flag=1
         elif ii>=mk:
            flag=2 
            
            
      if flag==2:
         i_sum=sum(In[:,i])
         if i_sum>=In_dif and t<t_rst+tix_rs2:
            Idxy1=1         
         else:
            Idxy1=0
      else:
         Idxy1=0
       
           
            
      if t<t_rst+tix_rs2/2:
         In_r=In_reset1+(math.exp(t-t_rst)-1)*(In_reset2-In_reset1)/(math.exp(tix_rs2/2)-1)
      elif t>=t_rst+tix_rs2/2:
         In_r=In_reset2+(math.exp(t-t_rst-tix_rs2/2)-1)*(In_reset1-In_reset2)/(math.exp(tix_rs2/2)-1)  
      
      
      temp1=((In_reset1+In_r)/2)+((In_r-In_reset1)/2)*math.sin(frq*(t-t_rst))
           
                 
      Im_reset[i]= temp1*Idxy1
    
    return Im_reset



  
def model_SWM_net(z,t,dt,FLN,ns,n_inp):

    ns=ns[0]
    n_inp=n_inp[0]
    
    dim=3*ns+2
    no=np.shape(FLN)
    n=no[1]
    m=int(math.sqrt(n))
    mk=int(m/2)
    
    
    tau_e = Par['tau_e']
    tau_a = Par['tau_a']
    tau_I = Par['tau_I']
        
    tau_n = Par['tau_n']
    tau_r = Par['tau_r']
    
    gamma_e = Par['gamma_e']
    gamma_a = Par['gamma_a']
    gamma_I = Par['gamma_I']
    
    gamma_r = Par['gamma_r']
    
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
    
        
    global t_inst
    global t_rst
    
    dz=np.zeros(dim*n+4)
           
    #In=Input_stimulus(t,n_inp,ns,n)
    In=Input_stimulus2(t,n_inp,ns,n)
    
    dif=0 
    dif2=0
    
    for i in range(n):
      ij=i%m 
      ii=int((i-ij)/m)
      
      if ii<ij:
         flag=1
      elif ii>ij:
         flag=2
      elif ii==ij:
         if ii<mk:
            flag=1
         elif ii>=mk:
            flag=2     
       
      if flag==1:
         for j in range(ns):
           dif= dif+In[j,i]           
           for k in range(ns):
             dif2= dif2+abs(z[dim*i+2*ns+1+j]-z[dim*i+2*ns+1+k])
    dif=dif/(2*mk*mk)
    dif2=dif2/(2*mk*mk*(ns-1))
    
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
    
                   
    input_ee=np.zeros(ns)
    phi_e=np.zeros(ns)
    
    dns=ns+1
    noise=np.random.normal(0,1,n*(ns+1)+ns)
    
    
    Im_i=Inhivitory_pattern(t,n) 
    #In_reset=np.zeros(n)   
    In_reset=Inhivition_reset(t,t_rst,In) 
    
    
         
    for i in range(n):
    
       
      sI    = z[dim*i+2*ns]
      rI    = z[dim*i+3*ns+1]
      
      loc_cup=J_c*np.ones((ns,ns))
      loc_cupa=J_Ab*np.ones((ns,ns))
      
      se=np.zeros(ns)
      sea=np.zeros(ns)
      re=np.zeros(ns)
      Ie=np.zeros(ns)
      
      for j in range(ns):
        loc_cup[j,j]=J_s
        loc_cupa[j,j]=J_Aa
        
        se[j]    = z[dim*i+j]
        sea[j]    = z[dim*i+ns+j]
        re[j]    = z[dim*i+2*ns+1+j] 
        
        Ie[j] = In[j,i]
        
            
      input_e = np.matmul(loc_cup,se)+np.matmul(loc_cupa,sea)  
      
             
      I_i = Im_i[i]+ In_reset[i]
      input_I = J_ie*sum(se)+J_AI*sum(sea)+J_ii*sI+Iback_i+input_net[ns,i]+I_i     
      
      
      for j in range(ns):
      
        
        input_ee[j]=input_e[j]+J_ei*sI+Iback_e+input_net[j,i]+Ie[j]      
        
        phi_e[j] = a*(input_ee[j]-b_a)/(1-np.exp(-d*a*(input_ee[j]-b_a)))   
        
        dz[dim*i+j] = (-(se[j]/tau_e)+(1-se[j])*(gamma_e/sc_fac)*re[j])+st_e*math.sqrt(dt)*noise[dns*i+j]
        dz[dim*i+2*ns+1+j] = ((sc_fac*phi_e[j]-re[j])/tau_r)*gamma_r
        
        dz[dim*i+ns+j] = (-(sea[j]/tau_a)+(gamma_a/sc_fac)*re[j])+st_a*math.sqrt(dt)*noise[dns*i+ns+j]        
      
                 
      g1=int(input_I>=(c_0-r_0*g_I)/c_1)
      phi_I = g1*(((c_1*input_I-c_0)/g_I)+r_0)
      
      dz[dim*i+2*ns] = (-(sI/tau_I)+(gamma_I/sc_fac)*rI)+st_i*math.sqrt(dt)*noise[dns*i+2*ns]
      dz[dim*i+3*ns+1] = ((sc_fac*phi_I-rI)/tau_r)*gamma_r
      
         
    #print(t)  
    
    return dz 



    
## ...................................
t_in = TicToc() #create instance of class

t_in.tic() #Start timer

#

global t_inst
global t_rst
t_rst=[]
t_inst=[]
##..Defining dimenson of the problem ........................................................

ns=4
#ns=5

dim=3*ns+2


m=8
mk=int(m/2)
n=m*m

##.................................................................................................

G_cup=Par['G']
G=G_cup/n
dcst=Par['dcst']


##.................................................................................................
n_inp=4 

st_s=0.1
st_a=0.1
st_r=0.01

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
  
  ij=i%m
  ii=int((i-ij)/m)  
       
  for j in range(i+1,n):
    
    
    jj=j%m
    ji=int((j-jj)/m)
    
    dst[i,j]=math.sqrt(((ii-ji)**2)+((ij-jj)**2))    
    dst[j,i]=dst[i,j]
    
    GLN[i,j]=G*(dcst/math.pow(dst[i,j],2))  
    
    GLN[j,i]=GLN[i,j]   
    
  
  for j in range(ns):
    z1[dim*i+j+1]=z1[dim*i]
    z1[dim*i+ns+j+1]=z1[dim*i+ns+1]
    z1[dim*i+2*ns+j+2]=z1[dim*i+2*ns+1]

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

t = np.linspace(0,Np,nn1)

dt=Np/(nn1-1)

DT=[dt]

t1st=Par['t1st']
t1ed=Par['t1ed']
t1id=Par['t1id']
t2st=Par['t2st']
t2ed=Par['t2ed']
t2id=Par['t2id']
t3st=Par['t3st']
t3ed=Par['t3ed']
t3id=Par['t3id']
t4st=Par['t4st']
t4ed=Par['t4ed']
t4id=Par['t4id']

tix_rs = Par['tix_rs']
tix_rs2 = Par['tix_rs2']

trs1=Par['trs1'] 
trs2=Par['trs2'] 


##.........................................................................
x=rungekutta4_reset(close(model_SWM_net,*DT,*FLN,Ns,N_inp), z1, t)

print('simulation completed')
##.........................................................................

n0=int(nn1/5)
n0=0

tt=t[n0:nn1]

nk=int(m-2*mk)

figa, axa = plt.subplots()


tst=t1st
ted=t1ed

temp=np.zeros((n,2*ns))
y=np.zeros((ns+1,nn1-n0))
X=np.zeros((ns+1,nn1))


tol=(3/ns)*0.75
csa=1.2

#clr=create_dark_sparse_colors(ns,tol)
if ns<=4:
   clr=[]
   clr.append([0, 1/(csa), 1/(csa)])
   clr.append([1/(csa), 0, 1/(csa)])
   clr.append([1/(csa), 1/(csa), 0])
   clr.append([0, 1/(csa+1), 1/(csa+1)])
else:
   clr=create_dark_sparse_colors(ns,tol)


#print('plots start')
Tem=np.zeros((m,m,nn1-n0,ns))

Emn=np.zeros(n)
Emx=np.zeros(n)
for i in range (n):
  jk=i%m
  ik=int((i-jk)/m)
    
  
  for j in range(ns):
    y[j,:]=x[n0:nn1,dim*i+2*ns+1+j]
    X[j,:]=X[j,:]+x[n0:nn1,dim*i+2*ns+1+j]/n
    
    temp[:,2*j]=np.amin(y[j,:],axis=0)
    temp[:,2*j+1]=np.amax(y[j,:],axis=0)
    
    Tem[ik,jk,:,j]=y[j,:]
    
  y[ns,:]=x[n0:nn1,dim*i+3*ns+1]
  X[ns,:]=x[:,dim*i+3*ns+1]
  
  emn=np.amin(temp,axis=1)
  emx=np.amax(temp,axis=1)  
  Emn[i]=min(emn)
  Emx[i]=max(emx)
    
  
Ex=max(Emx)
En=min(Emn)    

for j in range(ns):
  text='pop'+str(j+1)      
  axa.plot(tt,X[j,:],linestyle='-',color=clr[j],label=text)     
axa.plot([trs1,trs1],[En,Ex],'r--')
axa.plot([trs2,trs2],[En,Ex],'r--')
axa.set_xlabel('time')
axa.set_ylabel('avg firing rate')
  
  
  
lines_labels = [axa.get_legend_handles_labels() for axa in figa.axes]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
figa.legend(lines, labels,loc='upper center',ncol=ns)


t_1=14.0
t_2=Np

ylim1=5.0
ylim2=15.0

axa.set_xlim([t_1,t_2])
axa.set_ylim([ylim1,ylim2])

Temp2=np.zeros((m,m,3))

width=1024
height=1024
alpha=0.1

alpha2=0.75
alpha3=1.05

tst=[100,6001,10251,15001]
num=len(tst)

gr=9

fig1, ax1 = plt.subplots(1, num)
for i in range(num):       
  ii=int(tst[i])
  if i==0:
     Temp2=np.ones((m,m,3))
     
  else:  
     Temp2=np.zeros((m,m,3))
     Enn=np.min(np.min(np.min(Tem[:,:,ii,:],axis=0),axis=0))
     Enx=np.max(np.max(np.max(Tem[:,:,ii,:],axis=0),axis=0))
  
     for j in range(m):
       for k in range(m):
      
         tp1=1-math.pow((Tem[j,k,ii,0]-Enn)/(Enx-Enn),alpha2)
         tp2=1-math.pow((Tem[j,k,ii,1]-Enn)/(Enx-Enn),alpha2)
         tp3=1-math.pow((Tem[j,k,ii,2]-Enn)/(Enx-Enn),alpha2)
         tp4=math.pow((Tem[j,k,ii,3]-Enn)/(Enx-Enn),alpha2)
      
         tpp1=tp1/(csa+tp4)
         tpp2=tp2/(csa+tp4)
         tpp3=tp3/(csa+tp4)
      
        
         Temp2[j,k,0]=(1-tp4)*math.pow(tpp1,alpha3)
         Temp2[j,k,1]=math.pow(tpp2,alpha3)
         Temp2[j,k,2]=math.pow(tpp3,alpha3)
 
  txt_sp='2i_Color_map_t='
  name_txt=txt_sp+str(t[int(tst[i])])+'.jpeg'
    
  plt.imsave(path.join(outpath_fig2,name_txt),Temp2,dpi=600)  
  img_array2 = cv2.imread(path.join(outpath_fig2,name_txt))
  
  #new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_CUBIC)
  #new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_AREA)
  new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_NEAREST)
  
  cv2.imwrite(path.join(outpath_fig2,name_txt), new_array2)  
  img_array2 = cv2.imread(path.join(outpath_fig2,name_txt))
    
  for k in range(gr+1):
    if k==gr:
       
       cv2.line(img_array2, (img_array2.shape[1]-1, 0),(img_array2.shape[1]-1, img_array2.shape[0]), (0, 0, 0), 1, 1)
       cv2.line(img_array2, (0, img_array2.shape[0]-1),(img_array2.shape[1]-1, img_array2.shape[0]-1), (0, 0, 0), 1, 1)
    else:
       
       cv2.line(img_array2, (int(img_array2.shape[1]*(k/gr)), 0),(int(img_array2.shape[1]*(k/gr)), img_array2.shape[0]), (0, 0, 0), 1, 1)
       cv2.line(img_array2, (0, int(img_array2.shape[1]*(k/gr))),(img_array2.shape[1], int(img_array2.shape[0]*(k/gr))), (0, 0, 0), 1, 1)
      
  
      
  cv2.imwrite(path.join(outpath_fig2,name_txt), img_array2)
  pic=img.imread(path.join(outpath_fig2,name_txt))
  ax1[i].imshow(pic)
  ax1[i].axis('off')
  txt='t='+str(t[int(tst[i])])
  ax1[i].set_title(txt)
  os.remove(path.join(outpath_fig2,name_txt))
  
  
tst=[15001,18001,22001]
num=len(tst)

gr=9

fig2, ax2 = plt.subplots(1, num)
for i in range(num):       
  ii=int(tst[i])
  Temp2=np.zeros((m,m,3))
  Enn=np.min(np.min(np.min(Tem[:,:,ii,:],axis=0),axis=0))
  Enx=np.max(np.max(np.max(Tem[:,:,ii,:],axis=0),axis=0))
  
  for j in range(m):
    for k in range(m):
      
      tp1=1-math.pow((Tem[j,k,ii,0]-Enn)/(Enx-Enn),alpha2)
      tp2=1-math.pow((Tem[j,k,ii,1]-Enn)/(Enx-Enn),alpha2)
      tp3=1-math.pow((Tem[j,k,ii,2]-Enn)/(Enx-Enn),alpha2)
      tp4=math.pow((Tem[j,k,ii,3]-Enn)/(Enx-Enn),alpha2)
      
      tpp1=tp1/(csa+tp4)
      tpp2=tp2/(csa+tp4)
      tpp3=tp3/(csa+tp4)
      
        
      Temp2[j,k,0]=(1-tp4)*math.pow(tpp1,alpha3)
      Temp2[j,k,1]=math.pow(tpp2,alpha3)
      Temp2[j,k,2]=math.pow(tpp3,alpha3)
 
  txt_sp='2i_Color_map_t='
  name_txt=txt_sp+str(t[int(tst[i])])+'.jpeg'
    
  plt.imsave(path.join(outpath_fig2,name_txt),Temp2,dpi=600)  
  img_array2 = cv2.imread(path.join(outpath_fig2,name_txt))
  
  #new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_CUBIC)
  #new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_AREA)
  new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_NEAREST)
  
  cv2.imwrite(path.join(outpath_fig2,name_txt), new_array2)  
  img_array2 = cv2.imread(path.join(outpath_fig2,name_txt))
    
  for k in range(gr+1):
    if k==gr:
       
       cv2.line(img_array2, (img_array2.shape[1]-1, 0),(img_array2.shape[1]-1, img_array2.shape[0]), (0, 0, 0), 1, 1)
       cv2.line(img_array2, (0, img_array2.shape[0]-1),(img_array2.shape[1]-1, img_array2.shape[0]-1), (0, 0, 0), 1, 1)
    else:
       
       cv2.line(img_array2, (int(img_array2.shape[1]*(k/gr)), 0),(int(img_array2.shape[1]*(k/gr)), img_array2.shape[0]), (0, 0, 0), 1, 1)
       cv2.line(img_array2, (0, int(img_array2.shape[1]*(k/gr))),(img_array2.shape[1], int(img_array2.shape[0]*(k/gr))), (0, 0, 0), 1, 1)
      
  
      
  cv2.imwrite(path.join(outpath_fig2,name_txt), img_array2)
  pic=img.imread(path.join(outpath_fig2,name_txt))
  ax2[i].imshow(pic)
  ax2[i].axis('off')
  txt='t='+str(t[int(tst[i])])
  ax2[i].set_title(txt)
  os.remove(path.join(outpath_fig2,name_txt))

plt.show()


t_in.toc()
