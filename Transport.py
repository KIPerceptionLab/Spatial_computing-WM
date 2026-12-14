import numpy as np
import matplotlib
import matplotlib.pyplot as plt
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
     't2st':9.0,
     't2ed':12.0,
     't2id':14.0,
     
     'tied':65.0,
     'tied2':75.0,
     
     'delay1':1.8,#1.6,#1.7,
     'delay2':1.1,#1.3,#1.2,
     
     'trst':0.9,#1.2,#2.0,
     'tred':0.4,#0.5,#1.0,
          
     'tzstq1':9.6,
     'tzedq1':14.0,
     'tzstq2':21.0,
     'tzedq2':27.0,
     'tzstcq':21.0,
     'tzedcq':48.0,
     
     'tsy1':50.0,
     'tsy2':85.0,
     
     'vel1':0.6,#0.6,#0.6,
     'vel2':1.2,#1.5,#1.2,
     'tix':2.00,
     'tix_rs':0.1,
     'tix_rs2':0.6,#0.8,
     'wm_dif':10.0,
     'In_dif':0.1,
     'tol':0.05,
     'tolz':0.9,
     'tolz2':0.75,
               
     'st_e':1.0,
     'st_a':1.0,
     'st_i':1.0,
     
     'G':12.0,#8.0,#16.0,
     'dcst':1.0,
          
     'Ts':31.0,#27.0,
     'num':31001,#27001,
     
     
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




def Inhivitory_pattern(t,T_inst,T_rst,n,od):  
    
    m=int(math.sqrt(n))
    mk=int(m/3)
    
        
    vel=Par['vel']
    nyy=mk
    nz=4*nyy
    
    nyy2=(m-mk)-1
    nz2=4*nyy2
    
    st_im1=Par['st_im1']
    st_im2=Par['st_im2']
    st_il1=Par['st_il1']
    st_il2=Par['st_il2']
    frq = Par['frq']
    
    tied=Par['tied']
    tied2=Par['tied2']        
    
    n_ist=len(T_inst)
    n_rst=len(T_rst)
    
    trs=np.zeros(n_ist)
        
    if n_ist>1:
       for i in range(n_ist):
         p_dis=nyy
         trs[i]=T_inst[i]+p_dis/vel
         
         p_dis2=2*nyy2
         
         trs21=tied+p_dis2/vel
         trs22=tied+p_dis/vel
         
         trs31=tied+p_dis2/vel
         trs32=tied+p_dis/vel
         
             
       t1st=T_inst[i-1]
       tid=max(T_inst)
    else: 
       t1st=0
       tid=0          
             
         
    kiy1=(t<t1st)
    kiy2=(t>=t1st and t<tid)
    kiy3=(t>=tid and t<tied)
    kixx=(t>=tied)
    kix1=(t>=tied and t<tied2)
    kiz=(t>=tied2)
    
    #temp_din=((st_il1+st_il2)/2)+((st_il2-st_il1)/2)*math.sin(frq*(t-tid))
    #temp_in=((st_im1+st_im2)/2)+((st_im2-st_im1)/2)*math.sin(frq*(t-tid))
    
    temp_din=st_il1
    temp_in=st_im1
    temp=-(temp_in-temp_din)
    
    
        
    Im=np.zeros(n)
    Im21=np.zeros(n)
    Im31=np.zeros(n)
    Im22=np.zeros(n)
    Im33=np.zeros(n)
    Im20=np.zeros(n)
    
    for i in range(n):
      ij=i%m 
      ii=int((i-ij)/m)
            
      if ij>0 and ij<mk and ii>0 and ii<mk:         
         Im21[i]= 1
      else:         
         Im21[i]= 0
      if ij>mk and ij<2*mk and ii>0 and ii<mk:         
         Im22[i]= 1
         Im20[i]= 0
      else:         
         Im22[i]= 0 
         Im20[i]= 1
      if ij>=m-mk and ij<m-1 and ii>=m-mk and ii<m-1:         
         Im31[i]= 1
      else:         
         Im31[i]= 0
      if ij>=mk and ij<m-mk-1 and ii>=m-mk and ii<m-1:         
         Im33[i]= 1
         Im20[i]= 0
      else:         
         Im33[i]= 0 
                  
      if ii+ij==m-1:  
         Im[i]= temp_in 
      else:
         Im[i]= temp_din
             
    Im=Im.reshape(m,m)
    Im21=Im21.reshape(m,m)
    Im31=Im31.reshape(m,m)
    Im22=Im22.reshape(m,m)
    Im33=Im33.reshape(m,m)
    Im20=Im20.reshape(m,m)
        
        
    Im_i=np.zeros((m,m))
    
    if kixx==0:
       if tid<=0:
          ix=0
          iy=0
       else:
          if kiy1==1:
             ix=0
             iy=0          
          if kiy2==1:  
             ix=0
             iy=0         
          if kiy3==1:
             t_im=(t-tid)*vel
             ix=int(np.floor(t_im))%nz 
             iy=1 
       
          
       jk=ix%nyy 
       ik=int((ix-jk)/nyy)
    
       if iy==0:
          Im_i=np.ones((m,m))*temp_din
       elif iy==1:
          if ik==0:
             Im_k=np.roll(Im21,jk+1, axis=1) 
             Im_j=np.roll(Im31,-(jk+1), axis=1)
             Im_i=(Im_j+Im_k)*temp+np.ones((m,m))*temp_in
          else:
             Im_i=(Im22+Im33)*temp+np.ones((m,m))*temp_in
             #Im_i=Im
          
       
       if iy==0:
          for i in range(1,m):
            for j in range(1,m):
              if i+j!=m-1:
                 Im_i[i,j]=temp_din
                 
       if n_ist<=1:
          for i in range(m-mk,m-1):
            for j in range(mk,mk+2):  
              Im_i[i,j]=temp_in
          for i in range(1,mk):
            for j in range(mk+1,2*mk):  
              Im_i[i,j]=temp_in
           
       elif n_ist>1 and t>=trs[1]:
          for i in range(m-mk,m-1):
            for j in range(mk,mk+2):  
              Im_i[i,j]=temp_din
          for i in range(1,mk):
            for j in range(mk+1,2*mk):  
              Im_i[i,j]=temp_din
               
           
       for i in range(0,m):
         Im_i[i,m-1-i]=temp_in    
           
         
    
    if kix1==1:             
           
       if od==1:
          t_im=(t-tied)*vel
          ix=int(np.floor(t_im))%nz2
          jk=ix%nyy2 
          ik=int((ix-jk)/nyy2)
          if ik==0:
             if jk<3:
                Im_i=Im22*temp_din+Im33*temp_din+Im20*temp_in
             else:   
                Im_k=np.roll(Im22,(jk-2), axis=1)
                Im_j=np.roll(Im33,-(jk-2), axis=1) 
                Im_i=(Im_j+Im_k)*temp+np.ones((m,m))*temp_in
          elif ik==1:
             Im_k=np.roll(Im22,nyy2-3, axis=1) 
             Im_k=np.roll(Im_k,(jk+1), axis=0) 
             Im_j=np.roll(Im33,-(nyy2-3), axis=1) 
             Im_j=np.roll(Im_j,-(jk+1), axis=0) 
             Im_i=(Im_j+Im_k)*temp+np.ones((m,m))*temp_in
          else:
             Im_i=(Im21+Im31)*temp+np.ones((m,m))*temp_in  
             
          if t>=trs21: 
             Im_i=np.ones((m,m))*temp_in
             for i in range(1,mk):
               for j in range(1,mk):
                 Im_i[i,j]=temp_din
             for i in range(m-mk,m-1):
               for j in range(m-mk,m-1):
                 Im_i[i,j]=temp_din
                 
        
              
       elif od==0:
          t_im=(t-tied)*vel
          ix=int(np.floor(t_im))%nz  
          jk=ix%nyy 
          ik=int((ix-jk)/nyy)
          if ik==0:
             if jk<3:
                Im_k=np.roll(Im22,-(jk+1), axis=1)
                Im_j=np.roll(Im33,(jk+1), axis=1)
                Im_i=(Im_j+Im_k)*temp+np.ones((m,m))*temp_in
             else: 
                Im_i=(Im21+Im31)*temp+np.ones((m,m))*temp_in 
          else:
             Im_i=(Im21+Im31)*temp+np.ones((m,m))*temp_in       
             
          if t>=trs22: 
             Im_i=np.ones((m,m))*temp_in
             for i in range(1,mk):
               for j in range(1,mk):
                 Im_i[i,j]=temp_din
             for i in range(m-mk,m-1):
               for j in range(m-mk,m-1):
                 Im_i[i,j]=temp_din    
               
    
    if kiz==1:
              
       for i in range(m):
         for j in range(m):  
           if i+j==m-1:
              Im_i[i,j]=temp_in
           else:
              Im_i[i,j]=temp_din
       
       for i in range(1,mk):    
         for j in range(mk+1,2*mk):  
           Im_i[i,j]=temp_in
           
       for i in range(m-mk,m-1):    
         for j in range(mk,mk+2):  
           Im_i[i,j]=temp_in    
    
          
    In_h=Im_i.reshape(n)
    
    return In_h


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
    
    
def Inhivitory_pattern3(t,T_inst,T_rst,n):  
    
    m=int(math.sqrt(n))
    mk=int(m/3)
    mq=int(m/2)
    
        
    vel1=Par['vel1']
    vel2=Par['vel2']
    nyy=m-mk
    nz=4*nyy
    
    st_im1=Par['st_im1']
    st_im2=Par['st_im2']
    st_il1=Par['st_il1']
    st_il2=Par['st_il2']
    frq = Par['frq']
    
    tied=Par['tied']
    tied2=Par['tied2']        
    
    trdt=Par['t2id']
    
    n_ist=len(T_inst)
    
    if n_ist>1:
       t1st=T_inst[n_ist-1]
       tid=max(T_inst)
    else: 
       t1st=0
       tid=0    
    
        
    #temp_din=((st_il1+st_il2)/2)+((st_il2-st_il1)/2)*math.sin(frq*(t-tid))
    #temp_in=((st_im1+st_im2)/2)+((st_im2-st_im1)/2)*math.sin(frq*(t-tid))
    
    temp_din=st_il1
    temp_in=st_im1
    temp=-(temp_in-temp_din)
    
    Im_i=np.zeros((m,m))
    Im_1=np.zeros((m,m))
    Im_2=np.zeros((m,m))
    for j in range(mk):
      for i in range(m):
        if i<mq:
           Im_1[i,j]=1
           Im_2[i,j]=0
        elif i>mq: 
           Im_1[i,j]=0
           Im_2[i,j]=1
       
    
    if tid<=0:
       iy=0
       t_im1=0
       t_im2=0
    else:
       if t<trdt:
          iy=0
          t_im1=0
          t_im2=0
       elif t>=trdt:  
          t_im1=(t-trdt)*vel1
          t_im2=(t-trdt)*vel2
          iy=1        
          
    jk1=int(np.floor(t_im1))%nyy 
    ik1=int((np.floor(t_im1)-jk1)/nyy)
    jk2=int(np.floor(t_im2))%nyy 
    ik2=int((np.floor(t_im2)-jk2)/nyy)
    
    iik1=(ik1==0)
    iik2=(ik2==0)
    
    
    if iy==0:
       Im_i=np.ones((m,m))*temp_din
    elif iy==1:
       Im_k=np.roll(Im_1,iik1*(jk1+1), axis=1)*iik1        
       Im_j=np.roll(Im_2,iik2*(jk2+1), axis=1)*iik2 
       
       #Im_k=np.roll(Im_1,(m-mk)*ik1+(jk1+1), axis=1)        
       #Im_j=np.roll(Im_2,(m-mk)*ik2+(jk2+1), axis=1) 
       
       Im_i=(Im_j+Im_k)*temp+np.ones((m,m))*temp_in
             
    if t<trdt:
       for i in range(m):
         for j in range(mk):
           Im_i[i,j]=temp_din
         for j in range(mk,m):
           Im_i[i,j]=temp_in  
    
    for i in range(m):
      Im_i[mq,i]=temp_in
    
          
       

    
    In_h=Im_i.reshape(n)
    
    return In_h





def Inhivition_reset(t,T_rst,In):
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
         
         if ii>int(m/2):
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
         
         if ii<=int(m/2): 
            if t>=tied and t<tied2:
               delay=delay1
            elif t>=tied2:
               delay=delay2   
         elif ii>int(m/2):
            if t>=tied and t<tied2:
               delay=delay2
            elif t>=tied2:
               delay=delay1    
         
         t_temp=t-tied
         iy=int(t_temp/delay)       
         t_rst=tied+iy*delay 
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
   
       
  
def model_SWM_net(z,t,dt,FLN,ns,n_inp):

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
           
       
      if ii>int(m/2):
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
    
    
    Im_i=Inhivitory_pattern3(t,t_inst,t_rst,n) 
    [In_reset,Ib]=Inhivition_reset(t,t_rst,In)    
    
         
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

idd=int(t2st*nn1/Np)+1
##.........................................................................
tol=(3/ns)*0.75
#csa=1
csa=1.2

if ns<=4:
   clr=[]
   clr.append([0, 1/(csa), 1/(csa)])
   clr.append([1/(csa), 0, 1/(csa)])
   clr.append([1/(csa), 1/(csa), 0])
   clr.append([1/(csa+1), 0, 1/(csa+1)])
else:
   clr=create_dark_sparse_colors(ns,tol)

###############################################################
n_try=300
###############################################################


global t_inst
global t_rst
t_rst=[]
t_inst=[]

x=rungekutta4_reset(close(model_SWM_net,*DT,*FLN,Ns,N_inp), z1, t)

#print('simulation completed')
##.........................................................................
n0=int(nn1/5)
n0=0

tt=t[n0:nn1]

nk=int(m-2*mk)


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


temp=np.zeros((n,2*ns))
y=np.zeros((ns+1,nn1-n0))
yt=np.zeros((ns+1,nn1-n0))
yy1=np.zeros((ns+1,nn1-n0))
yy2=np.zeros((ns+1,nn1-n0))
X=np.zeros((ns+1,nn1))

#print('plots start')

Tem=np.zeros((m,m,nn1-n0,ns))

for i in range (n):
  jk=i%m
  ik=int((i-jk)/m)
    
  
  for j in range(ns):
    y[j,:]=x[n0:nn1,dim*i+2*ns+1+j]
    X[j,:]=X[j,:]+x[n0:nn1,dim*i+2*ns+1+j]/n
        
    yt[j,idd:nn1-n0]=x[idd:nn1-n0,dim*i+2*ns+1+j]
    yy1[j,:]=x[n0:nn1,2*ns+1+j]      
    yy2[j,idd:nn1-n0]=x[idd:nn1-n0,dim*m*(m-1)+2*ns+1+j]   
    
    temp[:,2*j]=np.amin(y[j,:],axis=0)
    temp[:,2*j+1]=np.amax(y[j,:],axis=0)
   
 
  y[ns,:]=x[n0:nn1,dim*i+3*ns+1]
  X[ns,:]=x[:,dim*i+3*ns+1]
  
  Tem[ik,jk,:,0]=y[0,:]
  Tem[ik,jk,:,1]=y[1,:]
  Tem[ik,jk,:,2]=y[2,:]
  Tem[ik,jk,:,3]=y[3,:]
  


Temp2=np.zeros((m,m,3))

width=1024
height=1024
alpha=0.1

alpha2=0.75
alpha3=1.05


num=7
tx1=13001
tx2=19001
tst=[101]
tst1=np.linspace(tx1,tx2,num)
tst=tst=np.append(tst,tst1)

num=len(tst)

gr=8

#csa=1
csa=1.0
nm=int(num/2)
fig1, ax1 = plt.subplots(2, nm)
for i in range(num):
  jk=i%nm
  ik=int((i-jk)/nm)
      
  ii=int(tst[i])
  if i==0:
     Temp2=np.ones((m,m,3))
     
  else:   
          
     Enn=np.min(np.min(np.min(Tem[:,:,ii,:],axis=0),axis=0))
     Enx=np.max(np.max(np.max(Tem[:,:,ii,:],axis=0),axis=0))
     Enn1=np.min(np.min(Tem[:,:,ii,0],axis=0))
     Enx1=np.max(np.max(Tem[:,:,ii,0],axis=0))
     Enn2=np.min(np.min(Tem[:,:,ii,1],axis=0))
     Enx2=np.max(np.max(Tem[:,:,ii,1],axis=0))
     Enn3=np.min(np.min(Tem[:,:,ii,2],axis=0))
     Enx3=np.max(np.max(Tem[:,:,ii,2],axis=0))
     Enn4=np.min(np.min(Tem[:,:,ii,3],axis=0))
     Enx4=np.max(np.max(Tem[:,:,ii,3],axis=0))
     for j in range(m):
       for k in range(m):
      
         tp1=1-math.pow((Tem[j,k,ii,0]-Enn)/(Enx-Enn),alpha2)
         tp2=1-math.pow((Tem[j,k,ii,1]-Enn)/(Enx-Enn),alpha2)
         tp3=1-math.pow((Tem[j,k,ii,2]-Enn)/(Enx-Enn),alpha2)
         tp4=math.pow((Tem[j,k,ii,3]-Enn)/(Enx-Enn),alpha2)
      
         tpp1=tp1/(csa+tp4)
         tpp2=tp2/(csa+tp4)
         tpp3=tp3/(csa+tp4)
      
        
         Temp2[j,k,0]=math.pow(tpp1,alpha3)
         Temp2[j,k,1]=(1-tp4)*math.pow(tpp2,alpha3)
         Temp2[j,k,2]=math.pow(tpp3,alpha3)
 
 
  txt_sp='Transport_Color_map_t='
  name_txt=txt_sp+str(t[int(tst[i])])+'_'+str(n_try)+'.jpeg'
  
  
  plt.imsave(path.join(outpath_fig2,name_txt),Temp2,dpi=600)  
  img_array2 = cv2.imread(path.join(outpath_fig2,name_txt))
  
  #new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_CUBIC)  
  new_array2 = cv2.resize(img_array2, (width, height), interpolation=cv2.INTER_AREA)
  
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
  ax1[ik,jk].imshow(pic)
  ax1[ik,jk].axis('off')
  txt='t='+str(t[int(tst[i])])
  ax1[ik,jk].set_title(txt)
  os.remove(path.join(outpath_fig2,name_txt))
plt.show() 

t_in.toc()
