import time
import numpy as np
import pandas as pd
import csv
from random import *
from pylab import *
import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn import preprocessing

np.random.seed(42)
time_st = time.time()

iot = r'data/database-numerical simulation-1.xlsx'

con_datai_ch = pd.read_excel(iot)
con_title = np.array(pd.read_excel(iot,header=None,nrows=1))
con_datai_ch = np.array(con_datai_ch)
np.random.shuffle(con_datai_ch)


iii = int(con_datai_ch.shape[0]*0.8)
con_x0 = con_datai_ch[:,1:-1]
con_y0 = con_datai_ch[:,-1:]
con_x_title = con_title[:,1:-1]
con_y_title = con_title[:,-1:]



stdsclx = preprocessing.StandardScaler()
stdsclx.fit(con_x0)
con_x = stdsclx.transform(con_x0)
con_x_beforepca = np.zeros([con_x.shape[0],con_x.shape[1]])
con_x_beforepca[:,:] = con_x[:,:]

stdscly = preprocessing.StandardScaler()
stdscly.fit(con_y0)
con_y = stdscly.transform(con_y0)


x_train_ch = con_x[:iii,:]
y_train_ch = con_y[:iii,:]
x_test_ch = con_x[iii:,:]
y_test_ch = con_y[iii:,:]

x_test_ch_beforepca = con_x_beforepca[:,:]

print(x_train_ch.shape)
print(y_train_ch.shape)



from sklearn.neural_network import MLPRegressor
clf_ring24 = MLPRegressor(hidden_layer_sizes=(40,20),activation='logistic',solver='sgd',learning_rate='adaptive',alpha=0.01,max_iter=1000)
clf_ring24.fit(x_train_ch,y_train_ch) 

y_pre = clf_ring24.predict(x_test_ch)

y_pre = np.array(y_pre)
xx = range(y_pre.shape[0])
plt.plot(xx[:],y_test_ch[:])
plt.plot(xx[:],y_pre[:])

plt.show()

figure, ax = plt.subplots(figsize=(6,6))
myfont = matplotlib.font_manager.FontProperties(fname=r'times.ttf')
plt.xlabel('prediction(mm)',fontproperties = myfont,fontsize = 20)
plt.ylabel('monitored value(mm)',fontproperties = myfont,fontsize = 20)
plt.xlim(-3,3)
plt.ylim(-3,3)

plt.scatter(y_test_ch[:],y_pre[:])

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
r2 = r2_score(y_test_ch[:],y_pre[:])
print('r2:',r2)

