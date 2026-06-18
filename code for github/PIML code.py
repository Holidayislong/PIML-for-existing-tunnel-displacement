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

time_st = time.time()

condata = []
iot = r'data/data - construction.xlsx'

datai = pd.read_excel(iot,skiprows = [0])
contitle = np.array(pd.read_excel(iot,header=None,nrows=1))
condata.append(np.array(datai))
datai = np.array(datai)
consp = datai
consp_original = datai.copy()

#%%   Preprocessing of jack stroke difference: Kalman filter
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math


n_iter = consp.shape[0]
sz = (n_iter,) # size of array
z = consp[:,2]

Q = 1e-5 # process variance

# allocate space for arrays
xhat=np.zeros(sz)      # a posteri estimate of x
P=np.zeros(sz)         # a posteri error estimate
xhatminus=np.zeros(sz) # a priori estimate of x
Pminus=np.zeros(sz)    # a priori error estimate
K=np.zeros(sz)         # gain or blending factor

R = 0.1**4 # estimate of measurement variance, change to see effect

# intial guesses
xhat[0] = consp[0,2]
P[0] = 1.0

for k in range(1,n_iter):
    # time update
    xhatminus[k] = xhat[k-1]
    Pminus[k] = P[k-1]+Q

    # measurement update
    K[k] = Pminus[k]/( Pminus[k]+R )
    xhat[k] = xhatminus[k]+K[k]*(z[k]-xhatminus[k])
    P[k] = (1-K[k])*Pminus[k]

consp[:,2] = xhat

'''Remove time periods without construction parameters.'''

consp = np.delete(consp,[-1],axis = 0)

consplist = []
for i in range(consp.shape[0]):
    if consp[i,6] > 300:
        consplist.append(consp[i,:])
        
consp = np.array(consplist)

'''Dataset construction: note the phase selection. The boundary between the two phases is 29 for the middle line, 51 for the east line.'''
dataset = np.array(consp[:,:])
y0 = dataset[:,4:5]

'''Selection of input parameters.'''
'''Adjust the input parameters of the big data model to match the mean and variance of the FEM surrogate model.'''
grouting = dataset[1:,39:40] - dataset[:-1,39:40]
delta_time = dataset[1:,0:1] - dataset[:-1,0:1]
delta_time = delta_time/delta_time[0]
grouting = grouting/delta_time
for i in range(grouting.shape[0]):
    if grouting[i,0] < 0:
        grouting[i,0] = 0
grouting = np.vstack((np.array([0])[:,np.newaxis],grouting))

x0 = np.hstack((dataset[:,6:7],dataset[:,31:32] - 2.23,dataset[:,36:37],grouting+0.952,dataset[:,11:12]-dataset[0,11] + 23.9,dataset[:,13:14]-dataset[0,13]+44.35))

contitle0 = np.hstack((contitle[:,6:7],contitle[:,31:32],contitle[:,36:37],contitle[:,39:40],contitle[:,11:12],contitle[:,13:14]))

'''Data preprocessing: Standardization.'''
stdsclx = preprocessing.StandardScaler()
stdsclx.fit(x0)
x = stdsclx.transform(x0)
stdscly = preprocessing.StandardScaler()
stdscly.fit(y0)
y = stdscly.transform(y0)

# Surrogate model training
y_test_list = []
y_re_list = []


'''
Load the load library, i.e., input parameters
'''
#### Create sample library


iot = r'data/database-numerical simulation-1.xlsx'

con_datai_ch = pd.read_excel(iot)
con_title = np.array(pd.read_excel(iot,header=None,nrows=1))
con_datai_ch = np.array(con_datai_ch)

'''Database construction.'''
#####
iii = int(con_datai_ch.shape[0]*0.8)
con_x0 = con_datai_ch[:,1:-1]
con_y0 = con_datai_ch[:,-1:]
con_x_title = con_title[:,1:-1]
con_y_title = con_title[:,-1:]


mean_orig = stdsclx.mean_   # shape (6,)
scale_orig = stdsclx.scale_ # shape (6,)

selected_mean = mean_orig[[1, 3, 4, 5]]
selected_scale = scale_orig[[1, 3, 4, 5]]

con_x = (con_x0 - selected_mean) / selected_scale


con_x_beforepca = np.zeros([con_x.shape[0],con_x.shape[1]])
con_x_beforepca[:,:] = con_x[:,:]


con_y = stdscly.transform(con_y0)

x_train_ch = con_x[:iii,:]
y_train_ch = con_y[:iii,:]
x_test_ch = con_x[iii:,:]
y_test_ch = con_y[iii:,:]

x_test_ch_beforepca = con_x_beforepca[:,:]

print(x_train_ch.shape)
print(y_train_ch.shape)

'''Machine learning model construction.'''

from sklearn.neural_network import MLPRegressor
clf_surrogate = MLPRegressor(hidden_layer_sizes=(40,20),activation='logistic',solver='sgd',learning_rate='adaptive',alpha=0.01,max_iter=1000)
clf_surrogate.fit(x_train_ch,y_train_ch) 


'''Train-test split.'''
i_seed = 42
np.random.seed(i_seed)
pool = np.array(range(0, 181))
np.random.shuffle(pool)
train_index = list(pool[:int(consp.shape[0]*0.2)])
x_test = []
y_test = []
for i in train_index:
    x_test.append(x[i,:])
    y_test.append(y[i,:])

x_train = np.delete(x,train_index,axis = 0)
y_train = np.delete(y,train_index,axis = 0)


x_test = np.array(x_test)

import torch
import torch.nn as nn
import torch.optim as optim
import math

# Define positional encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)].detach()

# Define a simple Transformer model
class TransformerModel(nn.Module):
    def __init__(self, input_dim, output_dim, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout=0.1):
        super(TransformerModel, self).__init__()

        self.embedding = nn.Linear(input_dim, d_model)
        self.pe = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, src):
        src = self.embedding(src)
        src = self.pe(src)

        output = self.transformer(src.permute(1, 0, 2), src.permute(1, 0, 2))
        output = self.fc(output.permute(1, 0, 2))
        return output

# Generate sample data
def generate_sample_data(num_samples, input_dim, output_dim):
    input_data = torch.randn(num_samples, input_dim)
    target_data = torch.randn(num_samples, output_dim)
    return input_data, target_data

# Training function
def train(model, input_data, target_data, optimizer, criterion, num_epochs):
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(input_data)
        loss = criterion(output.squeeze(1), target_data.squeeze(1))  # Remove extra dimension
        loss.backward()
        optimizer.step()
        print("Epoch [{}/{}], Loss: {:.4f}".format(epoch+1, num_epochs, loss.item()))

# Hyperparameter settings
input_dim = x_train.shape[1]
output_dim = 1
d_model = 6
nhead = 2
num_encoder_layers = 4
num_decoder_layers = 4
dim_feedforward = 256
dropout = 0.1
num_samples = x_train.shape[0]
num_epochs = 1000
seq_length = 1  # Set fixed sequence length

# Create model
model = TransformerModel(input_dim, output_dim, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout)

# Generate sample data
input_data, target_data = generate_sample_data(num_samples, input_dim, output_dim)


# Reshape data into fixed-length sequences
input_data = input_data.view(-1, seq_length, input_dim)
target_data = target_data.view(-1, seq_length, output_dim)


# Define loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Define energy conservation loss function
def energy_conservation_loss(output, input_data, clf):
    # 1. Extract input features from Transformer batch data and convert to Numpy
    # Note: Ensure the sliced dimensions align with the 4 features used during clf training
    input_numpy = np.zeros([input_data.shape[0], 4])
    input_numpy[:, 0] = input_data[:, 0, 1].detach().cpu().numpy()
    input_numpy[:, 1] = input_data[:, 0, 3].detach().cpu().numpy()
    input_numpy[:, 2] = input_data[:, 0, 4].detach().cpu().numpy()
    input_numpy[:, 3] = input_data[:, 0, 5].detach().cpu().numpy()

    # 2. Use the sklearn surrogate model for prediction (this step remains a CPU performance bottleneck)
    predicted_surrogate = clf.predict(input_numpy)

    # 3. Efficiently convert numpy array to PyTorch Tensor with the same device properties
    # And remove requires_grad, since the surrogate model only provides a target reference value
    predicted_surrogate_tensor = torch.tensor(
        predicted_surrogate, 
        dtype=output.dtype, 
        device=output.device
    ).view(output.shape[0], 1, 1) # Ensure dimension alignment

    # 4. Compute physics loss (output has gradients here and can backpropagate normally)
    loss = torch.abs(output - predicted_surrogate_tensor).mean()
    return loss

# Model training example
def train_model(model, input_data, target_data, optimizer, criterion, energy_weight, num_epochs, clf):
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(input_data)

        # Compute physics loss (energy conservation loss)
        energy_loss = energy_conservation_loss(output, input_data, clf)

        # Compute total loss, weighted physics loss and conventional loss
        total_loss = criterion(output, target_data) + energy_weight * energy_loss

        total_loss.backward()
        optimizer.step()

        print("Epoch [{}/{}], Total Loss: {:.4f}, Energy Loss: {:.4f}".format(epoch+1, num_epochs, total_loss.item(), energy_loss.item()))

# Generate sample data
input_data, target_data = generate_sample_data(x_train.shape[0], x_train.shape[1], y_train.shape[1])


print(input_data.shape)


# Reshape data into fixed-length sequences
input_data = input_data.view(-1, seq_length, input_dim)
target_data = target_data.view(-1, seq_length, output_dim)
print(input_data.shape)
# Train the model
# Replace generated data with your own data
for i in range(input_data.shape[0]):
    for j in range(input_data.shape[2]):
        input_data[i][0][j] = x_train[i,j]
for i in range(target_data.shape[0]):
    for j in range(target_data.shape[2]):
        target_data[i][0][j] = y_train[i,j]

# Train the model
num_epochs = 5000
energy_weight = 0.9  # Adjust the weight of the physics loss
loss_list = train_model(model, input_data, target_data, optimizer, criterion, energy_weight, num_epochs, clf_surrogate)

# Set the model to evaluation mode
model.eval()

# Prepare new data for prediction
new_input_data = torch.randn(x_test.shape[0], seq_length, input_dim)  # Example new data, replace with your actual new data
# Here assume seq_length and input_dim are the same as the training data


for i in range(new_input_data.shape[0]):
    for j in range(new_input_data.shape[2]):
        new_input_data[i][0][j] = x_test[i,j]


# Use the model for prediction
with torch.no_grad():
    predicted_output = model(new_input_data)

# Output prediction results

# Convert output results to a list, then compute goodness of fit
predicted_array = np.zeros([predicted_output.shape[0],1])
for i in range(predicted_output.shape[0]):
    predicted_array[i,0] = float(predicted_output[i])

r2 = r2_score(y_test,predicted_array)

print('i_seed',i_seed)
print('r2',r2)

# ==========================================
# 5. Full data prediction and high-frequency raw mapping visualization
# ==========================================
import matplotlib.pyplot as plt

print("\nStarting full data high-frequency mapping and visualization...")

# 1. Prepare full input data (using normalized full features x)
model.eval()
with torch.no_grad():
    # Get the device the model is currently on (GPU/CPU)
    device = next(model.parameters()).device
    # Convert full data x to Tensor and add sequence dimension
    all_input_tensor = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(1)
    
    # Model forward inference to obtain predictions on the full dataset
    all_pred_tensor = model(all_input_tensor)

# Convert to NumPy array and reduce dimensions
all_pred_array = all_pred_tensor.squeeze(1).cpu().numpy()

# 2. Inverse standardization: restore dimensionless model output to real engineering physical values
all_pred_real = stdscly.inverse_transform(all_pred_array)

# 3. Extract the most original, unfiltered real high-frequency monitoring data (preserving all fluctuations and noise)
# Based on y0 = dataset[:, 4:5], the target is column 4
target_col = 4
y_ini = consp_original[:, target_col].copy()

# Get the true indices of all high-frequency nodes containing construction parameters
# Note: the last row is excluded because consp = np.delete(consp, [-1], axis=0) was executed in preprocessing
valid_indices = np.where(consp_original[:-1, 6] > 300)[0]

# [Reference metric] Compute R2 of full data vs. original noisy data
# Note: Since this includes training data, this metric is only a reference for global fit and does not represent strict generalization ability
min_len = min(len(valid_indices), len(all_pred_real))
y_raw_true_at_nodes = y_ini[valid_indices[:min_len]]
r2_all_raw = r2_score(y_raw_true_at_nodes, all_pred_real[:min_len, 0])
print(f'[Global Raw Monitoring Benchmark] Full prediction vs. raw high-freq node R2 (Overall Raw R2): {r2_all_raw:.4f}\n')


# ==========================================
# 4. Construct full-length high-frequency mapping sequence and interpolate
# ==========================================
# Create a NaN array with the same length as y_ini
y_ini_pred = np.full(y_ini.shape, np.nan)

# Safe alignment: pin the inverse-standardized full prediction values onto the corresponding high-frequency time nodes
y_ini_pred[valid_indices[:min_len]] = all_pred_real[:min_len, 0]

# Linear interpolation: use Pandas to smoothly connect the blank high-frequency time periods (phases without construction parameters)
y_ini_pred_series = pd.Series(y_ini_pred)
y_ini_pred_series = y_ini_pred_series.interpolate(method='linear').bfill().ffill()
y_ini_pred_final = y_ini_pred_series.values


# ==========================================
# 5. High-resolution plotting
# ==========================================
plt.figure(figsize=(16, 6))

# 1. Background: plot the raw high-frequency monitoring sequence with noise (grey semi-transparent, showing real engineering fluctuations)
plt.plot(y_ini, color='gray', alpha=0.5, label='Raw High-Freq Monitoring (y_ini)')

# 2. Full prediction trend: plot the interpolated model full prediction trend line (red solid line, reflecting the smooth physical evolution law learned by the model)
plt.plot(y_ini_pred_final, color='red', linestyle='-', linewidth=2, label='Predicted Overall Trend (Interpolated)')

# 3. Global prediction points: plot blue scatter points to visually show the model's precise prediction positions at all actual construction nodes
plt.scatter(valid_indices[:min_len], all_pred_real[:min_len, 0], color='blue', s=30, zorder=5, label='Model Output Nodes (All valid points)')

# Chart decorations
plt.title("PIML Model Mapping: High-Frequency RAW Sensor Data vs Full Dataset Predictions", fontsize=15, fontweight='bold')
plt.xlabel("High-Frequency Time Steps", fontsize=12)
plt.ylabel("Target Value (Real Engineering Units)", fontsize=12)
plt.legend(loc='upper right', framealpha=0.9)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# Display figure
plt.show()