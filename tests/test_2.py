import numpy as np
import matplotlib.pyplot as plt
import sys

x = np.array([
    0.1137, 0.1104, 0.1062, 0.0909, 0.0902, 0.0908, 0.1009, 0.1094, 0.0690,
    0.0503, 0.0011, 0.0006, 0.0024, 0.0034, 0.0691, 0.1029, 0.1034, 0.0998,
    0.1046, 0.1073, 0.1122, 0.1073, 0.1095, 0.1051
])

y = np.array([
    0.0584, 0.0956, 0.0895, 0.0433, 0.0895, 0.1062, 0.1149, 0.1209, 0.1140,
    0.0811, 0.0803, 0.0827, 0.0852, 0.0863, 0.1010, 0.1089, 0.1087, 0.1097,
    0.1100, 0.1126, 0.1114, 0.1085, 0.1082, 0.0981
])

# y_pred = np.array([
#     0.0596, 0.0879, 0.0890, 0.0644, 0.0861, 0.0994, 0.1096, 0.1170, 0.1128, 
#     0.0898, 0.0846, 0.0848, 0.0860, 0.0867, 0.0958, 0.1064, 0.1084, 0.1096, 
#     0.1107, 0.1124, 0.1118, 0.1096, 0.1085, 0.1016
# ])

y_pred = np.array([
    0.0188, 0.0403, 0.0545, 0.0438, 0.0610, 0.0758, 0.0871, 0.0935, 0.0931, 
    0.0848, 0.0784, 0.0752, 0.0738, 0.0734, 0.0769, 0.0834, 0.0873, 0.0897, 
    0.0909, 0.0916, 0.0912, 0.0896, 0.0878, 0.0846
])

plt.figure(figsize=(12, 6))
plt.plot(range(24), x, label='Input (Past Values)', color='blue')
plt.plot(range(24, 48), y, label='Target (Future Values)', color='orange')
plt.plot(range(24, 48), y_pred, label='Predicted (Future Values)', color='green', linestyle='--')    
plt.title('Energy Market Price Prediction')
plt.xlabel('Time Steps')
plt.ylabel('Energy Market Price')
plt.legend()
plt.savefig("/Users/kspathis/Documents/vs_code_space/R-E/Time-Series-RE/plots/sample_time_series_preds2.png")
plt.show()