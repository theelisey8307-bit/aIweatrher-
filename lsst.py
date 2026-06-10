import torch
import joblib
import torch.nn as nn 
import torch.optim as optim 


class PredictedModel(nn.Module):
   
    def __init__(self, input_size, hidden_size, output_size):
        super(PredictedModel, self).__init__()

        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]
        out = self.fc1(out)
        return out 



input_size = 1  
hidden_size = 20 
output_size = 2   
sequence_length = 7 
batch_size = 2 



X_train = torch.tensor(
    [[[22.0], [23.0], [25.0], [24.0], [26.0], [25.0], [27.0]],
     [[5.0], [7.0], [4.0], [6.0], [5.0], [3.0], [2.0]]], 
    dtype=torch.float32,
)

y_train = torch.tensor([1, 0], dtype=torch.long) 



model = PredictedModel(input_size=input_size, hidden_size=hidden_size, output_size=output_size)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


Epochs = 100 

for epoch in range(Epochs):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epochs: [{epoch+1}/{Epochs}], Loss: {loss.item():.4f}")

joblib.dump(model, "lsst.pkl")