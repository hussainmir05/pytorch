from utilsNLP import line_to_tensor,letter_to_tensor,letter_to_index, load_data,unicode_to_ascii,N_LETTERS, random_training_example
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class RNN(nn.Module):
    def __init__(self, input_size , hidden_size,output_size):
        super (RNN, self).__init__()
        self.hidden_size=hidden_size
        self.i2h=nn.Linear(input_size+hidden_size,hidden_size)
        self.i2o=nn.Linear(input_size+hidden_size,output_size)
        self.softmax=nn.LogSoftmax(dim=1)

    def forward(self, input_tensor, hidden_tensor):
        combined=torch.cat((input_tensor, hidden_tensor),1)
        hidden=self.i2h(combined)
        output=self.i2o(combined)
        output=self.softmax(output)
        return output, hidden
    def init_hidden(self):
        return torch.zeros(1, self.hidden_size)


# load data 
category_lines, all_categories =load_data()
# print(all_categories)
n_categories=len(all_categories)
hidden_size=128
rnn= RNN(N_LETTERS, hidden_size,n_categories)

# one step
input_tensor= letter_to_tensor("H")
hidden_tensor=rnn.init_hidden()
output, next_hidden=rnn(input_tensor,hidden_tensor)
# print(output.size())
# print(next_hidden.size())

# for whole line or word
input_tensor=line_to_tensor("hussain")
hidden_size=rnn.init_hidden()
output,next_hidden=rnn(input_tensor[0],hidden_size)
# print(output.size())
# print(next_hidden.size())

def category_from_output(output):
    category_idx=torch.argmax(output).item()
    return all_categories[category_idx]
print(category_from_output(output))

criterion=nn.NLLLoss()
learning_rate=0.005
optimizer=torch.optim.SGD(rnn.parameters(),lr=learning_rate)


def train(line_tensor,category_tensor):
    hidden=rnn.init_hidden()
    for i in range( line_tensor.size()[0]):
        output, hidden=rnn(line_tensor[i], hidden)
    loss=criterion(output,category_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return output, loss.item()



# ==============================><======================

current_loss = 0
all_losses = []
plot_steps, print_steps = 1000, 5000
n_iters = 100000
for i in range(n_iters):
    category, line, category_tensor, line_tensor = random_training_example(category_lines, all_categories)
    
    output, loss = train(line_tensor, category_tensor)
    current_loss += loss 
    
    if (i+1) % plot_steps == 0:
        all_losses.append(current_loss / plot_steps)
        current_loss = 0
        
    if (i+1) % print_steps == 0:
        guess = category_from_output(output)
        correct = "CORRECT" if guess == category else f"WRONG ({category})"
        print(f"{i+1} {(i+1)/n_iters*100} {loss:.4f} {line} / {guess} {correct}")
        
    
plt.figure()
plt.plot(all_losses)
plt.show()

def predict(input_line):
    print(f"\n> {input_line}")
    with torch.no_grad():
        line_tensor = line_to_tensor(input_line)
        
        hidden = rnn.init_hidden()
    
        for i in range(line_tensor.size()[0]):
            output, hidden = rnn(line_tensor[i], hidden)
        
        guess = category_from_output(output)
        print(guess)


while True:
    sentence = input("Input:")
    if sentence == "quit":
        break
    
    predict(sentence)
    


