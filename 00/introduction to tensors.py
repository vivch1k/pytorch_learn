import torch
import numpy as np
import random

device = "cuda" if torch.cuda.is_available() else "cpu"

scalar = torch.tensor(7)

vector = torch.tensor([7, 7])


matrix = torch.tensor([[7, 8, 3],
                       [9, 10, 4]])

TENSOR = torch.tensor([[[1, 2, 3],
                        [4, 5, 6],
                        [7, 8, 9]]])

random_tensor = torch.rand(size=(3, 5, 5))

zeros = torch.zeros(size=(3, 4))

ones = torch.ones(size=(2, 3))

arange_tensor = torch.arange(0, 10, 0.2)

zeros_like = torch.zeros_like(input=arange_tensor)

float_16_tensor = torch.tensor([1, 2, 3],
                               dtype=torch.float16)

float_32_tensor = torch.tensor([1, 2, 3],
                               dtype=torch.float32)

tensor = torch.tensor([1, 2, 3]) 
tensor2 = torch.tensor([[1, 2, 3, 5],
                        [4, 5, 6, 10],
                        [5, 6, 4, 8]],
                       dtype=torch.float32)

#  if vector return scalar product(dot product) else matrix

# print(tensor @ tensor) 
# print(tensor.dot(tensor))
# print(tensor.matmul(tensor))
# print(tensor2.shape, tensor2.T.shape)
# print(tensor2 @ tensor2.T)
# print(tensor2.matmul(tensor2.T))

# in 4, out 7 (n, m)
# (3, 4) input
# (7, 4) matrix weight (m, n)
# (4, 7) matrix weight transposed
# (3, 4) * (4, 7)
# (3, 7) output

linear = torch.nn.Linear(4, 7)

x = tensor2
output = linear(x)

# print(x)
# print(f"Input shape: {x.shape}\n")
# print(output)
# print(f"Output shape: {output.shape}\n")


# x = torch.arange(0, 100, 10, dtype=torch.float32)
# print(x)

# print(f"min: {x.min()}")
# print(f"max: {x.max()}")
# print(f"mean: {x.mean()}")
# print(f"sum: {x.sum()}")
# print(f"min index: {x.argmin()}")
# print(f"max index: {x.argmax()}")

# print(tensor2.dtype)
# float32_tensor = tensor2.type(torch.float64)
# print(float32_tensor.dtype)
# int8_tensor = tensor2.type(torch.int8)
# print(int8_tensor)

x = torch.arange(0, 10)


x_reshape = x.reshape(10, 1) # -1 автоматически определяет размерность
x_view= x.view(10, 1)

#x_reshape[0] = 10
# print(x)
# print(x_view)
# print(x_reshape)

x_stasked_dim0 = torch.stack([x, x, x], dim=0)
x_stasked_dim1 = torch.stack([x, x, x], dim=1) 

# print(x)
# print(x_stasked_dim0)
# print(x_stasked_dim1)

x_squeeze = x_reshape.squeeze()
x_unsqueeze = x_squeeze.unsqueeze(dim=1)

# print(x_reshape)
# print(x_squeeze)
# print(x_unsqueeze)

x_orig = torch.rand((3, 4, 5))
x_permuted = x_orig.permute(2, 0, 1)
# print(x_orig)
# print(x_orig.shape)
# print(x_permuted)
# print(x_permuted.shape)


x = torch.arange(1, 10).reshape(1, 3, 3)
# print(x)
# print(x[0, 2, :])


arr = np.arange(0, 10)
tensor = torch.from_numpy(arr)
# print(type(arr), type(tensor))
# print(arr, tensor)

rand_A = torch.rand(2, 2)
rand_B = torch.rand(2, 2)
# print(rand_A)
# print(rand_B)
# print(rand_A == rand_B)


RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
rand_C = torch.rand(2, 2)

torch.manual_seed(RANDOM_SEED)
rand_D = torch.rand(2, 2)
# print(rand_C)
# print(rand_D)
# print(rand_C == rand_D)

tensor_on_gpu = tensor2.to(device)

tensor_back_on_cpu = tensor_on_gpu.cpu().numpy()
print(tensor_back_on_cpu)