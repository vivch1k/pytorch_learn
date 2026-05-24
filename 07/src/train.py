import torch
from data_setup import create_dataloader
from engine import train
from model_builer import TinyVGG
from utils import save_model
import argparse

from torchvision import transforms

parser = argparse.ArgumentParser()

parser.add_argument("--train_dir",
                    help="Train path data",
                    default="data/train", 
                    type=str)
parser.add_argument("--test_dir",
                    help="Test path data",
                    default="data/test", 
                    type=str)
parser.add_argument("--batch_size",
                    help="Batch size",
                    default=32, 
                    type=int)
parser.add_argument("--n_epochs",
                    help="Num epochs",
                    default=5, 
                    type=int)
parser.add_argument("--hidden_units",
                    help="Size hidden layear in model",
                    default=10, 
                    type=int)
parser.add_argument("--lr",
                    help="Learning rate",
                    default=1e-3, 
                    type=float)

args = parser.parse_args()

NUM_EPOCHS = args.n_epochs
BATCH_SIZE = args.batch_size
HIDDEN_UNITS = args.hidden_units
LEARNING_RATE = args.lr

train_dir = args.train_dir
test_dir = args.test_dir
save_model_dir = "models"

device = "cuda" if torch.cuda.is_available() else "cpu"

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.TrivialAugmentWide(),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])



train_dataloader, test_dataloader, class_names = create_dataloader(
    train_dir,
    test_dir,
    train_transform,
    test_transform,
    BATCH_SIZE,
)

model = TinyVGG(input_shape=3,
                hidden_shape=HIDDEN_UNITS,
                output_shape=len(class_names)).to(device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),
                             lr=LEARNING_RATE)


train(model,
      train_dataloader,
      test_dataloader,
      loss_fn,
      optimizer,
      device,
      NUM_EPOCHS)

save_model(model=model,
           save_dir=save_model_dir,
           model_name="TinyVGG_augmentdata.pth")