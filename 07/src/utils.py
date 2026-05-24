import torch
from pathlib import Path


def save_model(model: torch.nn.Module,
               save_dir: str,
               model_name: str):
    
    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True,
                        exist_ok=True)
    
    
    assert model_name.endswith(".pth") or model_name.endswith(".pt")
    model_save_path = save_dir_path / model_name
    
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(model.state_dict(),
               model_save_path)