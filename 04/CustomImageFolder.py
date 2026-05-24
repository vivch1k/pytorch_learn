def find_classes(dir: str) -> tuple:
    
    classes = [d.name for d in list(os.scandir(dir))]
    
    if not classes:
        raise FileNotFoundError(f"Couldn't find any classes in {dir}.")
    
    classes_idx = {c: i for i, c in enumerate(classes)}
    
    return classes, classes_idx


class CustomImageFolder(Dataset):
    def __init__(self, root: str, transform=None) -> None:
        
        self.images_paths = list(Path(root).glob("*/*.jpg"))
        self.transform = transform
        self.classes, self.classes_idx = find_classes(root)
        
    def loab_image(self, idx: int) -> Image.Image:
        image_path = self.images_paths[idx]
        return image_path
    
    def __len__(self) -> int:
        return len(self.images_paths)
    
    def __getitem__(self, idx: int) -> tuple:
        img = self.loab_image(idx)
        name_class = self.images_paths[idx].parent.name
        class_idx = self.classes_idx[name_class]
        
        if self.transform:
            return self.transform(img), class_idx
        else:
            return img, class_idx
        
        
train_data_custom = CustomImageFolder(train_path,
                                      data_transform)

test_data_custom = CustomImageFolder(test_path,
                                      data_transform)