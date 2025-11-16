import torch

path = r"D:\0000 study spacd\06.1 SEM8\00 internship\01 go zeal\02 projects\03 dicom-phi-mask\v1\00 code\project_root\models\big-lama.pt"

try:
    m = torch.jit.load(path)
    print("TorchScript model loaded successfully!")
except Exception as e:
    print("TorchScript load failed:", e)

try:
    m2 = torch.load(path, map_location="cpu")
    print("Standard checkpoint loaded:", type(m2))
except Exception as e:
    print("Checkpoint load failed:", e)
