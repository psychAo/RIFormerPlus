import torch
from models.proposed.proposed import RIFormerPlus


if __name__ == "__main__":
    HW = 224

    x = torch.rand(1, 3, HW, HW)
    network = RIFormerPlus(img_size=HW, num_classes=10)

    # x = torch.rand(1, 3, HW, HW).cuda()
    # network = RIFormerPlus(img_size=HW, num_classes=10).cuda()
    
    print(network(x).shape)

    network_1000c = RIFormerPlus(img_size=HW, num_classes=1000)
    total_params = sum(p.numel() for p in network_1000c.parameters())
    print(f"Total parameters: {total_params}")