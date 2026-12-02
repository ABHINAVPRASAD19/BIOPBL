import os
import torch
import torchvision.models as models

# Directory to store weights
WEIGHTS_DIR = "weights"
os.makedirs(WEIGHTS_DIR, exist_ok=True)

def fetch_and_save_models():
    print("Initializing model weights setup...")
    
    # 1. Breast Ultrasound (ResNet-50)
    print("Fetching ResNet-50 architecture...")
    resnet = models.resnet50(weights='DEFAULT')
    resnet.fc = torch.nn.Linear(resnet.fc.in_features, 3) # Normal, Benign, Malignant
    torch.save(resnet.state_dict(), f"{WEIGHTS_DIR}/breast_ultrasound_resnet50.pt")
    print("Saved placeholder fine-tuned ResNet-50 weights.")

    # 2. Chest X-Ray (DenseNet-121)
    print("Fetching DenseNet-121 architecture...")
    densenet = models.densenet121(weights='DEFAULT')
    densenet.classifier = torch.nn.Linear(densenet.classifier.in_features, 14) # 14 Pathologies
    torch.save(densenet.state_dict(), f"{WEIGHTS_DIR}/chest_xray_densenet121.pt")
    print("Saved placeholder fine-tuned DenseNet-121 weights.")

    # 3. Skin Cancer (MobileNetV2)
    print("Fetching MobileNetV2 architecture...")
    mobilenet = models.mobilenet_v2(weights='DEFAULT')
    mobilenet.classifier[1] = torch.nn.Linear(mobilenet.classifier[1].in_features, 7) # HAM10000 has 7 classes
    torch.save(mobilenet.state_dict(), f"{WEIGHTS_DIR}/skin_cancer_mobilenetv2.pt")
    print("Saved placeholder fine-tuned MobileNetV2 weights.")
    
    print("\nModel setup complete. NOTE: These are baseline architectures with updated classification heads.")
    print("For a production PBL project, replace these .pt files with your actual PyTorch weights trained on Kaggle datasets.")

if __name__ == "__main__":
    fetch_and_save_models()
