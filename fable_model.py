import torch
import torch.nn as nn
import torchvision.models as models

def l2_normalize(features):
    """L2 normalization for feature vectors to stabilize training"""
    return features / (features.norm(p=2, dim=1, keepdim=True) + 1e-8)

class TeacherResNet18(nn.Module):
    """Frozen ResNet18 teacher network pretrained on ImageNet"""
    def __init__(self):
        super().__init__()
        # Load pretrained ResNet18 and freeze all parameters
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.layer1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1)
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        # Freeze all teacher parameters
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        # Extract features from first 3 ResNet layers
        features1 = self.layer1(x)
        features2 = self.layer2(features1)
        features3 = self.layer3(features2)
        return [features1, features2, features3]

class TeacherEfficientNetB0(nn.Module):
    """Frozen EfficientNet-B0 teacher network pretrained on ImageNet"""
    def __init__(self):
        super().__init__()
        effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        self.features = effnet.features  # Sequential of blocks
        # Use blocks 5 and 6 as specified in FABLE paper
        self.blocks = nn.ModuleList([
            nn.Sequential(*self.features[:5]),  # Blocks 0-4 (up to block 4)
            self.features[5],                    # Block 5
            self.features[6]                     # Block 6
        ])
        # Freeze all teacher parameters
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        x1 = self.blocks[0](x)   # Process through blocks 0-4
        x2 = self.blocks[1](x1)  # Extract block 5 features
        x3 = self.blocks[2](x2)  # Extract block 6 features
        return [x2, x3]          # Return features from blocks 5 and 6

class StudentResNet(nn.Module):
    """
    Student network designed to follow the teacher.
    Its layers are structured to produce feature maps that align with the teacher's outputs,
    making it easier to compare and transfer knowledge during training.
    """
    def __init__(self):
        super().__init__()
        # Simplified ResNet layers with fewer parameters than teacher
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Extract features at the same locations as teacher
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return [f1, f2, f3]

class StudentEfficientNetBlock(nn.Module):
    """
    Student network that mimics EfficientNet teacher blocks 5 and 6.
    Designed to match teacher output spatial dimensions exactly.
    """
    def __init__(self):
        super().__init__()
        # Student block 5: processes 80-channel input to 112-channel output (14x14)
        self.block5 = nn.Sequential(
            nn.Conv2d(80, 112, 3, padding=1), 
            nn.BatchNorm2d(112), 
            nn.ReLU(inplace=True)
        )
        # Student block 6: downsamples 112-channel input to 192-channel output (7x7)
        self.block6 = nn.Sequential(
            nn.Conv2d(112, 192, 3, stride=2, padding=1),  # Downsample 14x14 -> 7x7
            nn.BatchNorm2d(192), 
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b5 = self.block5(x)   # Maintain spatial dimensions: 14x14
        b6 = self.block6(b5)  # Downsample to: 7x7
        return [b5, b6]

class FABLEModel(nn.Module):
    """
    Complete FABLE model combining dual teacher-student branches
    for comprehensive fabric anomaly detection.
    """
    def __init__(self):
        super().__init__()
        # Initialize teacher and student networks
        self.teacher_resnet = TeacherResNet18()
        self.student_resnet = StudentResNet()
        self.teacher_effnet = TeacherEfficientNetB0()
        self.student_effnet = StudentEfficientNetBlock()

        # Preprocessing for EfficientNet student input (3 -> 80 channels, 224x224 -> 14x14)
        self.student_effnet_input = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(64, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80), 
            nn.ReLU(inplace=True),
            nn.Conv2d(80, 80, kernel_size=3, stride=2, padding=1, bias=False),  # Final: 14x14
            nn.BatchNorm2d(80), 
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # ResNet teacher-student branch
        teacher_outputs_resnet = self.teacher_resnet(x)
        student_outputs_resnet = self.student_resnet(x)
        
        # EfficientNet teacher-student branch
        eff_input_student = self.student_effnet_input(x)  # Preprocess for student
        teacher_outputs_effnet = self.teacher_effnet(x)
        student_outputs_effnet = self.student_effnet(eff_input_student)
        
        return {
            "teacher_resnet": teacher_outputs_resnet,
            "student_resnet": student_outputs_resnet,
            "teacher_effnet": teacher_outputs_effnet,
            "student_effnet": student_outputs_effnet
        }
